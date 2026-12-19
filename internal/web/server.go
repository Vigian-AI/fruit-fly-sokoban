package web

import (
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"sokoban-fruit-fly/internal/config"
	"sokoban-fruit-fly/internal/connectome"
	"sokoban-fruit-fly/internal/eval"
	"sokoban-fruit-fly/internal/features"
	"sokoban-fruit-fly/internal/game"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/readout"
	"sokoban-fruit-fly/internal/train"
)

//go:embed static/*
var staticFiles embed.FS

type Options struct {
	Config    config.Config
	OutputDir string
	Mode      string
}

type Server struct {
	mu          sync.Mutex
	cfg         config.Config
	defaultMode string
	outputDirs  map[string]string
	extractors  map[string]*features.Extractor
	policies    map[string]*readout.Policy
}

func NewServer(opts Options) *Server {
	cfg := opts.Config
	if cfg.Neurons <= 0 {
		cfg.Neurons = 64
	}
	if cfg.ConnectomeTicks <= 0 {
		cfg.ConnectomeTicks = 48
	}
	if cfg.MaxSteps <= 0 {
		cfg.MaxSteps = 100
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 0.005
	}
	if cfg.Gamma <= 0 {
		cfg.Gamma = 0.99
	}
	if cfg.GraphDir == "" {
		cfg.GraphDir = "data/connectome"
	}
	mode := opts.Mode
	if mode == "" {
		mode = cfg.NetworkMode
	}
	if mode != "connectome" && mode != "lightweight" {
		mode = "lightweight"
	}
	baseOut := opts.OutputDir
	if baseOut == "" {
		baseOut = cfg.OutputDir
	}
	if baseOut == "" {
		baseOut = "results"
	}

	outDirs := map[string]string{
		"connectome":  baseOut,
		"lightweight": filepath.Join(baseOut, "lightweight"),
	}
	if strings.EqualFold(filepath.Base(baseOut), "lightweight") {
		outDirs["lightweight"] = baseOut
		outDirs["connectome"] = filepath.Dir(baseOut)
	} else if p, err := readout.Load(filepath.Join(baseOut, "checkpoint.json")); err == nil && p.Dimension == cfg.Neurons {
		outDirs["lightweight"] = baseOut
	}
	return &Server{
		cfg:         cfg,
		defaultMode: mode,
		outputDirs:  outDirs,
		extractors:  map[string]*features.Extractor{},
		policies:    map[string]*readout.Policy{},
	}
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/levels", s.handleLevels)
	mux.HandleFunc("/api/agent/step", s.handleAgentStep)
	mux.HandleFunc("/api/eval", s.handleEval)
	mux.HandleFunc("/api/train", s.handleTrain)
	mux.HandleFunc("/api/training-metrics", s.handleTrainingMetrics)

	sub, err := fs.Sub(staticFiles, "static")
	if err != nil {
		panic(err)
	}
	fileServer := http.FileServer(http.FS(sub))
	mux.Handle("/", fileServer)
	return mux
}

func (s *Server) hasConnectome() bool {
	_, err1 := os.Stat(filepath.Join(s.cfg.GraphDir, "graph.bin"))
	_, err2 := os.Stat(filepath.Join(s.cfg.GraphDir, "meta.json"))
	return err1 == nil && err2 == nil
}

func (s *Server) normalizeMode(mode string) (string, error) {
	mode = strings.TrimSpace(strings.ToLower(mode))
	if mode == "" {
		return s.defaultMode, nil
	}
	if mode != "connectome" && mode != "lightweight" {
		return "", fmt.Errorf("unknown network mode %q", mode)
	}
	return mode, nil
}

func (s *Server) outputDirForMode(mode string) string {
	if d, ok := s.outputDirs[mode]; ok && d != "" {
		return d
	}
	return "results"
}

func (s *Server) checkpointCandidates(mode string) []string {
	primary := filepath.Join(s.outputDirForMode(mode), "checkpoint.json")
	candidates := []string{primary}
	if mode == "lightweight" {
		alt := filepath.Join("results", "checkpoint.json")
		if alt != primary {
			candidates = append(candidates, alt)
		}
	}
	return candidates
}

func (s *Server) getExtractorLocked(mode string) (*features.Extractor, error) {
	if ext, ok := s.extractors[mode]; ok {
		return ext, nil
	}
	if mode == "lightweight" {
		ext := features.New(s.cfg.Seed, s.cfg.Neurons)
		s.extractors[mode] = ext
		return ext, nil
	}
	g, _, err := connectome.Load(s.cfg.GraphDir)
	if err != nil {
		return nil, fmt.Errorf("load connectome from %s: %w", s.cfg.GraphDir, err)
	}
	ext, err := features.NewConnectome(g, s.cfg.ConnectomeTicks)
	if err != nil {
		return nil, err
	}
	s.extractors[mode] = ext
	return ext, nil
}

func (s *Server) getPolicyLocked(mode string, expectedDim int) (*readout.Policy, string, error) {
	if p, ok := s.policies[mode]; ok && p.Dimension == expectedDim {
		return p, filepath.Join(s.outputDirForMode(mode), "checkpoint.json"), nil
	}
	var lastErr error
	for _, path := range s.checkpointCandidates(mode) {
		p, err := readout.Load(path)
		if err != nil {
			lastErr = err
			continue
		}
		if p.Dimension == expectedDim {
			s.policies[mode] = p
			return p, path, nil
		}
		lastErr = fmt.Errorf("checkpoint %s has dimension %d, expected %d for %s mode", path, p.Dimension, expectedDim, mode)
	}
	if lastErr == nil {
		lastErr = fmt.Errorf("no checkpoint found for %s mode", mode)
	}
	return nil, "", lastErr
}

func (s *Server) checkpointAvailable(mode string) (bool, string, int) {
	wantDim := s.cfg.Neurons
	if mode == "connectome" {
		wantDim = 1024
	}
	for _, path := range s.checkpointCandidates(mode) {
		p, err := readout.Load(path)
		if err == nil && p.Dimension == wantDim {
			return true, path, p.Dimension
		}
	}
	return false, "", 0
}

type posDTO struct {
	Row int `json:"row"`
	Col int `json:"col"`
}

type stateDTO struct {
	Player posDTO   `json:"player"`
	Boxes  []posDTO `json:"boxes"`
}

type levelDTO struct {
	Name          string   `json:"name"`
	Width         int      `json:"width"`
	Height        int      `json:"height"`
	BoxesCount    int      `json:"boxes_count"`
	Raw           string   `json:"raw"`
	Walls         []posDTO `json:"walls"`
	Targets       []posDTO `json:"targets"`
	InitialPlayer posDTO   `json:"initial_player"`
	InitialBoxes  []posDTO `json:"initial_boxes"`
}

type checkpointInfo struct {
	Available bool   `json:"available"`
	Path      string `json:"path,omitempty"`
	Dimension int    `json:"dimension,omitempty"`
}

func toPosDTO(p game.Position) posDTO { return posDTO{Row: p.Row, Col: p.Col} }

func fromPosDTO(p posDTO) game.Position { return game.Position{Row: p.Row, Col: p.Col} }

func toStateDTO(st sokoban.State) stateDTO {
	boxes := make([]posDTO, len(st.Boxes))
	for i, b := range st.Boxes {
		boxes[i] = toPosDTO(b)
	}
	return stateDTO{Player: toPosDTO(st.Player), Boxes: boxes}
}

func fromStateDTO(st stateDTO) sokoban.State {
	boxes := make([]game.Position, len(st.Boxes))
	for i, b := range st.Boxes {
		boxes[i] = fromPosDTO(b)
	}
	return sokoban.State{Player: fromPosDTO(st.Player), Boxes: boxes}
}

func (s *Server) handleLevels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	names := sokoban.LevelNames()
	levels := make([]levelDTO, 0, len(names))
	for _, name := range names {
		b, err := sokoban.Load(name)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		walls := make([]posDTO, 0, len(b.Walls))
		for p := range b.Walls {
			walls = append(walls, toPosDTO(p))
		}
		targets := make([]posDTO, 0, len(b.Targets))
		for p := range b.Targets {
			targets = append(targets, toPosDTO(p))
		}
		initBoxes := make([]posDTO, len(b.InitialBoxes))
		for i, p := range b.InitialBoxes {
			initBoxes[i] = toPosDTO(p)
		}
		levels = append(levels, levelDTO{
			Name:          name,
			Width:         b.Width,
			Height:        b.Height,
			BoxesCount:    len(b.InitialBoxes),
			Raw:           sokoban.Levels[name],
			Walls:         walls,
			Targets:       targets,
			InitialPlayer: toPosDTO(b.InitialPlayer),
			InitialBoxes:  initBoxes,
		})
	}

	lwAvail, lwPath, lwDim := s.checkpointAvailable("lightweight")
	cnAvail, cnPath, cnDim := s.checkpointAvailable("connectome")

	writeJSON(w, http.StatusOK, map[string]any{
		"default_mode":   s.defaultMode,
		"has_connectome": s.hasConnectome(),
		"neurons":        s.cfg.Neurons,
		"checkpoints": map[string]checkpointInfo{
			"lightweight": {Available: lwAvail, Path: lwPath, Dimension: lwDim},
			"connectome":  {Available: cnAvail, Path: cnPath, Dimension: cnDim},
		},
		"levels": levels,
	})
}

type agentStepReq struct {
	Level string    `json:"level"`
	Mode  string    `json:"mode"`
	State *stateDTO `json:"state"`
}

func (s *Server) handleAgentStep(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req agentStepReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON: %v", err))
		return
	}
	mode, err := s.normalizeMode(req.Mode)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	board, err := sokoban.Load(req.Level)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	st := board.Start()
	if req.State != nil {
		st = fromStateDTO(*req.State)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	ext, err := s.getExtractorLocked(mode)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	policy, ckptPath, err := s.getPolicyLocked(mode, ext.Dimension())
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	start := time.Now()
	x, err := ext.Extract(board, st)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	legal := train.Legal(board, st)
	if len(legal) == 0 {
		writeJSON(w, http.StatusOK, map[string]any{
			"action":       "",
			"moved":        false,
			"next_state":   toStateDTO(st),
			"won":          board.Won(st),
			"deadlocked":   true,
			"inference_ms": time.Since(start).Milliseconds(),
			"checkpoint":   ckptPath,
		})
		return
	}
	probs, err := policy.Probs(x, legal)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	best := legal[0]
	for _, candidate := range legal {
		if probs[candidate] > probs[best] {
			best = candidate
		}
	}
	val := policy.Value(x)
	next, moved, err := board.Step(st, best)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	activeCount := 0
	sumActivity := 0.0
	for _, v := range x {
		if v > 0 {
			activeCount++
			sumActivity += v
		}
	}
	meanActivity := 0.0
	if len(x) > 0 {
		meanActivity = sumActivity / float64(len(x))
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"action": best.String(),
		"probs": map[string]float64{
			"UP":    probs[game.Up],
			"DOWN":  probs[game.Down],
			"LEFT":  probs[game.Left],
			"RIGHT": probs[game.Right],
		},
		"value":          val,
		"moved":          moved,
		"next_state":     toStateDTO(next),
		"won":            board.Won(next),
		"deadlocked":     board.Deadlocked(next),
		"inference_ms":   time.Since(start).Milliseconds(),
		"feature_dim":    len(x),
		"active_neurons": activeCount,
		"mean_activity":  meanActivity,
		"checkpoint":     ckptPath,
	})
}

type evalReq struct {
	Levels               string  `json:"levels"`
	TrainLevels          string  `json:"train_levels"`
	Mode                 string  `json:"mode"`
	MaxSteps             int     `json:"max_steps"`
	ConvergenceWindow    int     `json:"convergence_window"`
	ConvergenceTolerance float64 `json:"convergence_tolerance"`
}

func (s *Server) handleEval(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req evalReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON: %v", err))
		return
	}
	mode, err := s.normalizeMode(req.Mode)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	levelsSpec := strings.TrimSpace(req.Levels)
	if levelsSpec == "" {
		levelsSpec = "all"
	}
	levels, err := resolveLevels(levelsSpec)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	var trainedLevels []string
	if strings.TrimSpace(req.TrainLevels) != "" {
		tl, err := resolveLevels(req.TrainLevels)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		for _, l := range tl {
			trainedLevels = append(trainedLevels, l.Name)
		}
	}
	maxSteps := req.MaxSteps
	if maxSteps <= 0 {
		maxSteps = 100
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	ext, err := s.getExtractorLocked(mode)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	policy, ckptPath, err := s.getPolicyLocked(mode, ext.Dimension())
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	metricsPath := filepath.Join(filepath.Dir(ckptPath), "training.json")
	trainingMetrics, _ := eval.LoadTrainingMetrics(metricsPath)

	report, err := eval.RunSuite(levels, policy, ext, eval.SuiteOptions{
		Mode:                 mode,
		Checkpoint:           ckptPath,
		MaxSteps:             maxSteps,
		TrainingMetrics:      trainingMetrics,
		TrainedLevels:        trainedLevels,
		ConvergenceWindow:    req.ConvergenceWindow,
		ConvergenceTolerance: req.ConvergenceTolerance,
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	_ = eval.SaveReport(filepath.Join(filepath.Dir(ckptPath), "evaluation.json"), report)

	writeJSON(w, http.StatusOK, map[string]any{
		"mode":                   report.Mode,
		"checkpoint":             report.Checkpoint,
		"solved":                 report.SuccessRate.SolvedLevels,
		"total":                  report.SuccessRate.TotalLevels,
		"avg_reward":             report.AvgReward,
		"total_inference_ms":     report.TotalInferenceMS,
		"success_rate":           report.SuccessRate,
		"step_efficiency":        report.StepEfficiency,
		"convergence":            report.Convergence,
		"training_effectiveness": report.TrainingEffectiveness,
		"generalization":         report.Generalization,
		"results":                report.Results,
	})
}

type trainReq struct {
	Levels       string  `json:"levels"`
	Mode         string  `json:"mode"`
	Episodes     int     `json:"episodes"`
	MaxSteps     int     `json:"max_steps"`
	LearningRate float64 `json:"learning_rate"`
	Gamma        float64 `json:"gamma"`
	Seed         int64   `json:"seed"`
}

func (s *Server) handleTrain(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req trainReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid JSON: %v", err))
		return
	}
	mode, err := s.normalizeMode(req.Mode)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	levelsSpec := strings.TrimSpace(req.Levels)
	if levelsSpec == "" {
		levelsSpec = "all"
	}
	levels, err := resolveLevels(levelsSpec)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	episodes := req.Episodes
	if episodes <= 0 {
		episodes = 300
	}
	if episodes > 5000 {
		episodes = 5000
	}
	maxSteps := req.MaxSteps
	if maxSteps <= 0 {
		maxSteps = 80
	}
	lr := req.LearningRate
	if lr <= 0 {
		if mode == "lightweight" {
			lr = 0.01
		} else {
			lr = s.cfg.LearningRate
		}
	}
	gamma := req.Gamma
	if gamma <= 0 {
		gamma = s.cfg.Gamma
	}
	seed := req.Seed
	if seed == 0 {
		seed = s.cfg.Seed
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	ext, err := s.getExtractorLocked(mode)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	policy := readout.New(ext.Dimension())
	outDir := s.outputDirForMode(mode)
	cfg := train.Config{
		Episodes:     episodes,
		MaxSteps:     maxSteps,
		LearningRate: lr,
		Gamma:        gamma,
		Seed:         seed,
		Neurons:      ext.Dimension(),
	}
	start := time.Now()
	metrics, err := (&train.Trainer{
		Levels:    levels,
		Extractor: ext.Extract,
		Policy:    policy,
		Config:    cfg,
	}).Run(outDir)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	ckptPath := filepath.Join(outDir, "checkpoint.json")
	if err := policy.Save(ckptPath); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.policies[mode] = policy

	successCount := 0
	for _, m := range metrics {
		if m.Success {
			successCount++
		}
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"mode":          mode,
		"checkpoint":    ckptPath,
		"episodes":      len(metrics),
		"success_count": successCount,
		"duration_ms":   time.Since(start).Milliseconds(),
		"metrics":       metrics,
	})
}

func (s *Server) handleTrainingMetrics(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	mode, err := s.normalizeMode(r.URL.Query().Get("mode"))
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	path := filepath.Join(s.outputDirForMode(mode), "training.json")
	raw, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			writeJSON(w, http.StatusOK, map[string]any{
				"mode":    mode,
				"metrics": []train.Metric{},
			})
			return
		}
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	var metrics []train.Metric
	if err := json.Unmarshal(raw, &metrics); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"mode":    mode,
		"path":    path,
		"metrics": metrics,
	})
}

func resolveLevels(spec string) ([]train.Level, error) {
	rawNames := strings.Split(spec, ",")
	names := make([]string, 0, len(rawNames))
	seen := map[string]bool{}
	add := func(name string) {
		if !seen[name] {
			seen[name] = true
			names = append(names, name)
		}
	}
	for _, raw := range rawNames {
		name := strings.TrimSpace(raw)
		if name == "" {
			continue
		}
		if strings.EqualFold(name, "all") {
			for _, builtIn := range sokoban.LevelNames() {
				add(builtIn)
			}
			continue
		}
		add(name)
	}
	if len(names) == 0 {
		return nil, fmt.Errorf("at least one level must be specified")
	}
	out := make([]train.Level, 0, len(names))
	for _, name := range names {
		b, err := sokoban.Load(name)
		if err != nil {
			return nil, err
		}
		out = append(out, train.Level{Name: name, Board: b})
	}
	return out, nil
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
