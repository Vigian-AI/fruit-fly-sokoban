package web

import (
	"context"
	"embed"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io/fs"
	"math"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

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

type Config struct {
	Addr            string
	GraphDir        string
	OutputDir       string
	Neurons         int
	Seed            int64
	ConnectomeTicks int
}

type Server struct {
	cfg Config

	mu              sync.Mutex
	activeMode      string
	activeSeed      int64
	activeNeurons   int
	activeExtractor *features.Extractor
	activePolicy    *readout.Policy
	policyTrained   bool
	policySource    string
	trainedEpisodes int
	levelPolicies   map[string]*readout.Policy
	levelSources    map[string]string
	customLevels    map[string]sokoban.Board
	customOrder     []string
	customRaw       map[string]string
	lastMetrics     []train.Metric
	lastTrace       []TraceStep
	trainCancel     context.CancelFunc
	isTraining      bool

	connectomeAvailable bool
	connectomeMeta      *connectome.Meta
}

type TraceStep struct {
	Step      int       `json:"step"`
	Action    string    `json:"action"`
	Reward    float64   `json:"reward"`
	Return    float64   `json:"return"`
	Value     float64   `json:"value"`
	Advantage float64   `json:"advantage"`
	Probs     []float64 `json:"probs"`
	Legal     []string  `json:"legal"`
}

type LevelInfo struct {
	Name    string   `json:"name"`
	Width   int      `json:"width"`
	Height  int      `json:"height"`
	Boxes   int      `json:"boxes"`
	Targets int      `json:"targets"`
	Raw     string   `json:"raw"`
	Board   BoardDTO `json:"board"`
}

type BoardDTO struct {
	Width   int     `json:"width"`
	Height  int     `json:"height"`
	Walls   [][]int `json:"walls"`
	Targets [][]int `json:"targets"`
	Player  []int   `json:"player"`
	Boxes   [][]int `json:"boxes"`
}

type StateDTO struct {
	Player     []int    `json:"player"`
	Boxes      [][]int  `json:"boxes"`
	Width      int      `json:"width"`
	Height     int      `json:"height"`
	Won        bool     `json:"won"`
	Deadlocked bool     `json:"deadlocked"`
	Legal      []string `json:"legal"`
	BoxesOn    int      `json:"boxes_on_target"`
	TotalBoxes int      `json:"total_boxes"`
	Channels   struct {
		Wall   [][]int `json:"wall"`
		Target [][]int `json:"target"`
		Box    [][]int `json:"box"`
		Player [][]int `json:"player"`
	} `json:"channels"`
}

func NewServer(cfg Config) *Server {
	if cfg.Addr == "" {
		cfg.Addr = ":8080"
	}
	if cfg.GraphDir == "" {
		cfg.GraphDir = "data/connectome"
	}
	if cfg.OutputDir == "" {
		cfg.OutputDir = "results"
	}
	if cfg.Neurons <= 0 {
		cfg.Neurons = 64
	}
	if cfg.Seed == 0 {
		cfg.Seed = 1
	}
	if cfg.ConnectomeTicks <= 0 {
		cfg.ConnectomeTicks = 48
	}

	s := &Server{
		cfg:           cfg,
		activeMode:    "lightweight",
		activeSeed:    cfg.Seed,
		activeNeurons: cfg.Neurons,
		policySource:  "Belum dilatih (inisialisasi acak/nol)",
		levelPolicies: map[string]*readout.Policy{},
		levelSources:  map[string]string{},
		customLevels:  map[string]sokoban.Board{},
		customRaw:     map[string]string{},
	}

	// Detect connectome availability without forcing heavy load at startup.
	graphPath := filepath.Join(cfg.GraphDir, "graph.bin")
	metaPath := filepath.Join(cfg.GraphDir, "meta.json")
	if _, err := os.Stat(graphPath); err == nil {
		if b, err := os.ReadFile(metaPath); err == nil {
			var meta connectome.Meta
			if json.Unmarshal(b, &meta) == nil {
				s.connectomeAvailable = true
				s.connectomeMeta = &meta
			}
		}
	}

	// Initialize default lightweight extractor + policy.
	s.activeExtractor = features.New(cfg.Seed, cfg.Neurons)
	s.activePolicy = readout.New(s.activeExtractor.Dimension())

	// Auto-load checkpoint if present and dimension matches.
	ckptPath := filepath.Join(cfg.OutputDir, "checkpoint.json")
	if p, err := readout.Load(ckptPath); err == nil {
		if p.Dimension == s.activeExtractor.Dimension() {
			s.activePolicy = p
			s.policyTrained = true
			s.policySource = ckptPath
		}
	}

	return s
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/status", s.handleStatus)
	mux.HandleFunc("/api/levels", s.handleLevels)
	mux.HandleFunc("/api/levels/generate", s.handleGenerateLevel)
	mux.HandleFunc("/api/checkpoints", s.handleCheckpoints)
	mux.HandleFunc("/api/model/predict", s.handlePredict)
	mux.HandleFunc("/api/model/load-checkpoint", s.handleLoadCheckpoint)
	mux.HandleFunc("/api/model/reset", s.handleResetPolicy)
	mux.HandleFunc("/api/eval", s.handleEval)
	mux.HandleFunc("/api/train/stream", s.handleTrainStream)
	mux.HandleFunc("/api/train/stop", s.handleTrainStop)
	mux.HandleFunc("/api/train/last", s.handleTrainLast)

	sub, err := fs.Sub(staticFiles, "static")
	if err != nil {
		panic(err)
	}
	fileServer := http.FileServer(http.FS(sub))
	mux.Handle("/", fileServer)
	return mux
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func (s *Server) getExtractorLocked(mode string, seed int64, neurons int) (*features.Extractor, error) {
	if mode == "" {
		mode = s.activeMode
	}
	if neurons <= 0 {
		neurons = s.cfg.Neurons
	}
	if seed == 0 {
		seed = s.cfg.Seed
	}
	if s.activeExtractor != nil && s.activeMode == mode && s.activeSeed == seed && s.activeNeurons == neurons {
		return s.activeExtractor, nil
	}
	var ex *features.Extractor
	var err error
	if mode == "connectome" {
		g, _, loadErr := connectome.Load(s.cfg.GraphDir)
		if loadErr != nil {
			return nil, fmt.Errorf("gagal memuat connectome dari %s: %w", s.cfg.GraphDir, loadErr)
		}
		ex, err = features.NewConnectome(g, s.cfg.ConnectomeTicks)
		if err != nil {
			return nil, err
		}
	} else if mode == "lightweight" {
		ex = features.New(seed, neurons)
	} else {
		return nil, fmt.Errorf("mode jaringan tidak dikenal: %q", mode)
	}

	s.activeMode = mode
	s.activeSeed = seed
	s.activeNeurons = neurons
	s.activeExtractor = ex

	if s.activePolicy == nil || s.activePolicy.Dimension != ex.Dimension() {
		s.activePolicy = readout.New(ex.Dimension())
		s.policyTrained = false
		s.trainedEpisodes = 0
		s.policySource = "Belum dilatih (dimensi berubah)"
	}
	return ex, nil
}

func (s *Server) checkpointPath(mode, level string) string {
	return filepath.Join(s.cfg.OutputDir, "checkpoints", mode, level+".json")
}

func policyKey(mode, level string) string {
	return mode + ":" + level
}

// resolvePolicyLocked returns the best policy for (mode, level) with dimension dim:
// 1) In-memory per-level policy, 2) On-disk per-level checkpoint, 3) activePolicy if matching dim, 4) fresh policy.
func (s *Server) resolvePolicyLocked(mode, level string, dim int) (*readout.Policy, bool, string) {
	key := policyKey(mode, level)
	if p, ok := s.levelPolicies[key]; ok && p.Dimension == dim {
		return p, true, s.levelSources[key]
	}
	diskPath := s.checkpointPath(mode, level)
	if p, err := readout.Load(diskPath); err == nil && p.Dimension == dim {
		s.levelPolicies[key] = p
		src := fmt.Sprintf("Checkpoint tersimpan: %s", diskPath)
		s.levelSources[key] = src
		return p, true, src
	}
	if s.activePolicy != nil && s.policyTrained && s.activePolicy.Dimension == dim {
		return s.activePolicy, true, s.policySource
	}
	return readout.New(dim), false, fmt.Sprintf("Belum ada model tersimpan untuk %s (%s)", level, mode)
}

func (s *Server) listSavedCheckpoints(mode string) []map[string]any {
	out := []map[string]any{}
	dir := filepath.Join(s.cfg.OutputDir, "checkpoints", mode)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return out
	}
	for _, e := range entries {
		if e.IsDir() || filepath.Ext(e.Name()) != ".json" {
			continue
		}
		lvl := e.Name()[:len(e.Name())-len(".json")]
		info, _ := e.Info()
		modTime := ""
		if info != nil {
			modTime = info.ModTime().Format("2006-01-02 15:04:05")
		}
		out = append(out, map[string]any{
			"level":    lvl,
			"mode":     mode,
			"path":     filepath.Join(dir, e.Name()),
			"modified": modTime,
		})
	}
	return out
}

func (s *Server) handleCheckpoints(w http.ResponseWriter, r *http.Request) {
	mode := r.URL.Query().Get("network_mode")
	if mode == "" {
		s.mu.Lock()
		mode = s.activeMode
		s.mu.Unlock()
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"network_mode": mode,
		"checkpoints":  s.listSavedCheckpoints(mode),
	})
}

func (s *Server) handleStatus(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ckptPath := filepath.Join(s.cfg.OutputDir, "checkpoint.json")
	_, ckptErr := os.Stat(ckptPath)
	resp := map[string]any{
		"network_mode":         s.activeMode,
		"neurons":              s.activeNeurons,
		"seed":                 s.activeSeed,
		"feature_dimension":    s.activeExtractor.Dimension(),
		"policy_trained":       s.policyTrained,
		"policy_source":        s.policySource,
		"trained_episodes":     s.trainedEpisodes,
		"is_training":          s.isTraining,
		"checkpoint_exists":    ckptErr == nil,
		"checkpoint_path":      ckptPath,
		"saved_checkpoints":    s.listSavedCheckpoints(s.activeMode),
		"connectome_available": s.connectomeAvailable,
		"output_dir":           s.cfg.OutputDir,
	}
	if s.connectomeMeta != nil {
		resp["connectome_meta"] = map[string]any{
			"neurons":     s.connectomeMeta.Neurons,
			"connections": s.connectomeMeta.Connections,
		}
	}
	writeJSON(w, http.StatusOK, resp)
}

func boardToDTO(b sokoban.Board) BoardDTO {
	st := b.Start()
	dto := BoardDTO{
		Width:   b.Width,
		Height:  b.Height,
		Walls:   make([][]int, 0, len(b.Walls)),
		Targets: make([][]int, 0, len(b.Targets)),
		Player:  []int{st.Player.Row, st.Player.Col},
		Boxes:   make([][]int, 0, len(st.Boxes)),
	}
	for p := range b.Walls {
		dto.Walls = append(dto.Walls, []int{p.Row, p.Col})
	}
	for p := range b.Targets {
		dto.Targets = append(dto.Targets, []int{p.Row, p.Col})
	}
	for _, p := range st.Boxes {
		dto.Boxes = append(dto.Boxes, []int{p.Row, p.Col})
	}
	return dto
}

func (s *Server) loadBoard(name string) (sokoban.Board, error) {
	s.mu.Lock()
	if b, ok := s.customLevels[name]; ok {
		s.mu.Unlock()
		return b, nil
	}
	s.mu.Unlock()
	return sokoban.Load(name)
}

func (s *Server) handleGenerateLevel(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req GenerateLevelRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid json: "+err.Error())
		return
	}
	if req.Width == 0 {
		req.Width = 7
	}
	if req.Height == 0 {
		req.Height = 6
	}
	if req.Boxes == 0 {
		req.Boxes = 1
	}
	if req.WallCount == 0 {
		req.WallCount = 4
	}
	if req.Seed == 0 {
		req.Seed = time.Now().UnixNano()
	}

	b, raw, minSteps, err := generateSolvableLevel(req)
	if err != nil {
		writeErr(w, http.StatusUnprocessableEntity, err.Error())
		return
	}

	s.mu.Lock()
	name := fmt.Sprintf("random%02d", len(s.customOrder)+1)
	s.customLevels[name] = b
	s.customRaw[name] = raw
	s.customOrder = append(s.customOrder, name)
	s.mu.Unlock()

	writeJSON(w, http.StatusOK, map[string]any{
		"name":      name,
		"width":     b.Width,
		"height":    b.Height,
		"boxes":     len(b.InitialBoxes),
		"targets":   len(b.Targets),
		"walls":     req.WallCount,
		"min_steps": minSteps,
		"seed":      req.Seed,
		"raw":       raw,
		"board":     boardToDTO(b),
	})
}

func (s *Server) handleLevels(w http.ResponseWriter, r *http.Request) {
	names := sokoban.LevelNames()
	out := make([]LevelInfo, 0, len(names)+len(s.customOrder))
	for _, name := range names {
		b, err := sokoban.Load(name)
		if err != nil {
			continue
		}
		out = append(out, LevelInfo{
			Name:    name,
			Width:   b.Width,
			Height:  b.Height,
			Boxes:   len(b.InitialBoxes),
			Targets: len(b.Targets),
			Raw:     b.Render(b.Start()),
			Board:   boardToDTO(b),
		})
	}
	s.mu.Lock()
	for _, name := range s.customOrder {
		b := s.customLevels[name]
		out = append(out, LevelInfo{
			Name:    name,
			Width:   b.Width,
			Height:  b.Height,
			Boxes:   len(b.InitialBoxes),
			Targets: len(b.Targets),
			Raw:     s.customRaw[name],
			Board:   boardToDTO(b),
		})
	}
	s.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"levels": out})
}

type PredictRequest struct {
	Level       string  `json:"level"`
	Player      []int   `json:"player"`
	Boxes       [][]int `json:"boxes"`
	NetworkMode string  `json:"network_mode"`
	Neurons     int     `json:"neurons"`
	Seed        int64   `json:"seed"`
}

func (s *Server) handlePredict(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req PredictRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid json: "+err.Error())
		return
	}
	b, err := s.loadBoard(req.Level)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	st := b.Start()
	if len(req.Player) == 2 {
		st.Player = game.Position{Row: req.Player[0], Col: req.Player[1]}
	}
	if len(req.Boxes) > 0 {
		boxes := make([]game.Position, len(req.Boxes))
		for i, bp := range req.Boxes {
			if len(bp) == 2 {
				boxes[i] = game.Position{Row: bp[0], Col: bp[1]}
			}
		}
		st.Boxes = boxes
	}

	s.mu.Lock()
	ex, err := s.getExtractorLocked(req.NetworkMode, req.Seed, req.Neurons)
	if err != nil {
		s.mu.Unlock()
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	mode := s.activeMode
	pol, trained, source := s.resolvePolicyLocked(mode, req.Level, ex.Dimension())
	s.mu.Unlock()

	x, err := ex.Extract(b, st)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}

	legal := train.Legal(b, st)
	legalNames := make([]string, len(legal))
	for i, a := range legal {
		legalNames[i] = a.String()
	}

	resp := map[string]any{
		"level":          req.Level,
		"network_mode":   mode,
		"policy_trained": trained,
		"policy_source":  source,
		"won":            b.Won(st),
		"deadlocked":     b.Deadlocked(st),
		"legal":          legalNames,
		"feature_dim":    len(x),
		"value":          pol.Value(x),
	}

	// Send a compact sample of the feature vector for visualization (max 64 values).
	sample := x
	if len(sample) > 64 {
		// Downsample evenly into 64 buckets.
		bucket := make([]float64, 64)
		stride := float64(len(x)) / 64.0
		for i := 0; i < 64; i++ {
			start := int(float64(i) * stride)
			end := int(float64(i+1) * stride)
			if end <= start {
				end = start + 1
			}
			if end > len(x) {
				end = len(x)
			}
			sum := 0.0
			for j := start; j < end; j++ {
				sum += x[j]
			}
			bucket[i] = sum / float64(end-start)
		}
		sample = bucket
	}
	resp["features_sample"] = sample

	if len(legal) > 0 {
		probs, err := pol.Probs(x, legal)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		best := legal[0]
		for _, a := range legal {
			if probs[a] > probs[best] {
				best = a
			}
		}
		resp["probs"] = map[string]float64{
			"UP":    probs[game.Up],
			"DOWN":  probs[game.Down],
			"LEFT":  probs[game.Left],
			"RIGHT": probs[game.Right],
		}
		resp["chosen_action"] = best.String()
	} else {
		resp["probs"] = map[string]float64{"UP": 0, "DOWN": 0, "LEFT": 0, "RIGHT": 0}
		resp["chosen_action"] = ""
	}

	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleLoadCheckpoint(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	ckptPath := filepath.Join(s.cfg.OutputDir, "checkpoint.json")
	p, err := readout.Load(ckptPath)
	if err != nil {
		writeErr(w, http.StatusNotFound, "checkpoint tidak ditemukan di "+ckptPath+": "+err.Error())
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.activeExtractor.Dimension() != p.Dimension {
		writeErr(w, http.StatusBadRequest, fmt.Sprintf("dimensi checkpoint (%d) tidak cocok dengan mode jaringan aktif (%s, dimensi %d)", p.Dimension, s.activeMode, s.activeExtractor.Dimension()))
		return
	}
	s.activePolicy = p
	s.policyTrained = true
	s.policySource = ckptPath
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":        true,
		"source":    ckptPath,
		"dimension": p.Dimension,
	})
}

func (s *Server) handleResetPolicy(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.activePolicy = readout.New(s.activeExtractor.Dimension())
	s.policyTrained = false
	s.trainedEpisodes = 0
	s.policySource = "Direset (belum dilatih)"
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (s *Server) handleTrainStop(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	s.mu.Lock()
	cancel := s.trainCancel
	s.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (s *Server) handleTrainLast(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	defer s.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{
		"metrics": s.lastMetrics,
		"trace":   s.lastTrace,
	})
}

type EvalRequest struct {
	NetworkMode          string  `json:"network_mode"`
	Neurons              int     `json:"neurons"`
	Seed                 int64   `json:"seed"`
	MaxSteps             int     `json:"max_steps"`
	Levels               string  `json:"levels"`
	TrainedLevels        string  `json:"trained_levels"`
	ConvergenceWindow    int     `json:"convergence_window"`
	ConvergenceTolerance float64 `json:"convergence_tolerance"`
	RandomEpisodes       int     `json:"random_episodes"`
	SaveReport           bool    `json:"save_report"`
}

func (s *Server) handleEval(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost && r.Method != http.MethodGet {
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	req := EvalRequest{
		MaxSteps:             100,
		Levels:               "all",
		ConvergenceTolerance: 5.0,
	}
	if r.Method == http.MethodPost && r.Body != nil {
		_ = json.NewDecoder(r.Body).Decode(&req)
	} else {
		req.NetworkMode = r.URL.Query().Get("network_mode")
		req.Neurons = parseIntParam(r, "neurons", s.cfg.Neurons)
		req.Seed = parseInt64Param(r, "seed", s.cfg.Seed)
		req.MaxSteps = parseIntParam(r, "max_steps", 100)
		if lvls := r.URL.Query().Get("levels"); lvls != "" {
			req.Levels = lvls
		}
		req.TrainedLevels = r.URL.Query().Get("trained_levels")
		req.ConvergenceWindow = parseIntParam(r, "convergence_window", 0)
		req.ConvergenceTolerance = parseFloatParam(r, "convergence_tolerance", 5.0)
		req.RandomEpisodes = parseIntParam(r, "random_episodes", 0)
		req.SaveReport = r.URL.Query().Get("save_report") == "true"
	}
	if req.MaxSteps <= 0 {
		req.MaxSteps = 100
	}
	if strings.TrimSpace(req.Levels) == "" {
		req.Levels = "all"
	}

	var evalLevels []train.Level
	if strings.EqualFold(strings.TrimSpace(req.Levels), "all") {
		for _, name := range sokoban.LevelNames() {
			if b, err := sokoban.Load(name); err == nil {
				evalLevels = append(evalLevels, train.Level{Name: name, Board: b})
			}
		}
	} else {
		for _, raw := range strings.Split(req.Levels, ",") {
			name := strings.TrimSpace(raw)
			if name == "" {
				continue
			}
			b, err := s.loadBoard(name)
			if err != nil {
				writeErr(w, http.StatusBadRequest, err.Error())
				return
			}
			evalLevels = append(evalLevels, train.Level{Name: name, Board: b})
		}
	}
	if len(evalLevels) == 0 {
		writeErr(w, http.StatusBadRequest, "tidak ada level evaluasi yang valid")
		return
	}

	s.mu.Lock()
	ex, err := s.getExtractorLocked(req.NetworkMode, req.Seed, req.Neurons)
	if err != nil {
		s.mu.Unlock()
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	mode := s.activeMode
	var pol *readout.Policy
	ckptSource := s.policySource
	if s.activePolicy != nil && s.policyTrained && s.activePolicy.Dimension == ex.Dimension() {
		pol = clonePolicy(s.activePolicy)
	} else {
		diskCkpt := filepath.Join(s.cfg.OutputDir, "checkpoint.json")
		if loaded, lerr := readout.Load(diskCkpt); lerr == nil && loaded.Dimension == ex.Dimension() {
			pol = loaded
			ckptSource = diskCkpt
		} else {
			pol = readout.New(ex.Dimension())
			ckptSource = "belum dilatih"
		}
	}
	var trainingMetrics []train.Metric
	if len(s.lastMetrics) > 0 {
		trainingMetrics = append([]train.Metric(nil), s.lastMetrics...)
	}
	s.mu.Unlock()

	if len(trainingMetrics) == 0 {
		if loaded, lerr := eval.LoadTrainingMetrics(filepath.Join(s.cfg.OutputDir, "training.json")); lerr == nil {
			trainingMetrics = loaded
		}
	}

	var trainedLevels []string
	for _, raw := range strings.Split(req.TrainedLevels, ",") {
		if name := strings.TrimSpace(raw); name != "" {
			trainedLevels = append(trainedLevels, name)
		}
	}

	seed := req.Seed
	if seed == 0 {
		seed = s.cfg.Seed
	}
	report, err := eval.RunSuite(evalLevels, pol, ex, eval.SuiteOptions{
		Mode:                 mode,
		Checkpoint:           ckptSource,
		MaxSteps:             req.MaxSteps,
		TrainingMetrics:      trainingMetrics,
		TrainedLevels:        trainedLevels,
		ConvergenceWindow:    req.ConvergenceWindow,
		ConvergenceTolerance: req.ConvergenceTolerance,
		RandomEpisodes:       req.RandomEpisodes,
		Seed:                 seed,
	})
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if req.SaveReport {
		if err := os.MkdirAll(s.cfg.OutputDir, 0755); err == nil {
			_ = eval.SaveReport(filepath.Join(s.cfg.OutputDir, "evaluation.json"), report)
		}
	}
	writeJSON(w, http.StatusOK, report)
}

func parseIntParam(r *http.Request, key string, def int) int {
	v := r.URL.Query().Get(key)
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return def
	}
	return n
}

func parseFloatParam(r *http.Request, key string, def float64) float64 {
	v := r.URL.Query().Get(key)
	if v == "" {
		return def
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		return def
	}
	return f
}

func parseInt64Param(r *http.Request, key string, def int64) int64 {
	v := r.URL.Query().Get(key)
	if v == "" {
		return def
	}
	n, err := strconv.ParseInt(v, 10, 64)
	if err != nil {
		return def
	}
	return n
}

func (s *Server) handleTrainStream(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeErr(w, http.StatusInternalServerError, "streaming not supported")
		return
	}

	levelName := r.URL.Query().Get("level")
	if levelName == "" {
		levelName = "level01"
	}
	mode := r.URL.Query().Get("network_mode")
	if mode == "" {
		mode = "lightweight"
	}
	episodes := parseIntParam(r, "episodes", 80)
	if episodes < 1 {
		episodes = 1
	}
	if episodes > 100000 {
		episodes = 100000
	}
	maxSteps := parseIntParam(r, "max_steps", 60)
	if maxSteps < 5 {
		maxSteps = 5
	}
	lr := parseFloatParam(r, "lr", 0.05)
	gamma := parseFloatParam(r, "gamma", 0.99)
	seed := parseInt64Param(r, "seed", s.cfg.Seed)
	neurons := parseIntParam(r, "neurons", s.cfg.Neurons)
	save := r.URL.Query().Get("save") == "true"
	shaping := r.URL.Query().Get("shaping") == "true"
	resume := r.URL.Query().Get("resume") == "true"

	var levels []train.Level
	if levelName == "all" {
		for _, n := range sokoban.LevelNames() {
			b, err := sokoban.Load(n)
			if err == nil {
				levels = append(levels, train.Level{Name: n, Board: b})
			}
		}
		s.mu.Lock()
		for _, n := range s.customOrder {
			levels = append(levels, train.Level{Name: n, Board: s.customLevels[n]})
		}
		s.mu.Unlock()
	} else {
		b, err := s.loadBoard(levelName)
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		levels = append(levels, train.Level{Name: levelName, Board: b})
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	sendEvent := func(event string, data any) {
		b, err := json.Marshal(data)
		if err != nil {
			return
		}
		fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, string(b))
		flusher.Flush()
	}

	s.mu.Lock()
	if s.trainCancel != nil {
		s.trainCancel()
	}
	ctx, cancel := context.WithCancel(r.Context())
	s.trainCancel = cancel
	s.isTraining = true
	ex, err := s.getExtractorLocked(mode, seed, neurons)
	if err != nil {
		s.isTraining = false
		s.trainCancel = nil
		s.mu.Unlock()
		sendEvent("error", map[string]string{"error": err.Error()})
		return
	}
	// Resume from saved per-level policy when requested; otherwise start fresh.
	var pol *readout.Policy
	resumed := false
	if resume && levelName != "all" {
		existing, trained, _ := s.resolvePolicyLocked(mode, levelName, ex.Dimension())
		if trained {
			pol = clonePolicy(existing)
			resumed = true
		}
	}
	if pol == nil {
		pol = readout.New(ex.Dimension())
	}
	s.mu.Unlock()

	defer func() {
		s.mu.Lock()
		s.isTraining = false
		s.trainCancel = nil
		s.mu.Unlock()
		cancel()
	}()

	rng := rand.New(rand.NewSource(seed))
	metrics := make([]train.Metric, 0, episodes)
	var lastTrace []TraceStep
	trainStart := time.Now()

	sendEvent("start", map[string]any{
		"level":        levelName,
		"network_mode": mode,
		"episodes":     episodes,
		"feature_dim":  ex.Dimension(),
		"shaping":      shaping,
		"resumed":      resumed,
	})

	var bestPolicy *readout.Policy
	bestWins := -1
	bestSteps := 1 << 30
	bestReward := math.Inf(-1)
	bestEpisode := 0
	evalEvery := episodes / 40
	if evalEvery < 10 {
		evalEvery = 10
	}
	firstWinEvaluated := false

	considerBest := func(ep int) {
		wins, totalR, totalS := greedyEvalScore(levels, pol, ex, maxSteps)
		better := false
		if wins > bestWins {
			better = true
		} else if wins == bestWins {
			if wins > 0 && totalS < bestSteps {
				better = true
			} else if totalS == bestSteps && totalR > bestReward {
				better = true
			} else if wins == 0 && totalR > bestReward {
				better = true
			}
		}
		if better {
			bestPolicy = clonePolicy(pol)
			bestWins = wins
			bestSteps = totalS
			bestReward = totalR
			bestEpisode = ep
		}
	}

	stopped := false
	for ep := 1; ep <= episodes; ep++ {
		select {
		case <-ctx.Done():
			stopped = true
		default:
		}
		if stopped {
			break
		}

		epStart := time.Now()
		lvl := levels[(ep-1)%len(levels)]
		board := lvl.Board
		state := board.Start()
		transitions := []readout.Transition{}
		epTrace := []TraceStep{}
		epRewards := []float64{}
		visited := map[string]int{board.Key(state): 1}
		reward := 0.0
		steps := 0
		success, deadlock, timeout := false, false, false

		for step := 0; step < maxSteps; step++ {
			x, e := ex.Extract(board, state)
			if e != nil {
				sendEvent("error", map[string]string{"error": e.Error()})
				return
			}
			legal := train.Legal(board, state)
			if len(legal) == 0 {
				deadlock = true
				reward -= 10
				if len(epRewards) > 0 {
					epRewards[len(epRewards)-1] -= 10
					epTrace[len(epTrace)-1].Reward -= 10
				}
				break
			}
			probs, e := pol.Probs(x, legal)
			if e != nil {
				sendEvent("error", map[string]string{"error": e.Error()})
				return
			}
			val := pol.Value(x)
			a := readout.Sample(probs, legal, rng)
			transitions = append(transitions, readout.Transition{
				Features: pol.PrepareInput(x),
				Action:   a,
				Probs:    probs,
				Value:    val,
			})

			prevState := state
			next, moved, e := board.Step(state, a)
			if e != nil {
				sendEvent("error", map[string]string{"error": e.Error()})
				return
			}
			steps++
			stepReward := -1.0
			if !moved {
				stepReward = -2.0
			}

			if shaping {
				prevOn := countBoxesOnTarget(board, prevState)
				nextOn := countBoxesOnTarget(board, next)
				stepReward += float64(nextOn-prevOn) * 20.0

				prevBoxDist := sumBoxToNearestTarget(board, prevState)
				nextBoxDist := sumBoxToNearestTarget(board, next)
				stepReward += float64(prevBoxDist-nextBoxDist) * 2.0

				if nextBoxDist == prevBoxDist {
					prevPDist := playerToNearestUnplacedBox(board, prevState)
					nextPDist := playerToNearestUnplacedBox(board, next)
					if prevPDist > 0 && nextPDist > 0 {
						stepReward += float64(prevPDist-nextPDist) * 0.4
					}
				}

				k := board.Key(next)
				if visited[k] > 0 {
					stepReward -= 1.5
				}
				visited[k]++
			}

			stepEndedWin := false
			stepEndedDead := false
			if board.Won(next) {
				stepReward += 100
				success = true
				stepEndedWin = true
			}
			state = next
			if !stepEndedWin && board.Deadlocked(state) {
				stepReward -= 10
				deadlock = true
				stepEndedDead = true
			}

			reward += stepReward
			epRewards = append(epRewards, stepReward)

			legalStrs := make([]string, len(legal))
			for i, la := range legal {
				legalStrs[i] = la.String()
			}
			epTrace = append(epTrace, TraceStep{
				Step:   steps,
				Action: a.String(),
				Reward: stepReward,
				Value:  val,
				Probs:  probs,
				Legal:  legalStrs,
			})

			if stepEndedWin || stepEndedDead {
				break
			}
		}

		if !success && !deadlock {
			timeout = true
		}

		// Standard discounted return: G_t = r_t + gamma * G_{t+1}.
		ret := 0.0
		for i := len(transitions) - 1; i >= 0; i-- {
			ret = epRewards[i] + gamma*ret
			transitions[i].Return = ret
			if i < len(epTrace) {
				epTrace[i].Return = ret
				epTrace[i].Advantage = ret - transitions[i].Value
			}
		}
		if pol.HiddenDim > 0 {
			pol.UpdateWithOptions(transitions, lr, readout.UpdateOptions{NormalizeAdvantage: true, EntropyCoef: 0.05})
		} else {
			stabilizedUpdate(pol, transitions, lr)
		}

		m := train.Metric{
			Episode:    ep,
			Level:      lvl.Name,
			Reward:     reward,
			Steps:      steps,
			Success:    success,
			Deadlock:   deadlock,
			Timeout:    timeout,
			DurationMS: time.Since(epStart).Milliseconds(),
		}
		metrics = append(metrics, m)
		lastTrace = epTrace

		sendEvent("episode", m)

		if (success && !firstWinEvaluated) || ep%evalEvery == 0 || ep == episodes {
			if success {
				firstWinEvaluated = true
			}
			considerBest(ep)
		}
	}

	if bestPolicy != nil {
		pol = bestPolicy
	}

	// Store trained policy in memory (both active and per-level key).
	s.mu.Lock()
	s.activePolicy = pol
	s.policyTrained = true
	s.trainedEpisodes = len(metrics)
	s.lastMetrics = metrics
	s.lastTrace = lastTrace
	srcLabel := fmt.Sprintf("Model tersimpan: %s (%s, %d episode)", levelName, mode, len(metrics))
	if bestEpisode > 0 {
		srcLabel = fmt.Sprintf("Best model: %s (%s, ep %d/%d, menang greedy %d/%d)", levelName, mode, bestEpisode, len(metrics), bestWins, len(levels))
	}
	s.policySource = srcLabel
	if levelName != "all" {
		key := policyKey(mode, levelName)
		s.levelPolicies[key] = pol
		s.levelSources[key] = srcLabel
	} else {
		for _, lvl := range levels {
			key := policyKey(mode, lvl.Name)
			s.levelPolicies[key] = pol
			s.levelSources[key] = srcLabel
		}
	}
	s.mu.Unlock()

	savedPath := ""
	if save && len(metrics) > 0 {
		if err := os.MkdirAll(s.cfg.OutputDir, 0755); err == nil {
			ckpt := filepath.Join(s.cfg.OutputDir, "checkpoint.json")
			_ = pol.Save(ckpt)
			saveMetrics(s.cfg.OutputDir, metrics)
			savedPath = ckpt
		}
		perLvlDir := filepath.Join(s.cfg.OutputDir, "checkpoints", mode)
		if err := os.MkdirAll(perLvlDir, 0755); err == nil {
			if levelName != "all" {
				pPath := s.checkpointPath(mode, levelName)
				if err := pol.Save(pPath); err == nil {
					savedPath = pPath
					s.mu.Lock()
					s.levelSources[policyKey(mode, levelName)] = fmt.Sprintf("Checkpoint tersimpan: %s", pPath)
					s.mu.Unlock()
				}
			} else {
				for _, lvl := range levels {
					pPath := s.checkpointPath(mode, lvl.Name)
					_ = pol.Save(pPath)
				}
				savedPath = perLvlDir
			}
		}
	}

	// Limit trace sent over SSE so payload stays snappy.
	traceOut := lastTrace
	if len(traceOut) > 40 {
		traceOut = traceOut[len(traceOut)-40:]
	}

	sendEvent("done", map[string]any{
		"stopped":      stopped,
		"episodes":     len(metrics),
		"elapsed_ms":   time.Since(trainStart).Milliseconds(),
		"saved_path":   savedPath,
		"trace":        traceOut,
		"policy_info":  s.policySource,
		"resumed":      resumed,
		"best_episode": bestEpisode,
		"best_wins":    bestWins,
		"best_total":   len(levels),
		"best_steps":   bestSteps,
		"best_reward":  bestReward,
	})
}

func saveMetrics(outputDir string, metrics []train.Metric) {
	if f, err := os.Create(filepath.Join(outputDir, "training.csv")); err == nil {
		w := csv.NewWriter(f)
		_ = w.Write([]string{"episode", "level", "reward", "steps", "success", "deadlock", "timeout", "duration_ms"})
		for _, m := range metrics {
			_ = w.Write([]string{
				fmt.Sprint(m.Episode),
				m.Level,
				fmt.Sprint(m.Reward),
				fmt.Sprint(m.Steps),
				fmt.Sprint(m.Success),
				fmt.Sprint(m.Deadlock),
				fmt.Sprint(m.Timeout),
				fmt.Sprint(m.DurationMS),
			})
		}
		w.Flush()
		_ = f.Close()
	}
	if b, err := json.MarshalIndent(metrics, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(outputDir, "training.json"), b, 0644)
	}
}

func absInt(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func manhattan(a, b game.Position) int {
	return absInt(a.Row-b.Row) + absInt(a.Col-b.Col)
}

func countBoxesOnTarget(b sokoban.Board, s sokoban.State) int {
	n := 0
	for _, p := range s.Boxes {
		if b.Targets[p] {
			n++
		}
	}
	return n
}

func sumBoxToNearestTarget(b sokoban.Board, s sokoban.State) int {
	total := 0
	for _, box := range s.Boxes {
		if b.Targets[box] {
			continue
		}
		best := 1 << 30
		for t := range b.Targets {
			if d := manhattan(box, t); d < best {
				best = d
			}
		}
		if best < 1<<30 {
			total += best
		}
	}
	return total
}

func playerToNearestUnplacedBox(b sokoban.Board, s sokoban.State) int {
	best := 1 << 30
	for _, box := range s.Boxes {
		if b.Targets[box] {
			continue
		}
		if d := manhattan(s.Player, box); d < best {
			best = d
		}
	}
	if best == 1<<30 {
		return 0
	}
	return best
}

// stabilizedUpdate applies REINFORCE with clipped scaled advantages,
// entropy regularization (prevents policy collapse), and gradient clipping.
func stabilizedUpdate(p *readout.Policy, batch []readout.Transition, lr float64) {
	if len(batch) == 0 {
		return
	}
	const entropyBeta = 0.05
	const maxGradNorm = 5.0

	gw := make([][]float64, 4)
	for a := range gw {
		gw[a] = make([]float64, p.Dimension)
	}
	gb := make([]float64, 4)
	gv := make([]float64, p.Dimension)
	gc := 0.0

	for _, t := range batch {
		// Scale and clamp advantage so a single +100 win never saturates softmax.
		adv := (t.Return - t.Value) / 25.0
		if adv > 3.0 {
			adv = 3.0
		} else if adv < -3.0 {
			adv = -3.0
		}

		// Entropy of legal action distribution.
		entropy := 0.0
		for a := 0; a < 4; a++ {
			if t.Probs[a] > 1e-12 {
				entropy -= t.Probs[a] * math.Log(t.Probs[a])
			}
		}

		for a := 0; a < 4; a++ {
			pa := t.Probs[a]
			if pa == 0 {
				continue
			}
			chosen := 0.0
			if a == int(t.Action) {
				chosen = 1.0
			}
			dz := adv * (pa - chosen)
			// Add entropy gradient to discourage premature collapse.
			if pa > 1e-12 {
				dz += entropyBeta * pa * (math.Log(pa) + entropy)
			}
			for i, x := range t.Features {
				gw[a][i] += dz * x
			}
			gb[a] += dz
		}

		dv := (t.Value - t.Return) / 25.0
		if dv > 3.0 {
			dv = 3.0
		} else if dv < -3.0 {
			dv = -3.0
		}
		for i, x := range t.Features {
			gv[i] += dv * x
		}
		gc += dv
	}

	invN := 1.0 / float64(len(batch))
	normSq := 0.0
	for a := 0; a < 4; a++ {
		for i := range gw[a] {
			gw[a][i] *= invN
			normSq += gw[a][i] * gw[a][i]
		}
		gb[a] *= invN
		normSq += gb[a] * gb[a]
	}
	clip := 1.0
	if norm := math.Sqrt(normSq); norm > maxGradNorm {
		clip = maxGradNorm / norm
	}

	for a := 0; a < 4; a++ {
		for i := range p.Weights[a] {
			p.Weights[a][i] -= lr * clip * gw[a][i]
		}
		p.Bias[a] -= lr * clip * gb[a]
	}
	vScale := lr * 0.5 * invN
	for i := range p.ValueWeights {
		p.ValueWeights[i] -= vScale * gv[i]
	}
	p.ValueBias -= vScale * gc
}

func clonePolicy(p *readout.Policy) *readout.Policy {
	cp := &readout.Policy{
		Dimension:    p.Dimension,
		HiddenDim:    p.HiddenDim,
		Weights:      make([][]float64, len(p.Weights)),
		Bias:         append([]float64(nil), p.Bias...),
		ValueWeights: append([]float64(nil), p.ValueWeights...),
		ValueBias:    p.ValueBias,
	}
	for i := range p.Weights {
		cp.Weights[i] = append([]float64(nil), p.Weights[i]...)
	}
	if len(p.HiddenW) > 0 {
		cp.HiddenW = make([][]float64, len(p.HiddenW))
		for i := range p.HiddenW {
			cp.HiddenW[i] = append([]float64(nil), p.HiddenW[i]...)
		}
	}
	if len(p.HiddenB) > 0 {
		cp.HiddenB = append([]float64(nil), p.HiddenB...)
	}
	if p.Normalizer != nil {
		cp.Normalizer = &readout.Normalizer{
			Dimension: p.Normalizer.Dimension,
			Count:     p.Normalizer.Count,
			Mean:      append([]float64(nil), p.Normalizer.Mean...),
			M2:        append([]float64(nil), p.Normalizer.M2...),
			TopK:      p.Normalizer.TopK,
			Active:    append([]bool(nil), p.Normalizer.Active...),
		}
	}
	return cp
}

func greedyEvalScore(levels []train.Level, pol *readout.Policy, ex *features.Extractor, maxSteps int) (wins int, totalReward float64, totalSteps int) {
	for _, lvl := range levels {
		b := lvl.Board
		st := b.Start()
		epR := 0.0
		steps := 0
		for step := 0; step < maxSteps; step++ {
			x, err := ex.Extract(b, st)
			if err != nil {
				break
			}
			legal := train.Legal(b, st)
			if len(legal) == 0 {
				epR -= 10
				break
			}
			probs, err := pol.Probs(x, legal)
			if err != nil {
				break
			}
			best := legal[0]
			for _, a := range legal {
				if probs[a] > probs[best] {
					best = a
				}
			}
			next, moved, err := b.Step(st, best)
			if err != nil {
				break
			}
			steps++
			if !moved {
				epR -= 2
			} else {
				epR -= 1
			}
			st = next
			if b.Won(st) {
				epR += 100
				wins++
				break
			}
			if b.Deadlocked(st) {
				epR -= 10
				break
			}
		}
		totalReward += epR
		totalSteps += steps
	}
	return wins, totalReward, totalSteps
}
