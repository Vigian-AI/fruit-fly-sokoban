package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"sokoban-fruit-fly/internal/config"
	"sokoban-fruit-fly/internal/connectome"
	"sokoban-fruit-fly/internal/download"
	"sokoban-fruit-fly/internal/eval"
	"sokoban-fruit-fly/internal/features"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/readout"
	"sokoban-fruit-fly/internal/retina"
	"sokoban-fruit-fly/internal/train"
	"sokoban-fruit-fly/internal/web"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		return
	}
	switch os.Args[1] {
	case "games":
		gamesCommand(os.Args[2:])
	case "download":
		downloadCommand(os.Args[2:])
	case "build":
		buildCommand(os.Args[2:])
	case "train":
		trainCommand(os.Args[2:])
	case "eval":
		evalCommand(os.Args[2:])
	case "features":
		featuresCommand(os.Args[2:])
	case "play":
		playCommand(os.Args[2:])
	case "web":
		webCommand(os.Args[2:])
	default:
		usage()
	}
}

func usage() { fmt.Println("fly {games|download|build|features|train|eval|play|web} [options]") }

func extractConfigPath(args []string) string {
	path := config.DefaultPath
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			break
		}
		if arg == "-config" || arg == "--config" {
			if i+1 < len(args) {
				path = args[i+1]
				i++
			}
			continue
		}
		if v, ok := strings.CutPrefix(arg, "-config="); ok {
			path = v
		} else if v, ok := strings.CutPrefix(arg, "--config="); ok {
			path = v
		}
	}
	return path
}

func loadCommandConfig(args []string) (string, config.Config, error) {
	path := extractConfigPath(args)
	cfg, err := config.Load(path)
	if err != nil {
		return "", config.Config{}, err
	}
	return path, cfg, nil
}

func gamesCommand(args []string) {
	cfgPath, cfg, err := loadCommandConfig(args)
	if err != nil {
		fatal(err)
	}
	fs := flag.NewFlagSet("games", flag.ExitOnError)
	_ = fs.String("config", cfgPath, "path to JSON configuration file")
	levelsDir := fs.String("levels-dir", cfg.LevelsDir, "directory containing Sokoban .txt level files")
	fs.Parse(args)
	names, err := sokoban.LevelNamesInDir(*levelsDir)
	if err != nil {
		fatal(err)
	}
	fmt.Printf("sokoban: %s\n", strings.Join(names, ", "))
}

func downloadCommand(args []string) {
	cfgPath, cfg, err := loadCommandConfig(args)
	if err != nil {
		fatal(err)
	}
	fs := flag.NewFlagSet("download", flag.ExitOnError)
	_ = fs.String("config", cfgPath, "path to JSON configuration file")
	dir := fs.String("raw-dir", cfg.RawDir, "directory for the MaleCNS feather tables")
	fs.Parse(args)
	if err := download.All(*dir); err != nil {
		fatal(fmt.Errorf("download connectome dataset: %w", err))
	}
	fmt.Printf("connectome tables are ready in %s\n", *dir)
}

func buildCommand(args []string) {
	cfgPath, appCfg, err := loadCommandConfig(args)
	if err != nil {
		fatal(err)
	}
	fs := flag.NewFlagSet("build", flag.ExitOnError)
	_ = fs.String("config", cfgPath, "path to JSON configuration file")
	rawDir := fs.String("raw-dir", appCfg.RawDir, "directory containing the MaleCNS feather tables")
	graphDir := fs.String("graph-dir", appCfg.GraphDir, "output directory for graph.bin and meta.json")
	minSynapses := fs.Int64("min-synapses", appCfg.MinSynapses, "minimum synapse count per directed edge")
	gain := fs.Float64("synaptic-gain", appCfg.SynapticGain, "synaptic weight gain scaling")
	fs.Parse(args)
	cfg := connectome.DefaultBuildConfig(*rawDir, *graphDir)
	cfg.MinSynapses = *minSynapses
	cfg.SynapticGain = float32(*gain)
	start := time.Now()
	g, meta, err := connectome.Build(cfg)
	if err != nil {
		fatal(fmt.Errorf("build connectome graph: %w", err))
	}
	fmt.Printf("built FLYGRAPH2 in %s: neurons=%d connections=%d sensor_pools=[%d,%d] readout=%d out=%s\n",
		time.Since(start).Round(time.Millisecond),
		meta.Neurons, meta.Connections,
		len(g.SensorPools[0]), len(g.SensorPools[1]),
		len(g.Readout), *graphDir)
}

type commonFlags struct {
	level           *string
	levels          *string
	levelsDir       *string
	neurons         *int
	seed            *int64
	maxSteps        *int
	out             *string
	config          *string
	mode            *string
	graphDir        *string
	ticks           *int
	featureWindows  *int
	stimulusCurrent *float64
	neuronThreshold *float64
}

func common(fs *flag.FlagSet, cfgPath string, cfg config.Config) commonFlags {
	return commonFlags{
		level:           fs.String("level", cfg.Level, "level name, .txt file path, comma-separated list, or all"),
		levels:          fs.String("levels", "", "optional alias for -level (comma-separated level names, .txt paths, or all)"),
		levelsDir:       fs.String("levels-dir", cfg.LevelsDir, "directory containing Sokoban .txt level files"),
		neurons:         fs.Int("neurons", cfg.Neurons, "number of simulated neurons"),
		seed:            fs.Int64("seed", cfg.Seed, "random seed"),
		maxSteps:        fs.Int("max-steps", cfg.MaxSteps, "episode step limit"),
		out:             fs.String("output-dir", cfg.OutputDir, "output directory"),
		config:          fs.String("config", cfgPath, "path to JSON configuration file"),
		mode:            fs.String("network-mode", cfg.NetworkMode, "network mode: connectome or lightweight"),
		graphDir:        fs.String("graph-dir", cfg.GraphDir, "directory containing graph.bin and meta.json"),
		ticks:           fs.Int("connectome-ticks", cfg.ConnectomeTicks, "simulation ticks for connectome mode"),
		featureWindows:  fs.Int("feature-windows", cfg.FeatureWindows, "temporal readout windows for connectome mode (e.g. 1 or 4)"),
		stimulusCurrent: fs.Float64("stimulus-current", cfg.StimulusCurrent, "photoreceptor stimulus current for connectome mode"),
		neuronThreshold: fs.Float64("neuron-threshold", cfg.NeuronThreshold, "LIF firing threshold for connectome mode"),
	}
}

func loadLevels(levelsDir, levelSpec, levelsSpec string) ([]train.Level, error) {
	spec := strings.TrimSpace(levelSpec)
	if strings.TrimSpace(levelsSpec) != "" {
		spec = strings.TrimSpace(levelsSpec)
	}
	if spec == "" {
		return nil, fmt.Errorf("at least one level must be specified")
	}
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
			allNames, err := sokoban.LevelNamesInDir(levelsDir)
			if err != nil {
				return nil, err
			}
			for _, builtIn := range allNames {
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
		b, err := sokoban.LoadFromDir(levelsDir, name)
		if err != nil {
			return nil, err
		}
		displayName := name
		if strings.HasSuffix(strings.ToLower(displayName), ".txt") {
			displayName = strings.TrimSuffix(filepath.Base(displayName), filepath.Ext(displayName))
		}
		out = append(out, train.Level{Name: displayName, Board: b})
	}
	return out, nil
}

func extractor(cf commonFlags) (*features.Extractor, error) {
	if *cf.mode == "lightweight" {
		return features.New(*cf.seed, *cf.neurons), nil
	}
	if *cf.mode != "connectome" {
		return nil, fmt.Errorf("unknown network mode %q", *cf.mode)
	}
	g, _, err := connectome.Load(*cf.graphDir)
	if err != nil {
		return nil, err
	}
	return features.NewConnectomeWithOptions(g, retina.ConnectomeOptions{
		Ticks:           *cf.ticks,
		Windows:         *cf.featureWindows,
		StimulusCurrent: float32(*cf.stimulusCurrent),
		Threshold:       float32(*cf.neuronThreshold),
	})
}

func trainCommand(args []string) {
	cfgPath, appCfg, err := loadCommandConfig(args)
	if err != nil {
		fatal(err)
	}
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	cf := common(fs, cfgPath, appCfg)
	episodes := fs.Int("episodes", appCfg.Episodes, "training episodes")
	lr := fs.Float64("learning-rate", appCfg.LearningRate, "policy learning rate")
	gamma := fs.Float64("gamma", appCfg.Gamma, "discount factor")
	maxVisits := fs.Int("max-state-visits", appCfg.MaxStateVisits, "maximum visits to the same state before loop termination")
	shaping := fs.Float64("shaping-scale", appCfg.ShapingScale, "potential-based box-target distance reward shaping scale (0 disables)")
	normFeatures := fs.Bool("normalize-features", appCfg.NormalizeFeatures, "standardize features online and mask silent/constant neurons")
	topK := fs.Int("top-k-features", appCfg.TopKFeatures, "keep only top-K highest-variance neurons when normalizing (0 keeps all varying)")
	normAdv := fs.Bool("normalize-advantage", appCfg.NormalizeAdvantage, "normalize policy advantages per update batch")
	batchEps := fs.Int("batch-episodes", appCfg.BatchEpisodes, "number of episodes accumulated per policy update")
	entropyCoef := fs.Float64("entropy-coef", appCfg.EntropyCoef, "entropy regularization bonus coefficient")
	tempStart := fs.Float64("temp-start", appCfg.TempStart, "initial softmax sampling temperature")
	tempEnd := fs.Float64("temp-end", appCfg.TempEnd, "final softmax sampling temperature")
	hiddenDim := fs.Int("hidden-dim", appCfg.HiddenDim, "hidden units for optional 1-hidden-layer MLP head (0 = linear)")
	resume := fs.String("resume", "", "optional path to an existing checkpoint.json to continue training")
	fs.Parse(args)
	levels, e := loadLevels(*cf.levelsDir, *cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(cf)
	if e != nil {
		fatal(e)
	}
	var p *readout.Policy
	if strings.TrimSpace(*resume) != "" {
		p, e = readout.Load(strings.TrimSpace(*resume))
		if e != nil {
			fatal(fmt.Errorf("resume checkpoint: %w", e))
		}
		if p.Dimension != f.Dimension() {
			fatal(fmt.Errorf("checkpoint dimension %d does not match extractor dimension %d", p.Dimension, f.Dimension()))
		}
	} else {
		p = readout.NewMLP(f.Dimension(), *hiddenDim, *cf.seed)
	}
	cfg := train.Config{
		Episodes:           *episodes,
		MaxSteps:           *cf.maxSteps,
		MaxStateVisits:     *maxVisits,
		LearningRate:       *lr,
		Gamma:              *gamma,
		Seed:               *cf.seed,
		Neurons:            *cf.neurons,
		ShapingScale:       *shaping,
		NormalizeFeatures:  *normFeatures,
		TopKFeatures:       *topK,
		NormalizeAdvantage: *normAdv,
		BatchEpisodes:      *batchEps,
		EntropyCoef:        *entropyCoef,
		TempStart:          *tempStart,
		TempEnd:            *tempEnd,
	}
	metrics, e := (&train.Trainer{Levels: levels, Extractor: f.Extract, Policy: p, Config: cfg}).Run(*cf.out)
	if e != nil {
		fatal(e)
	}
	if e = p.Save(filepath.Join(*cf.out, "checkpoint.json")); e != nil {
		fatal(e)
	}
	levelNames := make([]string, len(levels))
	for i, l := range levels {
		levelNames[i] = l.Name
	}
	wins := 0
	for _, m := range metrics {
		if m.Success {
			wins++
		}
	}
	normInfo := ""
	if p.Normalizer != nil {
		normInfo = fmt.Sprintf(" active_features=%d/%d", p.Normalizer.ActiveCount(), p.Dimension)
	}
	fmt.Printf("trained %d episodes on [%s] wins=%d/%d (%.1f%%)%s; checkpoint=%s\n",
		len(metrics), strings.Join(levelNames, ", "), wins, len(metrics),
		100*float64(wins)/float64(len(metrics)), normInfo, filepath.Join(*cf.out, "checkpoint.json"))
}

func evalCommand(args []string) {
	cfgPath, appCfg, err := loadCommandConfig(args)
	if err != nil {
		fatal(err)
	}
	fs := flag.NewFlagSet("eval", flag.ExitOnError)
	cf := common(fs, cfgPath, appCfg)
	randomEpisodes := fs.Int("random-episodes", 0, "number of random-policy episodes per level for baseline comparison")
	randomOnly := fs.Bool("random-only", false, "evaluate only the random baseline without loading checkpoint.json")
	trainLevelsFlag := fs.String("train-levels", "", "optional comma-separated training levels for generalization split (defaults to levels found in training.json)")
	metricsPathFlag := fs.String("training-metrics", "", "optional path to training.json (defaults to <output-dir>/training.json)")
	convWindow := fs.Int("convergence-window", 0, "rolling window size for convergence detection (0=auto)")
	convTolerance := fs.Float64("convergence-tolerance", 5.0, "stability tolerance in percentage points for convergence")
	saveReport := fs.Bool("save-report", true, "save full 5-indicator evaluation report to <output-dir>/evaluation.json")
	fs.Parse(args)
	levels, e := loadLevels(*cf.levelsDir, *cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}

	if *randomOnly {
		ep := *randomEpisodes
		if ep <= 0 {
			ep = 20
		}
		type randomEntry struct {
			Level          string            `json:"level"`
			RandomBaseline eval.RandomResult `json:"random_baseline"`
		}
		out := make([]randomEntry, 0, len(levels))
		for i, lvl := range levels {
			rb, err := eval.RunRandom(lvl.Board, *cf.maxSteps, *cf.seed+int64(i), ep)
			if err != nil {
				fatal(err)
			}
			out = append(out, randomEntry{Level: lvl.Name, RandomBaseline: rb})
		}
		if len(out) == 1 {
			v, _ := json.MarshalIndent(out[0], "", "  ")
			fmt.Println(string(v))
			return
		}
		v, _ := json.MarshalIndent(out, "", "  ")
		fmt.Println(string(v))
		return
	}

	f, e := extractor(cf)
	if e != nil {
		fatal(e)
	}
	ckptPath := filepath.Join(*cf.out, "checkpoint.json")
	p, e := readout.Load(ckptPath)
	if e != nil {
		fatal(e)
	}

	metricsPath := strings.TrimSpace(*metricsPathFlag)
	if metricsPath == "" {
		metricsPath = filepath.Join(*cf.out, "training.json")
	}
	trainingMetrics, _ := eval.LoadTrainingMetrics(metricsPath)

	var trainedLevels []string
	if strings.TrimSpace(*trainLevelsFlag) != "" {
		tl, err := loadLevels(*cf.levelsDir, *trainLevelsFlag, "")
		if err != nil {
			fatal(err)
		}
		for _, l := range tl {
			trainedLevels = append(trainedLevels, l.Name)
		}
	}

	report, e := eval.RunSuite(levels, p, f, eval.SuiteOptions{
		Mode:                 *cf.mode,
		Checkpoint:           ckptPath,
		MaxSteps:             *cf.maxSteps,
		TrainingMetrics:      trainingMetrics,
		TrainedLevels:        trainedLevels,
		ConvergenceWindow:    *convWindow,
		ConvergenceTolerance: *convTolerance,
		RandomEpisodes:       *randomEpisodes,
		Seed:                 *cf.seed,
	})
	if e != nil {
		fatal(e)
	}
	if *saveReport {
		if err := eval.SaveReport(filepath.Join(*cf.out, "evaluation.json"), report); err != nil {
			fatal(err)
		}
	}
	v, _ := json.MarshalIndent(report, "", "  ")
	fmt.Println(string(v))
}

func featuresCommand(args []string) {
	cfgPath, appCfg, err := loadCommandConfig(args)
	if err != nil {
		fatal(err)
	}
	fs := flag.NewFlagSet("features", flag.ExitOnError)
	cf := common(fs, cfgPath, appCfg)
	stats := fs.Bool("stats", false, "compute pairwise cosine similarity (raw vs normalized) across sampled reachable states")
	sampleStates := fs.Int("sample-states", 32, "maximum reachable states sampled per level for -stats")
	topK := fs.Int("top-k-features", appCfg.TopKFeatures, "top-K highest-variance neurons for normalized similarity stats (0 = all varying)")
	fs.Parse(args)
	levels, e := loadLevels(*cf.levelsDir, *cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(cf)
	if e != nil {
		fatal(e)
	}
	if !*stats {
		for _, lvl := range levels {
			x, e := f.Extract(lvl.Board, lvl.Board.Start())
			if e != nil {
				fatal(e)
			}
			fmt.Printf("level=%s size=%dx%d feature-dimension=%d activity=%v\n", lvl.Name, lvl.Board.Width, lvl.Board.Height, len(x), x)
		}
		return
	}
	for _, lvl := range levels {
		report, err := diagnoseFeatureSimilarity(lvl, f, *sampleStates, *topK)
		if err != nil {
			fatal(err)
		}
		v, _ := json.MarshalIndent(report, "", "  ")
		fmt.Println(string(v))
	}
}

type similaritySummary struct {
	Min  float64 `json:"min"`
	Mean float64 `json:"mean"`
	Max  float64 `json:"max"`
}

type featureDiagnostic struct {
	Level             string            `json:"level"`
	BoardSize         string            `json:"board_size"`
	SampledStates     int               `json:"sampled_states"`
	Dimension         int               `json:"dimension"`
	ActiveDimensions  int               `json:"active_dimensions"`
	DroppedDimensions int               `json:"dropped_dimensions"`
	RawCosine         similaritySummary `json:"raw_cosine_similarity"`
	NormalizedCosine  similaritySummary `json:"normalized_cosine_similarity"`
}

func diagnoseFeatureSimilarity(lvl train.Level, f *features.Extractor, limit, topK int) (featureDiagnostic, error) {
	if limit <= 1 {
		limit = 2
	}
	b := lvl.Board
	s0 := b.Start()
	queue := []sokoban.State{s0}
	seen := map[string]bool{b.Key(s0): true}
	states := make([]sokoban.State, 0, limit)
	for len(queue) > 0 && len(states) < limit {
		cur := queue[0]
		queue = queue[1:]
		states = append(states, cur)
		for _, a := range train.Legal(b, cur) {
			next, moved, err := b.Step(cur, a)
			if err != nil {
				return featureDiagnostic{}, err
			}
			if !moved {
				continue
			}
			k := b.Key(next)
			if !seen[k] {
				seen[k] = true
				queue = append(queue, next)
			}
		}
	}

	rawVecs := make([][]float64, len(states))
	norm := readout.NewNormalizer(f.Dimension(), topK)
	for i, s := range states {
		x, err := f.Extract(b, s)
		if err != nil {
			return featureDiagnostic{}, err
		}
		rawVecs[i] = x
		norm.Observe(x)
	}
	normVecs := make([][]float64, len(states))
	for i, x := range rawVecs {
		normVecs[i] = norm.Normalize(x)
	}

	return featureDiagnostic{
		Level:             lvl.Name,
		BoardSize:         fmt.Sprintf("%dx%d", b.Width, b.Height),
		SampledStates:     len(states),
		Dimension:         f.Dimension(),
		ActiveDimensions:  norm.ActiveCount(),
		DroppedDimensions: f.Dimension() - norm.ActiveCount(),
		RawCosine:         pairwiseCosineSummary(rawVecs),
		NormalizedCosine:  pairwiseCosineSummary(normVecs),
	}, nil
}

func pairwiseCosineSummary(vecs [][]float64) similaritySummary {
	if len(vecs) < 2 {
		return similaritySummary{}
	}
	minV := math.Inf(1)
	maxV := math.Inf(-1)
	sum := 0.0
	pairs := 0
	for i := 0; i < len(vecs); i++ {
		for j := i + 1; j < len(vecs); j++ {
			c := readout.CosineSimilarity(vecs[i], vecs[j])
			if c < minV {
				minV = c
			}
			if c > maxV {
				maxV = c
			}
			sum += c
			pairs++
		}
	}
	if pairs == 0 {
		return similaritySummary{}
	}
	return similaritySummary{
		Min:  minV,
		Mean: sum / float64(pairs),
		Max:  maxV,
	}
}

func playCommand(args []string) {
	cfgPath, appCfg, err := loadCommandConfig(args)
	if err != nil {
		fatal(err)
	}
	fs := flag.NewFlagSet("play", flag.ExitOnError)
	cf := common(fs, cfgPath, appCfg)
	fs.Parse(args)
	levels, e := loadLevels(*cf.levelsDir, *cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(cf)
	if e != nil {
		fatal(e)
	}
	p, e := readout.Load(filepath.Join(*cf.out, "checkpoint.json"))
	if e != nil {
		fatal(e)
	}
	for _, lvl := range levels {
		b := lvl.Board
		if len(levels) > 1 {
			fmt.Printf("=== %s (%dx%d) ===\n", lvl.Name, b.Width, b.Height)
		}
		s := b.Start()
		visited := map[string]bool{b.Key(s): true}
		for i := 0; i < *cf.maxSteps && !b.Won(s); i++ {
			fmt.Printf("\n%s\n", b.Render(s))
			x, e := f.Extract(b, s)
			if e != nil {
				fatal(e)
			}
			legal := train.Legal(b, s)
			if len(legal) == 0 {
				break
			}
			probs, e := p.Probs(x, legal)
			if e != nil {
				fatal(e)
			}
			a := legal[0]
			for _, candidate := range legal {
				if probs[candidate] > probs[a] {
					a = candidate
				}
			}
			next, moved, e := b.Step(s, a)
			if e != nil {
				fatal(e)
			}
			s = next
			if !moved || visited[b.Key(s)] {
				break
			}
			visited[b.Key(s)] = true
			time.Sleep(50 * time.Millisecond)
		}
		fmt.Printf("\n%s\nlevel=%s won=%v\n", b.Render(s), lvl.Name, b.Won(s))
	}
}

func webCommand(args []string) {
	cfgPath, appCfg, err := loadCommandConfig(args)
	if err != nil {
		fatal(err)
	}
	fs := flag.NewFlagSet("web", flag.ExitOnError)
	_ = fs.String("config", cfgPath, "path to JSON configuration file")
	addr := fs.String("addr", ":8080", "HTTP listen address")
	graphDir := fs.String("graph-dir", appCfg.GraphDir, "directory containing graph.bin and meta.json")
	out := fs.String("output-dir", appCfg.OutputDir, "output directory for checkpoints and training logs")
	neurons := fs.Int("neurons", appCfg.Neurons, "default number of simulated neurons (lightweight mode)")
	seed := fs.Int64("seed", appCfg.Seed, "random seed")
	ticks := fs.Int("connectome-ticks", appCfg.ConnectomeTicks, "simulation ticks for connectome mode")
	fs.Parse(args)

	srv := web.NewServer(web.Config{
		Addr:            *addr,
		GraphDir:        *graphDir,
		OutputDir:       *out,
		Neurons:         *neurons,
		Seed:            *seed,
		ConnectomeTicks: *ticks,
	})
	url := *addr
	if strings.HasPrefix(url, ":") {
		url = "http://localhost" + url
	} else if !strings.HasPrefix(url, "http://") && !strings.HasPrefix(url, "https://") {
		url = "http://" + url
	}
	fmt.Printf("Sokoban Fruit Fly Web UI berjalan di %s\n", url)
	fmt.Println("Tekan Ctrl+C untuk berhenti.")
	if err := http.ListenAndServe(*addr, srv.Handler()); err != nil {
		fatal(err)
	}
}

func fatal(e error) { fmt.Fprintln(os.Stderr, e); os.Exit(1) }
