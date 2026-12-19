package main

import (
	"encoding/json"
	"flag"
	"fmt"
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
		fmt.Printf("sokoban: %s\n", strings.Join(sokoban.LevelNames(), ", "))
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
	level    *string
	levels   *string
	neurons  *int
	seed     *int64
	maxSteps *int
	out      *string
	config   *string
	mode     *string
	graphDir *string
	ticks    *int
}

func common(fs *flag.FlagSet, cfgPath string, cfg config.Config) commonFlags {
	return commonFlags{
		level:    fs.String("level", cfg.Level, "level name, comma-separated level names, or all"),
		levels:   fs.String("levels", "", "optional alias for -level (comma-separated level names or all)"),
		neurons:  fs.Int("neurons", cfg.Neurons, "number of simulated neurons"),
		seed:     fs.Int64("seed", cfg.Seed, "random seed"),
		maxSteps: fs.Int("max-steps", cfg.MaxSteps, "episode step limit"),
		out:      fs.String("output-dir", cfg.OutputDir, "output directory"),
		config:   fs.String("config", cfgPath, "path to JSON configuration file"),
		mode:     fs.String("network-mode", cfg.NetworkMode, "network mode: connectome or lightweight"),
		graphDir: fs.String("graph-dir", cfg.GraphDir, "directory containing graph.bin and meta.json"),
		ticks:    fs.Int("connectome-ticks", cfg.ConnectomeTicks, "simulation ticks for connectome mode"),
	}
}

func loadLevels(levelSpec, levelsSpec string) ([]train.Level, error) {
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

func extractor(seed int64, neurons int, mode, graphDir string, ticks int) (*features.Extractor, error) {
	if mode == "lightweight" {
		return features.New(seed, neurons), nil
	}
	if mode != "connectome" {
		return nil, fmt.Errorf("unknown network mode %q", mode)
	}
	g, _, err := connectome.Load(graphDir)
	if err != nil {
		return nil, err
	}
	return features.NewConnectome(g, ticks)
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
	fs.Parse(args)
	levels, e := loadLevels(*cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(*cf.seed, *cf.neurons, *cf.mode, *cf.graphDir, *cf.ticks)
	if e != nil {
		fatal(e)
	}
	p := readout.New(f.Dimension())
	cfg := train.Config{Episodes: *episodes, MaxSteps: *cf.maxSteps, LearningRate: *lr, Gamma: *gamma, Seed: *cf.seed, Neurons: *cf.neurons}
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
	fmt.Printf("trained %d episodes on [%s]; checkpoint=%s\n", len(metrics), strings.Join(levelNames, ", "), filepath.Join(*cf.out, "checkpoint.json"))
}

func evalCommand(args []string) {
	cfgPath, appCfg, err := loadCommandConfig(args)
	if err != nil {
		fatal(err)
	}
	fs := flag.NewFlagSet("eval", flag.ExitOnError)
	cf := common(fs, cfgPath, appCfg)
	trainLevelsFlag := fs.String("train-levels", "", "optional comma-separated training levels for generalization split (defaults to levels found in training.json)")
	metricsPathFlag := fs.String("training-metrics", "", "optional path to training.json (defaults to <output-dir>/training.json)")
	convWindow := fs.Int("convergence-window", 0, "rolling window size for convergence detection (0=auto)")
	convTolerance := fs.Float64("convergence-tolerance", 5.0, "stability tolerance in percentage points for convergence")
	saveReport := fs.Bool("save-report", true, "save full evaluation report to <output-dir>/evaluation.json")
	fs.Parse(args)

	levels, e := loadLevels(*cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(*cf.seed, *cf.neurons, *cf.mode, *cf.graphDir, *cf.ticks)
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
		tl, err := loadLevels(*trainLevelsFlag, "")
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
	fs.Parse(args)
	levels, e := loadLevels(*cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(*cf.seed, *cf.neurons, *cf.mode, *cf.graphDir, *cf.ticks)
	if e != nil {
		fatal(e)
	}
	for _, lvl := range levels {
		x, e := f.Extract(lvl.Board, lvl.Board.Start())
		if e != nil {
			fatal(e)
		}
		fmt.Printf("level=%s size=%dx%d feature-dimension=%d activity=%v\n", lvl.Name, lvl.Board.Width, lvl.Board.Height, len(x), x)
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
	levels, e := loadLevels(*cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(*cf.seed, *cf.neurons, *cf.mode, *cf.graphDir, *cf.ticks)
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
			s, _, e = b.Step(s, a)
			if e != nil {
				fatal(e)
			}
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
	cf := common(fs, cfgPath, appCfg)
	addr := fs.String("addr", ":8080", "HTTP listen address for Web UI")
	fs.Parse(args)

	appCfg.Neurons = *cf.neurons
	appCfg.Seed = *cf.seed
	appCfg.MaxSteps = *cf.maxSteps
	appCfg.GraphDir = *cf.graphDir
	appCfg.ConnectomeTicks = *cf.ticks

	srv := web.NewServer(web.Options{
		Config:    appCfg,
		OutputDir: *cf.out,
		Mode:      *cf.mode,
	})

	url := *addr
	if strings.HasPrefix(url, ":") {
		url = "http://localhost" + url
	} else if !strings.HasPrefix(url, "http://") && !strings.HasPrefix(url, "https://") {
		url = "http://" + url
	}
	fmt.Printf("Sokoban Fruit Fly Web UI listening on %s (mode=%s, output-dir=%s)\n", url, *cf.mode, *cf.out)
	if err := http.ListenAndServe(*addr, srv.Handler()); err != nil {
		fatal(err)
	}
}

func fatal(e error) { fmt.Fprintln(os.Stderr, e); os.Exit(1) }
