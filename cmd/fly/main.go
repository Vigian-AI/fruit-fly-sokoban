package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"sokoban-fruit-fly/internal/connectome"
	"sokoban-fruit-fly/internal/download"
	"sokoban-fruit-fly/internal/eval"
	"sokoban-fruit-fly/internal/features"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/readout"
	"sokoban-fruit-fly/internal/train"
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
	default:
		usage()
	}
}

func usage() { fmt.Println("fly {games|download|build|features|train|eval|play} [options]") }

func downloadCommand(args []string) {
	fs := flag.NewFlagSet("download", flag.ExitOnError)
	dir := fs.String("raw-dir", "data/raw", "directory for the MaleCNS feather tables")
	fs.Parse(args)
	if err := download.All(*dir); err != nil {
		fatal(fmt.Errorf("download connectome dataset: %w", err))
	}
	fmt.Printf("connectome tables are ready in %s\n", *dir)
}

func buildCommand(args []string) {
	fs := flag.NewFlagSet("build", flag.ExitOnError)
	rawDir := fs.String("raw-dir", "data/raw", "directory containing the MaleCNS feather tables")
	graphDir := fs.String("graph-dir", "data/connectome", "output directory for graph.bin and meta.json")
	minSynapses := fs.Int64("min-synapses", 3, "minimum synapse count per directed edge")
	gain := fs.Float64("synaptic-gain", 2.5, "synaptic weight gain scaling")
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
}

func common(fs *flag.FlagSet) commonFlags {
	return commonFlags{
		level:    fs.String("level", "level01", "level name, comma-separated level names, or all"),
		levels:   fs.String("levels", "", "optional alias for -level (comma-separated level names or all)"),
		neurons:  fs.Int("neurons", 64, "number of simulated neurons"),
		seed:     fs.Int64("seed", 1, "random seed"),
		maxSteps: fs.Int("max-steps", 100, "episode step limit"),
		out:      fs.String("output-dir", "results", "output directory"),
		config:   fs.String("config", "configs/default.json", "configuration file (reserved for experiment metadata)"),
		mode:     fs.String("network-mode", "connectome", "network mode: connectome or lightweight"),
		graphDir: fs.String("graph-dir", "data/connectome", "directory containing graph.bin and meta.json"),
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

func extractor(seed int64, neurons int, mode, graphDir string) (*features.Extractor, error) {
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
	return features.NewConnectome(g, 48)
}

func trainCommand(args []string) {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	cf := common(fs)
	episodes := fs.Int("episodes", 100, "training episodes")
	lr := fs.Float64("learning-rate", 0.01, "policy learning rate")
	gamma := fs.Float64("gamma", 0.99, "discount factor")
	fs.Parse(args)
	levels, e := loadLevels(*cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(*cf.seed, *cf.neurons, *cf.mode, *cf.graphDir)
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
	fs := flag.NewFlagSet("eval", flag.ExitOnError)
	cf := common(fs)
	fs.Parse(args)
	levels, e := loadLevels(*cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(*cf.seed, *cf.neurons, *cf.mode, *cf.graphDir)
	if e != nil {
		fatal(e)
	}
	p, e := readout.Load(filepath.Join(*cf.out, "checkpoint.json"))
	if e != nil {
		fatal(e)
	}
	if len(levels) == 1 {
		r, e := eval.Run(levels[0].Board, p, f, *cf.maxSteps)
		if e != nil {
			fatal(e)
		}
		r.Level = levels[0].Name
		v, _ := json.MarshalIndent(r, "", "  ")
		fmt.Println(string(v))
		return
	}
	results := make([]eval.Result, 0, len(levels))
	for _, lvl := range levels {
		r, e := eval.Run(lvl.Board, p, f, *cf.maxSteps)
		if e != nil {
			fatal(e)
		}
		r.Level = lvl.Name
		results = append(results, r)
	}
	v, _ := json.MarshalIndent(results, "", "  ")
	fmt.Println(string(v))
}

func featuresCommand(args []string) {
	fs := flag.NewFlagSet("features", flag.ExitOnError)
	cf := common(fs)
	fs.Parse(args)
	levels, e := loadLevels(*cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(*cf.seed, *cf.neurons, *cf.mode, *cf.graphDir)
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
	fs := flag.NewFlagSet("play", flag.ExitOnError)
	cf := common(fs)
	fs.Parse(args)
	levels, e := loadLevels(*cf.level, *cf.levels)
	if e != nil {
		fatal(e)
	}
	f, e := extractor(*cf.seed, *cf.neurons, *cf.mode, *cf.graphDir)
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

func fatal(e error) { fmt.Fprintln(os.Stderr, e); os.Exit(1) }
