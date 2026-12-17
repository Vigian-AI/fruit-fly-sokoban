package main

import (
	"flag"
	"os"
	"path/filepath"
	"sokoban-fruit-fly/internal/features"
	"testing"
)

func TestExtractConfigPath(t *testing.T) {
	cases := []struct {
		args []string
		want string
	}{
		{nil, "configs/default.json"},
		{[]string{"-level", "level02"}, "configs/default.json"},
		{[]string{"-config", "custom.json"}, "custom.json"},
		{[]string{"--config", "a/b.json"}, "a/b.json"},
		{[]string{"-config=eq.json"}, "eq.json"},
		{[]string{"--config=eq2.json"}, "eq2.json"},
		{[]string{"--", "-config", "ignored.json"}, "configs/default.json"},
	}
	for _, tc := range cases {
		if got := extractConfigPath(tc.args); got != tc.want {
			t.Errorf("extractConfigPath(%v) = %q, want %q", tc.args, got, tc.want)
		}
	}
}

func TestConfigDefaultsAndCLIOverride(t *testing.T) {
	customPath := filepath.Join(t.TempDir(), "custom.json")
	raw := `{
  "level": "level03",
  "network_mode": "lightweight",
  "raw_dir": "tmp/raw",
  "graph_dir": "tmp/graph",
  "output_dir": "tmp/out",
  "episodes": 42,
  "max_steps": 77,
  "learning_rate": 0.002,
  "gamma": 0.95,
  "seed": 99,
  "neurons": 32,
  "connectome_ticks": 24,
  "min_synapses": 5,
  "synaptic_gain": 3.0
}`
	if err := os.WriteFile(customPath, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}

	args := []string{"-config", customPath, "-episodes", "200", "-level", "level05"}
	cfgPath, appCfg, err := loadCommandConfig(args)
	if err != nil {
		t.Fatalf("loadCommandConfig failed: %v", err)
	}
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	cf := common(fs, cfgPath, appCfg)
	episodes := fs.Int("episodes", appCfg.Episodes, "")
	lr := fs.Float64("learning-rate", appCfg.LearningRate, "")
	gamma := fs.Float64("gamma", appCfg.Gamma, "")
	if err := fs.Parse(args); err != nil {
		t.Fatalf("Parse failed: %v", err)
	}

	// Overridden by CLI flags
	if *episodes != 200 || *cf.level != "level05" {
		t.Fatalf("expected CLI overrides episodes=200 level=level05, got episodes=%d level=%q", *episodes, *cf.level)
	}
	// Loaded directly from config file
	if *cf.mode != "lightweight" || *cf.graphDir != "tmp/graph" || *cf.out != "tmp/out" ||
		*cf.maxSteps != 77 || *cf.seed != 99 || *cf.neurons != 32 || *cf.ticks != 24 ||
		*lr != 0.002 || *gamma != 0.95 {
		t.Fatalf("config defaults not applied: mode=%q graph=%q out=%q maxSteps=%d seed=%d neurons=%d ticks=%d lr=%v gamma=%v",
			*cf.mode, *cf.graphDir, *cf.out, *cf.maxSteps, *cf.seed, *cf.neurons, *cf.ticks, *lr, *gamma)
	}
}

func TestLoadLevelsFromTxtDirectoryAndPath(t *testing.T) {
	dir := t.TempDir()
	p1 := filepath.Join(dir, "alpha.txt")
	p2 := filepath.Join(dir, "beta.txt")
	if err := os.WriteFile(p1, []byte("#####\n#@$.#\n#####\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p2, []byte("######\n#@ $ .#\n######\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	all, err := loadLevels(dir, "all", "")
	if err != nil {
		t.Fatalf("loadLevels(all): %v", err)
	}
	if len(all) != 2 || all[0].Name != "alpha" || all[1].Name != "beta" {
		t.Fatalf("unexpected levels from dir: %+v", all)
	}

	direct, err := loadLevels("", p1, "")
	if err != nil {
		t.Fatalf("loadLevels(direct path): %v", err)
	}
	if len(direct) != 1 || direct[0].Name != "alpha" {
		t.Fatalf("unexpected direct path level: %+v", direct)
	}
}

func TestDiagnoseFeatureSimilarity(t *testing.T) {
	lvls, err := loadLevels("", "level06", "")
	if err != nil {
		t.Fatal(err)
	}
	ext := features.New(1, 32)
	diag, err := diagnoseFeatureSimilarity(lvls[0], ext, 10, 0)
	if err != nil {
		t.Fatalf("diagnoseFeatureSimilarity: %v", err)
	}
	if diag.SampledStates < 2 || diag.Dimension != 32 {
		t.Fatalf("unexpected diagnostic summary: %+v", diag)
	}
	if diag.ActiveDimensions+diag.DroppedDimensions != diag.Dimension {
		t.Fatalf("active+dropped != dimension: %+v", diag)
	}
}
