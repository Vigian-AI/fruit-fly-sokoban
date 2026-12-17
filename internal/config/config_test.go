package config_test

import (
	"os"
	"path/filepath"
	"testing"

	"sokoban-fruit-fly/internal/config"
)

func TestLoadDefaultConfig(t *testing.T) {
	path := filepath.Join("..", "..", config.DefaultPath)
	cfg, err := config.Load(path)
	if err != nil {
		t.Fatalf("Load(%s) failed: %v", path, err)
	}
	if cfg.Level == "" || cfg.LevelsDir == "" || cfg.NetworkMode == "" || cfg.RawDir == "" || cfg.GraphDir == "" || cfg.OutputDir == "" {
		t.Fatalf("expected non-empty string defaults, got %+v", cfg)
	}
	if cfg.Episodes <= 0 || cfg.MaxSteps <= 0 || cfg.LearningRate <= 0 || cfg.Gamma <= 0 || cfg.Neurons <= 0 || cfg.ConnectomeTicks <= 0 || cfg.MinSynapses <= 0 || cfg.SynapticGain <= 0 {
		t.Fatalf("expected positive numeric defaults, got %+v", cfg)
	}
	if cfg.MaxSteps > 1000 {
		t.Fatalf("expected reasonable default max_steps (<=1000), got %d", cfg.MaxSteps)
	}
}

func TestLoadRejectsUnknownField(t *testing.T) {
	p := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(p, []byte(`{"unknown_key": 123}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := config.Load(p); err == nil {
		t.Fatal("expected error for unknown config field")
	}
}

func TestLoadMissingFile(t *testing.T) {
	if _, err := config.Load(filepath.Join(t.TempDir(), "missing.json")); err == nil {
		t.Fatal("expected error for missing config file")
	}
}
