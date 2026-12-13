package train_test

import (
	"os"
	"path/filepath"
	"sokoban-fruit-fly/internal/eval"
	"sokoban-fruit-fly/internal/features"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/readout"
	"sokoban-fruit-fly/internal/train"
	"testing"
)

func TestMultiLevelTrainAndEval(t *testing.T) {
	names := []string{"level01", "level02", "level09"}
	levels := make([]train.Level, 0, len(names))
	for _, name := range names {
		b, err := sokoban.Load(name)
		if err != nil {
			t.Fatalf("load %s: %v", name, err)
		}
		levels = append(levels, train.Level{Name: name, Board: b})
	}

	ext := features.New(1, 32)
	policy := readout.New(ext.Dimension())
	outDir := t.TempDir()

	trainer := &train.Trainer{
		Levels:    levels,
		Extractor: ext.Extract,
		Policy:    policy,
		Config: train.Config{
			Episodes:     9,
			MaxSteps:     25,
			LearningRate: 0.01,
			Gamma:        0.99,
			Seed:         1,
			Neurons:      32,
		},
	}

	metrics, err := trainer.Run(outDir)
	if err != nil {
		t.Fatalf("train failed: %v", err)
	}
	if len(metrics) != 9 {
		t.Fatalf("got %d metrics, want 9", len(metrics))
	}
	for i, m := range metrics {
		wantLevel := names[i%len(names)]
		if m.Level != wantLevel {
			t.Fatalf("episode %d: got level %q, want %q", m.Episode, m.Level, wantLevel)
		}
	}

	for _, file := range []string{"training.csv", "training.json"} {
		if _, err := os.Stat(filepath.Join(outDir, file)); err != nil {
			t.Fatalf("expected %s: %v", file, err)
		}
	}

	ckpt := filepath.Join(outDir, "checkpoint.json")
	if err := policy.Save(ckpt); err != nil {
		t.Fatalf("save checkpoint: %v", err)
	}
	loaded, err := readout.Load(ckpt)
	if err != nil {
		t.Fatalf("load checkpoint: %v", err)
	}

	evalExt := features.New(1, 32)
	for _, lvl := range levels {
		if _, err := eval.Run(lvl.Board, loaded, evalExt, 25); err != nil {
			t.Fatalf("eval %s: %v", lvl.Name, err)
		}
	}
}
