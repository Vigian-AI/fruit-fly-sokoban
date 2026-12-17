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

func TestTrainerAntiLoopStopsOscillation(t *testing.T) {
	// Player is confined to a 2-cell corridor while an undedlocked box and target sit in
	// a separate room, so legal moves oscillate between (1,1) and (1,2) until anti-loop triggers.
	b, err := sokoban.Parse("#########\n#@ #    #\n#### $  #\n#    .  #\n#########")
	if err != nil {
		t.Fatalf("parse corridor: %v", err)
	}

	ext := features.New(1, 16)
	policy := readout.New(ext.Dimension())
	outDir := t.TempDir()

	trainer := &train.Trainer{
		Levels:    []train.Level{{Name: "corridor", Board: b}},
		Extractor: ext.Extract,
		Policy:    policy,
		Config: train.Config{
			Episodes:       3,
			MaxSteps:       100,
			MaxStateVisits: 3,
			LearningRate:   0.01,
			Gamma:          0.99,
			Seed:           1,
			Neurons:        16,
		},
	}

	metrics, err := trainer.Run(outDir)
	if err != nil {
		t.Fatalf("train failed: %v", err)
	}
	for _, m := range metrics {
		if !m.Loop {
			t.Fatalf("episode %d: expected Loop=true, got %+v", m.Episode, m)
		}
		if m.Timeout {
			t.Fatalf("episode %d: expected Timeout=false when stopped by anti-loop, got %+v", m.Episode, m)
		}
		if m.Steps >= 100 {
			t.Fatalf("episode %d: expected early termination before MaxSteps=100, got steps=%d", m.Episode, m.Steps)
		}
	}

	res, err := eval.Run(b, policy, ext, 100)
	if err != nil {
		t.Fatalf("eval failed: %v", err)
	}
	if res.Success || res.Steps >= 100 {
		t.Fatalf("expected eval anti-loop to stop early, got %+v", res)
	}
}

func TestTrainerStabilizedFeaturesShapingBatchAndRandomEval(t *testing.T) {
	b, err := sokoban.Load("level06")
	if err != nil {
		t.Fatal(err)
	}
	ext := features.New(1, 32)
	policy := readout.New(ext.Dimension())
	outDir := t.TempDir()

	trainer := &train.Trainer{
		Levels:    []train.Level{{Name: "level06", Board: b}},
		Extractor: ext.Extract,
		Policy:    policy,
		Config: train.Config{
			Episodes:           12,
			MaxSteps:           40,
			MaxStateVisits:     12,
			LearningRate:       0.01,
			Gamma:              0.99,
			Seed:               1,
			Neurons:            32,
			ShapingScale:       2.0,
			NormalizeFeatures:  true,
			NormalizeAdvantage: true,
			BatchEpisodes:      4,
			EntropyCoef:        0.01,
			TempStart:          2.0,
			TempEnd:            0.5,
		},
	}
	metrics, err := trainer.Run(outDir)
	if err != nil {
		t.Fatalf("stabilized train failed: %v", err)
	}
	if len(metrics) != 12 {
		t.Fatalf("got %d metrics, want 12", len(metrics))
	}
	if policy.Normalizer == nil || policy.Normalizer.Count < 2 {
		t.Fatalf("expected populated normalizer after training, got %+v", policy.Normalizer)
	}
	if policy.Normalizer.ActiveCount() == 0 {
		t.Fatal("expected at least one active feature dimension")
	}

	rb, err := eval.RunRandom(b, 40, 1, 10)
	if err != nil {
		t.Fatalf("RunRandom failed: %v", err)
	}
	if rb.Episodes != 10 || rb.SuccessRate < 0 || rb.SuccessRate > 1 {
		t.Fatalf("unexpected random baseline result: %+v", rb)
	}
}
