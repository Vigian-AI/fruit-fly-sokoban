package connectome_test

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"sokoban-fruit-fly/internal/connectome"
	"sokoban-fruit-fly/internal/features"
	"sokoban-fruit-fly/internal/game"
	"sokoban-fruit-fly/internal/games/sokoban"
)

func TestSaveLoadRoundTrip(t *testing.T) {
	dir := t.TempDir()
	g := &connectome.Graph{
		N:           4,
		Start:       []int64{0, 1, 2, 3, 3},
		Target:      []int32{1, 2, 3},
		Weight:      []float32{0.5, 0.5, 0.5},
		InDegree:    []float32{0, 1, 1, 1},
		Region:      []uint8{1, 1, 3, 4},
		SensorPools: [][]int32{{0}, {1}},
		Readout:     []int32{2, 3},
	}
	meta := &connectome.Meta{
		Neurons:        4,
		Connections:    3,
		ReadoutClasses: []string{"descending_neuron", "vnc_motor"},
		ReadoutTypes:   []string{"DNp01", "MN01"},
		ReadoutBodyIDs: []int64{10001, 10002},
	}
	if err := connectome.Save(dir, g, meta); err != nil {
		t.Fatalf("Save failed: %v", err)
	}
	loaded, loadedMeta, err := connectome.Load(dir)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if loaded.N != g.N || len(loaded.Target) != len(g.Target) || len(loaded.Readout) != len(g.Readout) {
		t.Fatalf("roundtrip mismatch: got N=%d E=%d R=%d", loaded.N, len(loaded.Target), len(loaded.Readout))
	}
	if loadedMeta.Neurons != meta.Neurons || loadedMeta.Connections != meta.Connections {
		t.Fatalf("meta mismatch: %+v", loadedMeta)
	}
}

func TestBuiltConnectomePropagation(t *testing.T) {
	graphDir := filepath.Join("..", "..", "data", "connectome")
	if _, err := os.Stat(filepath.Join(graphDir, "graph.bin")); os.IsNotExist(err) {
		t.Skip("data/connectome/graph.bin not present")
	}

	t0 := time.Now()
	g, meta, err := connectome.Load(graphDir)
	if err != nil {
		t.Fatalf("load connectome: %v", err)
	}
	t.Logf("Loaded MaleCNS graph in %s: N=%d E=%d pools=[%d,%d] readout=%d sample_types=%v",
		time.Since(t0).Round(time.Millisecond), g.N, len(g.Target), len(g.SensorPools[0]), len(g.SensorPools[1]), len(g.Readout), meta.ReadoutTypes[:8])

	ext, err := features.NewConnectome(g, 48)
	if err != nil {
		t.Fatalf("NewConnectome: %v", err)
	}

	for _, name := range []string{"level01", "level02", "level09"} {
		b, err := sokoban.Load(name)
		if err != nil {
			t.Fatalf("load %s: %v", name, err)
		}
		s0 := b.Start()
		ts := time.Now()
		f0, err := ext.Extract(b, s0)
		if err != nil {
			t.Fatalf("extract %s: %v", name, err)
		}
		dt := time.Since(ts)
		nonzero, saturated, descNZ, motorNZ := 0, 0, 0, 0
		sum, maxV := 0.0, 0.0
		for i, v := range f0 {
			sum += v
			if v > maxV {
				maxV = v
			}
			if v > 0 {
				nonzero++
				if i < 512 {
					descNZ++
				} else {
					motorNZ++
				}
			}
			if v >= 0.99 {
				saturated++
			}
		}

		var diffL1 float64
		var diffCount int
		for _, a := range game.Actions() {
			if b.Legal(s0, a) {
				s1, _, _ := b.Step(s0, a)
				f1, err := ext.Extract(b, s1)
				if err != nil {
					t.Fatalf("extract step %s: %v", name, err)
				}
				for i := range f0 {
					d := math.Abs(f0[i] - f1[i])
					diffL1 += d
					if d > 1e-9 {
						diffCount++
					}
				}
				break
			}
		}
		t.Logf("%s (%dx%d): time=%s nonzero=%d/1024 (desc=%d/512 motor=%d/512) saturated=%d mean=%.4f max=%.4f | stepDiffL1=%.4f diffNeurons=%d",
			name, b.Width, b.Height, dt.Round(time.Millisecond), nonzero, descNZ, motorNZ, saturated, sum/float64(len(f0)), maxV, diffL1, diffCount)

		if nonzero == 0 {
			t.Errorf("%s: all readout neurons silent (nonzero=0)", name)
		}
		if diffCount == 0 {
			t.Errorf("%s: readout features identical across different game states", name)
		}
	}
}
