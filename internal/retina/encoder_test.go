package retina

import (
	"math"
	"sokoban-fruit-fly/internal/connectome"
	"sokoban-fruit-fly/internal/game"
	"sokoban-fruit-fly/internal/games/sokoban"
	"testing"
)

func TestEncoderReadsBoardSizePerLevel(t *testing.T) {
	enc := New(1, 48)
	levelNames := []string{"level01", "level02", "level09"}
	for _, name := range levelNames {
		b, err := sokoban.Load(name)
		if err != nil {
			t.Fatalf("load %s: %v", name, err)
		}
		x, err := enc.Encode(b, b.Start())
		if err != nil {
			t.Fatalf("encode %s (%dx%d): %v", name, b.Width, b.Height, err)
		}
		if len(x) != 48 {
			t.Fatalf("%s: got %d features, want 48", name, len(x))
		}
	}
}

// buildChannelSeparatingGraph creates a minimal synthetic connectome with two
// photoreceptor pools (R1-R6 and R8) where each sensor neuron drives its own
// dedicated readout neuron, allowing direct verification of channel separation.
func buildChannelSeparatingGraph(cells int) *connectome.Graph {
	sensorsPerPool := cells * 2 // 2 interleaved channels per pool
	totalSensors := sensorsPerPool * 2
	n := totalSensors * 2 // first half sensors, second half 1-to-1 readout neurons
	start := make([]int64, n+1)
	target := make([]int32, totalSensors)
	weight := make([]float32, totalSensors)
	inDeg := make([]float32, n)
	region := make([]uint8, n)
	r16 := make([]int32, sensorsPerPool)
	r8 := make([]int32, sensorsPerPool)
	readout := make([]int32, totalSensors)

	for i := 0; i < totalSensors; i++ {
		start[i] = int64(i)
		target[i] = int32(totalSensors + i)
		weight[i] = 1.0
		inDeg[totalSensors+i] = 1
		region[i] = 1
		region[totalSensors+i] = 3
		readout[i] = int32(totalSensors + i)
		if i < sensorsPerPool {
			r16[i] = int32(i)
		} else {
			r8[i-sensorsPerPool] = int32(i)
		}
	}
	for i := totalSensors; i <= n; i++ {
		start[i] = int64(totalSensors)
	}
	return &connectome.Graph{
		N:           n,
		Start:       start,
		Target:      target,
		Weight:      weight,
		InDegree:    inDeg,
		Region:      region,
		SensorPools: [][]int32{r16, r8},
		Readout:     readout,
	}
}

func l1Diff(a, b []float64) float64 {
	d := 0.0
	for i := range a {
		d += math.Abs(a[i] - b[i])
	}
	return d
}

func TestConnectomeSeparatesWallTargetAndBoxPlayer(t *testing.T) {
	// 2x2 board -> 4 cells
	g := buildChannelSeparatingGraph(4)
	enc, err := NewConnectome(g, 8)
	if err != nil {
		t.Fatalf("NewConnectome: %v", err)
	}

	// Board A: wall at (0,0), target at (0,1); box at (1,0), player at (1,1)
	bWallTarget := sokoban.Board{
		Width:  2,
		Height: 2,
		Walls:  map[game.Position]bool{{Row: 0, Col: 0}: true},
		Targets: map[game.Position]bool{
			{Row: 0, Col: 1}: true,
		},
	}
	sBoxPlayer := sokoban.State{
		Boxes:  []game.Position{{Row: 1, Col: 0}},
		Player: game.Position{Row: 1, Col: 1},
	}

	// Board B: swap wall and target positions while keeping box and player identical
	bSwappedWT := sokoban.Board{
		Width:  2,
		Height: 2,
		Walls:  map[game.Position]bool{{Row: 0, Col: 1}: true},
		Targets: map[game.Position]bool{
			{Row: 0, Col: 0}: true,
		},
	}

	// State C: swap box and player positions while keeping wall and target identical
	sSwappedBP := sokoban.State{
		Boxes:  []game.Position{{Row: 1, Col: 1}},
		Player: game.Position{Row: 1, Col: 0},
	}

	fBase, err := enc.Encode(bWallTarget, sBoxPlayer)
	if err != nil {
		t.Fatal(err)
	}
	fSwappedWT, err := enc.Encode(bSwappedWT, sBoxPlayer)
	if err != nil {
		t.Fatal(err)
	}
	fSwappedBP, err := enc.Encode(bWallTarget, sSwappedBP)
	if err != nil {
		t.Fatal(err)
	}

	if l1Diff(fBase, fSwappedWT) == 0 {
		t.Fatal("connectome encoder failed to distinguish walls from targets")
	}
	if l1Diff(fBase, fSwappedBP) == 0 {
		t.Fatal("connectome encoder failed to distinguish boxes from player")
	}
}

func TestConnectomeMultiWindowFeatures(t *testing.T) {
	g := buildChannelSeparatingGraph(4)
	enc, err := NewConnectomeWithOptions(g, ConnectomeOptions{
		Ticks:           16,
		Windows:         4,
		StimulusCurrent: 0.6,
		Threshold:       0.15,
	})
	if err != nil {
		t.Fatalf("NewConnectomeWithOptions: %v", err)
	}
	wantDim := len(g.Readout) * 4
	if enc.Neurons() != wantDim {
		t.Fatalf("Neurons() = %d, want %d", enc.Neurons(), wantDim)
	}
	b := sokoban.Board{
		Width:   2,
		Height:  2,
		Walls:   map[game.Position]bool{{Row: 0, Col: 0}: true},
		Targets: map[game.Position]bool{{Row: 0, Col: 1}: true},
	}
	s := sokoban.State{
		Boxes:  []game.Position{{Row: 1, Col: 0}},
		Player: game.Position{Row: 1, Col: 1},
	}
	x, err := enc.Encode(b, s)
	if err != nil {
		t.Fatal(err)
	}
	if len(x) != wantDim {
		t.Fatalf("feature length = %d, want %d", len(x), wantDim)
	}
}
