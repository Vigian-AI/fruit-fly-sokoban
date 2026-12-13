package sim

import (
	"fmt"
	"math"
	"math/rand"
)

type Config struct {
	InputSize int   `json:"input_size,omitempty"`
	Neurons   int   `json:"neurons"`
	Ticks     int   `json:"ticks"`
	Seed      int64 `json:"seed"`
}

type gridKey struct {
	width  int
	height int
}

type Network struct {
	cfg         Config
	weights     [][]float64
	gridWeights map[gridKey][][]float64
}

func New(c Config) *Network {
	if c.Neurons <= 0 {
		c.Neurons = 64
	}
	if c.Ticks <= 0 {
		c.Ticks = 8
	}
	n := &Network{
		cfg:         c,
		gridWeights: map[gridKey][][]float64{},
	}
	if c.InputSize > 0 {
		r := rand.New(rand.NewSource(c.Seed))
		n.weights = make([][]float64, c.Neurons)
		for i := range n.weights {
			n.weights[i] = make([]float64, c.InputSize)
			for j := range n.weights[i] {
				n.weights[i][j] = r.NormFloat64() / math.Sqrt(float64(c.InputSize))
			}
		}
	}
	return n
}

func (n *Network) Features(input []float64) []float64 {
	if len(n.weights) == 0 || len(input) != n.cfg.InputSize {
		panic("sim: input size mismatch")
	}
	return n.run(n.weights, input)
}

func (n *Network) FeaturesGrid(width, height int, input []float64) ([]float64, error) {
	if width <= 0 || height <= 0 {
		return nil, fmt.Errorf("sim: invalid board dimensions %dx%d", width, height)
	}
	expected := width * height * 4
	if len(input) != expected {
		return nil, fmt.Errorf("sim: input length %d does not match %dx%d board (%d)", len(input), width, height, expected)
	}
	weights := n.weightsForGrid(width, height)
	return n.run(weights, input), nil
}

func (n *Network) run(weights [][]float64, input []float64) []float64 {
	neurons := make([]Neuron, n.cfg.Neurons)
	for i := range neurons {
		neurons[i] = Neuron{Threshold: 0.45, Decay: 0.85}
	}
	out := make([]float64, n.cfg.Neurons)
	for t := 0; t < n.cfg.Ticks; t++ {
		for i, w := range weights {
			current := 0.0
			for j, x := range input {
				current += w[j] * x
			}
			if neurons[i].Step(current) {
				out[i]++
			}
		}
	}
	for i := range out {
		out[i] /= float64(n.cfg.Ticks)
	}
	return out
}

func (n *Network) weightsForGrid(width, height int) [][]float64 {
	key := gridKey{width: width, height: height}
	if w, ok := n.gridWeights[key]; ok {
		return w
	}
	cells := width * height
	inputSize := cells * 4
	scale := 1.0 / math.Sqrt(float64(inputSize))
	weights := make([][]float64, n.cfg.Neurons)
	for i := 0; i < n.cfg.Neurons; i++ {
		rowWeights := make([]float64, inputSize)
		for ch := 0; ch < 4; ch++ {
			base := ch * cells
			for r := 0; r < height; r++ {
				for c := 0; c < width; c++ {
					rowWeights[base+r*width+c] = normalWeight(n.cfg.Seed, i, ch, r, c) * scale
				}
			}
		}
		weights[i] = rowWeights
	}
	n.gridWeights[key] = weights
	return weights
}

func mix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

func normalWeight(seed int64, neuron, channel, row, col int) float64 {
	h := uint64(seed)
	h = mix64(h ^ uint64(neuron))
	h = mix64(h ^ uint64(channel))
	h = mix64(h ^ uint64(row))
	h = mix64(h ^ uint64(col))
	h1 := mix64(h)
	h2 := mix64(h1)
	u1 := (float64(h1>>11) + 0.5) / (1 << 53)
	u2 := (float64(h2>>11) + 0.5) / (1 << 53)
	return math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
}

func (n *Network) Neurons() int { return n.cfg.Neurons }
