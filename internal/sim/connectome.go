package sim

import "sokoban-fruit-fly/internal/connectome"

type Connectome struct {
	graph            *connectome.Graph
	decay, threshold float32
	ticks            int
	v                []float32
	current          []float32
	fired            []bool
	firedIdx         []int32
}

type Input struct {
	Neurons []int32
	Current float32
}

func NewConnectome(g *connectome.Graph, ticks int) *Connectome {
	if ticks <= 0 {
		ticks = 48
	}
	return &Connectome{
		graph:     g,
		decay:     .85,
		threshold: .15,
		ticks:     ticks,
		v:         make([]float32, g.N),
		current:   make([]float32, g.N),
		fired:     make([]bool, g.N),
		firedIdx:  make([]int32, 0, g.N/16+1),
	}
}

func (c *Connectome) Features(input []Input) []float64 {
	n := c.graph.N
	v := c.v
	current := c.current
	fired := c.fired
	clear(v)
	clear(current)
	for _, in := range input {
		for _, i := range in.Neurons {
			if i >= 0 && int(i) < n {
				current[i] += in.Current
			}
		}
	}
	counts := make([]float64, len(c.graph.Readout))
	start := c.graph.Start
	target := c.graph.Target
	weight := c.graph.Weight
	decay := c.decay
	threshold := c.threshold
	for t := 0; t < c.ticks; t++ {
		firedIdx := c.firedIdx[:0]
		for i := 0; i < n; i++ {
			vi := decay*v[i] + current[i]
			current[i] = 0
			if vi >= threshold {
				v[i] = 0
				fired[i] = true
				firedIdx = append(firedIdx, int32(i))
			} else {
				v[i] = vi
				fired[i] = false
			}
		}
		for _, i := range firedIdx {
			for k := start[i]; k < start[i+1]; k++ {
				current[target[k]] += weight[k]
			}
		}
		for k, i := range c.graph.Readout {
			if fired[i] {
				counts[k]++
			}
		}
		c.firedIdx = firedIdx
	}
	invTicks := 1.0 / float64(c.ticks)
	for i := range counts {
		counts[i] *= invTicks
	}
	return counts
}

func (c *Connectome) Neurons() int           { return len(c.graph.Readout) }
func (c *Connectome) SensorPools() [][]int32 { return c.graph.SensorPools }
