package sim

import "sokoban-fruit-fly/internal/connectome"

type Connectome struct {
	graph            *connectome.Graph
	decay, threshold float32
	ticks            int
	windows          int
	v                []float32
	current          []float32
	fired            []bool
	firedIdx         []int32
}

type ConnectomeOptions struct {
	Ticks     int
	Windows   int
	Decay     float32
	Threshold float32
}

type Input struct {
	Neurons []int32
	Current float32
}

func NewConnectome(g *connectome.Graph, ticks int) *Connectome {
	return NewConnectomeWithOptions(g, ConnectomeOptions{Ticks: ticks})
}

func NewConnectomeWithOptions(g *connectome.Graph, opts ConnectomeOptions) *Connectome {
	ticks := opts.Ticks
	if ticks <= 0 {
		ticks = 48
	}
	windows := opts.Windows
	if windows <= 0 {
		windows = 1
	}
	if windows > ticks {
		windows = ticks
	}
	decay := opts.Decay
	if decay <= 0 {
		decay = .85
	}
	threshold := opts.Threshold
	if threshold <= 0 {
		threshold = .15
	}
	return &Connectome{
		graph:     g,
		decay:     decay,
		threshold: threshold,
		ticks:     ticks,
		windows:   windows,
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
	readoutLen := len(c.graph.Readout)
	counts := make([]float64, readoutLen*c.windows)
	windowTicks := make([]int, c.windows)
	start := c.graph.Start
	target := c.graph.Target
	weight := c.graph.Weight
	decay := c.decay
	threshold := c.threshold
	for t := 0; t < c.ticks; t++ {
		w := (t * c.windows) / c.ticks
		windowTicks[w]++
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
		base := w * readoutLen
		for k, i := range c.graph.Readout {
			if fired[i] {
				counts[base+k]++
			}
		}
		c.firedIdx = firedIdx
	}
	for w := 0; w < c.windows; w++ {
		if windowTicks[w] == 0 {
			continue
		}
		inv := 1.0 / float64(windowTicks[w])
		base := w * readoutLen
		for k := 0; k < readoutLen; k++ {
			counts[base+k] *= inv
		}
	}
	return counts
}

func (c *Connectome) Neurons() int           { return len(c.graph.Readout) * c.windows }
func (c *Connectome) SensorPools() [][]int32 { return c.graph.SensorPools }
