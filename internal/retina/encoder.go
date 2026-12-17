package retina

import (
	"fmt"
	"sokoban-fruit-fly/internal/connectome"
	"sokoban-fruit-fly/internal/game"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/sim"
)

type featureNetwork interface {
	FeaturesGrid(width, height int, input []float64) ([]float64, error)
	Neurons() int
}

type Encoder struct {
	network         featureNetwork
	connectome      *sim.Connectome
	sensorPools     [][]int32
	stimulusCurrent float32
}

type ConnectomeOptions struct {
	Ticks           int
	Windows         int
	StimulusCurrent float32
	Threshold       float32
	Decay           float32
}

func New(seed int64, neurons int) *Encoder {
	return &Encoder{network: sim.New(sim.Config{Neurons: neurons, Ticks: 8, Seed: seed})}
}

func NewConnectome(g *connectome.Graph, ticks int) (*Encoder, error) {
	return NewConnectomeWithOptions(g, ConnectomeOptions{Ticks: ticks})
}

func NewConnectomeWithOptions(g *connectome.Graph, opts ConnectomeOptions) (*Encoder, error) {
	if len(g.SensorPools) < 2 {
		return nil, fmt.Errorf("connectome has %d sensor pools; need at least 2 photoreceptor pools", len(g.SensorPools))
	}
	pools := make([][]int32, 4)
	if len(g.SensorPools) >= 4 {
		for ch := 0; ch < 4; ch++ {
			pools[ch] = g.SensorPools[ch]
		}
	} else {
		// Split R1-R6 and R8 into 4 disjoint interleaved sub-pools so walls,
		// targets, boxes, and player never share photoreceptor neurons while
		// preserving optic-lobe spatial ordering across every channel.
		pools[0], pools[1] = splitPoolInterleaved(g.SensorPools[0])
		pools[2], pools[3] = splitPoolInterleaved(g.SensorPools[1])
	}
	for ch, pool := range pools {
		if len(pool) == 0 {
			return nil, fmt.Errorf("connectome sensor channel %d is empty", ch)
		}
	}
	stim := opts.StimulusCurrent
	if stim <= 0 {
		stim = .5
	}
	simOpts := sim.ConnectomeOptions{
		Ticks:     opts.Ticks,
		Windows:   opts.Windows,
		Decay:     opts.Decay,
		Threshold: opts.Threshold,
	}
	return &Encoder{
		connectome:      sim.NewConnectomeWithOptions(g, simOpts),
		sensorPools:     pools,
		stimulusCurrent: stim,
	}, nil
}

func splitPoolInterleaved(pool []int32) ([]int32, []int32) {
	even := make([]int32, 0, (len(pool)+1)/2)
	odd := make([]int32, 0, len(pool)/2)
	for i, id := range pool {
		if i%2 == 0 {
			even = append(even, id)
		} else {
			odd = append(odd, id)
		}
	}
	return even, odd
}

func (e *Encoder) Neurons() int {
	if e.connectome != nil {
		return e.connectome.Neurons()
	}
	return e.network.Neurons()
}

func (e *Encoder) Encode(board sokoban.Board, s sokoban.State) ([]float64, error) {
	if board.Width <= 0 || board.Height <= 0 {
		return nil, fmt.Errorf("invalid board dimensions %dx%d", board.Width, board.Height)
	}
	cells := board.Width * board.Height
	input := make([]float64, cells*4)
	set := func(channel int, p game.Position) {
		if p.Row >= 0 && p.Row < board.Height && p.Col >= 0 && p.Col < board.Width {
			input[channel*cells+p.Row*board.Width+p.Col] = 1
		}
	}
	for p := range board.Walls {
		set(0, p)
	}
	for p := range board.Targets {
		set(1, p)
	}
	for _, p := range s.Boxes {
		set(2, p)
	}
	set(3, s.Player)
	if e.connectome == nil {
		return e.network.FeaturesGrid(board.Width, board.Height, input)
	}
	stimulus := make([]sim.Input, 0)
	for ch := 0; ch < 4; ch++ {
		pool := e.sensorPools[ch]
		per := len(pool) / cells
		if per == 0 {
			return nil, fmt.Errorf("sensor channel %d has fewer neurons (%d) than board cells (%d)", ch, len(pool), cells)
		}
		group := pool[:per*cells]
		base := ch * cells
		for cell := 0; cell < cells; cell++ {
			if input[base+cell] > 0 {
				stimulus = append(stimulus, sim.Input{Neurons: group[cell*per : (cell+1)*per], Current: e.stimulusCurrent})
			}
		}
	}
	return e.connectome.Features(stimulus), nil
}
