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
	network     featureNetwork
	connectome  *sim.Connectome
	sensorPools [][]int32
}

func New(seed int64, neurons int) *Encoder {
	return &Encoder{network: sim.New(sim.Config{Neurons: neurons, Ticks: 8, Seed: seed})}
}

func NewConnectome(g *connectome.Graph, ticks int) (*Encoder, error) {
	if len(g.SensorPools) < 2 {
		return nil, fmt.Errorf("connectome has %d sensor pools; need 2 photoreceptor pools", len(g.SensorPools))
	}
	pools := make([][]int32, 2)
	pools[0] = g.SensorPools[0]
	pools[1] = g.SensorPools[1]
	return &Encoder{connectome: sim.NewConnectome(g, ticks), sensorPools: pools}, nil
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
	for ch := range e.sensorPools {
		per := len(e.sensorPools[ch]) / cells
		if per == 0 {
			return nil, fmt.Errorf("sensor pool %d has fewer neurons (%d) than board cells (%d)", ch, len(e.sensorPools[ch]), cells)
		}
		group := e.sensorPools[ch][:per*cells]
		for cell := 0; cell < cells; cell++ {
			lit := input[cell] + input[cells+cell]
			if ch == 1 {
				lit = input[2*cells+cell] + input[3*cells+cell]
			}
			if lit > 0 {
				stimulus = append(stimulus, sim.Input{Neurons: group[cell*per : (cell+1)*per], Current: .5})
			}
		}
	}
	return e.connectome.Features(stimulus), nil
}
