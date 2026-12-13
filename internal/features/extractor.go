package features

import (
	"fmt"
	"sokoban-fruit-fly/internal/connectome"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/retina"
)

type Extractor struct {
	encoder   *retina.Encoder
	dimension int
}

func NewConnectome(g *connectome.Graph, ticks int) (*Extractor, error) {
	e, err := retina.NewConnectome(g, ticks)
	if err != nil {
		return nil, err
	}
	return &Extractor{encoder: e, dimension: e.Neurons()}, nil
}

func New(seed int64, neurons int) *Extractor {
	e := retina.New(seed, neurons)
	return &Extractor{encoder: e, dimension: e.Neurons()}
}

func (e *Extractor) Extract(board sokoban.Board, s sokoban.State) ([]float64, error) {
	x, err := e.encoder.Encode(board, s)
	if err != nil {
		return nil, err
	}
	if len(x) != e.dimension {
		return nil, fmt.Errorf("feature dimension %d, want %d", len(x), e.dimension)
	}
	return x, nil
}

func (e *Extractor) Dimension() int { return e.dimension }
