package features

import (
	"fmt"
	"sort"
	"strings"

	"sokoban-fruit-fly/internal/connectome"
	"sokoban-fruit-fly/internal/game"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/retina"
)

const maxFeatureCache = 16384

type Extractor struct {
	encoder   *retina.Encoder
	dimension int
	cache     map[string][]float64
}

func NewConnectome(g *connectome.Graph, ticks int) (*Extractor, error) {
	return NewConnectomeWithOptions(g, retina.ConnectomeOptions{Ticks: ticks})
}

func NewConnectomeWithOptions(g *connectome.Graph, opts retina.ConnectomeOptions) (*Extractor, error) {
	e, err := retina.NewConnectomeWithOptions(g, opts)
	if err != nil {
		return nil, err
	}
	return &Extractor{encoder: e, dimension: e.Neurons(), cache: make(map[string][]float64, 256)}, nil
}

func New(seed int64, neurons int) *Extractor {
	e := retina.New(seed, neurons)
	return &Extractor{encoder: e, dimension: e.Neurons()}
}

func (e *Extractor) Extract(board sokoban.Board, s sokoban.State) ([]float64, error) {
	var key string
	if e.cache != nil {
		key = stateCacheKey(board, s)
		if cached, ok := e.cache[key]; ok {
			out := make([]float64, len(cached))
			copy(out, cached)
			return out, nil
		}
	}
	x, err := e.encoder.Encode(board, s)
	if err != nil {
		return nil, err
	}
	if len(x) != e.dimension {
		return nil, fmt.Errorf("feature dimension %d, want %d", len(x), e.dimension)
	}
	if e.cache != nil && len(e.cache) < maxFeatureCache {
		cp := make([]float64, len(x))
		copy(cp, x)
		e.cache[key] = cp
	}
	return x, nil
}

func stateCacheKey(board sokoban.Board, s sokoban.State) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%dx%d|W:", board.Width, board.Height)
	writePosSet(&b, board.Walls)
	b.WriteString("|T:")
	writePosSet(&b, board.Targets)
	b.WriteString("|S:")
	b.WriteString(board.Key(s))
	return b.String()
}

func writePosSet(b *strings.Builder, m map[game.Position]bool) {
	pts := make([]game.Position, 0, len(m))
	for p := range m {
		pts = append(pts, p)
	}
	sort.Slice(pts, func(i, j int) bool {
		if pts[i].Row == pts[j].Row {
			return pts[i].Col < pts[j].Col
		}
		return pts[i].Row < pts[j].Row
	})
	for _, p := range pts {
		fmt.Fprintf(b, "%d,%d;", p.Row, p.Col)
	}
}

func (e *Extractor) Dimension() int { return e.dimension }
