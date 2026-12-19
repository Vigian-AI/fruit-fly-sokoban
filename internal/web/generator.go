package web

import (
	"fmt"
	"math/rand"
	"strings"

	"sokoban-fruit-fly/internal/game"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/train"
)

type GenerateLevelRequest struct {
	Width     int   `json:"width"`
	Height    int   `json:"height"`
	Boxes     int   `json:"boxes"`
	WallCount int   `json:"walls"`
	Seed      int64 `json:"seed"`
}

func generateSolvableLevel(req GenerateLevelRequest) (sokoban.Board, string, int, error) {
	if req.Width < 5 {
		req.Width = 7
	}
	if req.Width > 12 {
		req.Width = 12
	}
	if req.Height < 5 {
		req.Height = 6
	}
	if req.Height > 10 {
		req.Height = 10
	}
	if req.Boxes < 1 {
		req.Boxes = 1
	}
	if req.Boxes > 3 {
		req.Boxes = 3
	}
	if req.WallCount < 0 {
		req.WallCount = 0
	}
	maxWalls := (req.Width - 2) * (req.Height - 2) / 3
	if req.WallCount > maxWalls {
		req.WallCount = maxWalls
	}

	rng := rand.New(rand.NewSource(req.Seed))
	const maxAttempts = 120

	for attempt := 0; attempt < maxAttempts; attempt++ {
		grid := make([][]rune, req.Height)
		for r := 0; r < req.Height; r++ {
			grid[r] = make([]rune, req.Width)
			for c := 0; c < req.Width; c++ {
				if r == 0 || r == req.Height-1 || c == 0 || c == req.Width-1 {
					grid[r][c] = '#'
				} else {
					grid[r][c] = ' '
				}
			}
		}

		interior := make([]game.Position, 0, (req.Width-2)*(req.Height-2))
		for r := 1; r < req.Height-1; r++ {
			for c := 1; c < req.Width-1; c++ {
				interior = append(interior, game.Position{Row: r, Col: c})
			}
		}
		rng.Shuffle(len(interior), func(i, j int) { interior[i], interior[j] = interior[j], interior[i] })

		// Place random interior wall obstacles.
		idx := 0
		placedWalls := 0
		for idx < len(interior) && placedWalls < req.WallCount {
			p := interior[idx]
			idx++
			grid[p.Row][p.Col] = '#'
			placedWalls++
		}

		// Collect remaining open cells.
		open := interior[idx:]
		if len(open) < req.Boxes*2+1 {
			continue
		}

		// Helper: avoid spawning boxes in immediate wall corners.
		isCorner := func(p game.Position) bool {
			v := grid[p.Row-1][p.Col] == '#' || grid[p.Row+1][p.Col] == '#'
			h := grid[p.Row][p.Col-1] == '#' || grid[p.Row][p.Col+1] == '#'
			return v && h
		}

		nonCorner := make([]game.Position, 0, len(open))
		for _, p := range open {
			if !isCorner(p) {
				nonCorner = append(nonCorner, p)
			}
		}
		if len(nonCorner) < req.Boxes+1 {
			continue
		}

		// Pick targets from open cells (avoiding dead-end corners when possible).
		targetCandidates := append([]game.Position(nil), open...)
		rng.Shuffle(len(targetCandidates), func(i, j int) {
			targetCandidates[i], targetCandidates[j] = targetCandidates[j], targetCandidates[i]
		})
		used := map[game.Position]bool{}
		targets := make([]game.Position, 0, req.Boxes)
		for _, p := range targetCandidates {
			if len(targets) >= req.Boxes {
				break
			}
			targets = append(targets, p)
			used[p] = true
		}

		// Pick boxes from non-corner cells not already on targets (so puzzle needs moves).
		boxCandidates := append([]game.Position(nil), nonCorner...)
		rng.Shuffle(len(boxCandidates), func(i, j int) {
			boxCandidates[i], boxCandidates[j] = boxCandidates[j], boxCandidates[i]
		})
		boxes := make([]game.Position, 0, req.Boxes)
		for _, p := range boxCandidates {
			if len(boxes) >= req.Boxes {
				break
			}
			if !used[p] {
				boxes = append(boxes, p)
				used[p] = true
			}
		}
		if len(boxes) < req.Boxes {
			continue
		}

		// Pick player position.
		var player game.Position
		foundPlayer := false
		for _, p := range open {
			if !used[p] {
				player = p
				foundPlayer = true
				break
			}
		}
		if !foundPlayer {
			continue
		}

		for _, p := range targets {
			grid[p.Row][p.Col] = '.'
		}
		for _, p := range boxes {
			grid[p.Row][p.Col] = '$'
		}
		grid[player.Row][player.Col] = '@'

		var sb strings.Builder
		for r := 0; r < req.Height; r++ {
			sb.WriteString(string(grid[r]))
			if r+1 < req.Height {
				sb.WriteByte('\n')
			}
		}
		raw := sb.String()
		b, err := sokoban.Parse(raw)
		if err != nil {
			continue
		}
		if minSteps, ok := bfsSolvable(b, 25000); ok && minSteps >= 2 {
			return b, raw, minSteps, nil
		}
	}

	return sokoban.Board{}, "", 0, fmt.Errorf("gagal membuat level acak yang solvable setelah %d percobaan; coba kurangi jumlah wall atau box", maxAttempts)
}

func bfsSolvable(b sokoban.Board, maxStates int) (int, bool) {
	start := b.Start()
	if b.Won(start) {
		return 0, true
	}
	type node struct {
		state sokoban.State
		depth int
	}
	visited := map[string]bool{b.Key(start): true}
	queue := []node{{state: start, depth: 0}}
	head := 0
	for head < len(queue) && len(visited) < maxStates {
		cur := queue[head]
		head++
		for _, a := range train.Legal(b, cur.state) {
			next, moved, err := b.Step(cur.state, a)
			if err != nil || !moved {
				continue
			}
			if b.Won(next) {
				return cur.depth + 1, true
			}
			if b.Deadlocked(next) {
				continue
			}
			k := b.Key(next)
			if !visited[k] {
				visited[k] = true
				queue = append(queue, node{state: next, depth: cur.depth + 1})
			}
		}
	}
	return 0, false
}
