package sokoban

import (
	"fmt"
	"sokoban-fruit-fly/internal/game"
)

func delta(a game.Action) game.Position {
	switch a {
	case game.Up:
		return position(-1, 0)
	case game.Down:
		return position(1, 0)
	case game.Left:
		return position(0, -1)
	default:
		return position(0, 1)
	}
}

func (b Board) inBounds(p game.Position) bool {
	return p.Row >= 0 && p.Row < b.Height && p.Col >= 0 && p.Col < b.Width
}

func (b Board) blocked(p game.Position) bool {
	return !b.inBounds(p) || b.Walls[p]
}

func (b Board) Legal(s State, a game.Action) bool {
	d := delta(a)
	next := position(s.Player.Row+d.Row, s.Player.Col+d.Col)
	if b.blocked(next) {
		return false
	}
	i := boxAt(s, next)
	if i < 0 {
		return true
	}
	beyond := position(next.Row+d.Row, next.Col+d.Col)
	return !b.blocked(beyond) && boxAt(s, beyond) < 0
}

func boxAt(s State, p game.Position) int {
	for i, b := range s.Boxes {
		if b == p {
			return i
		}
	}
	return -1
}

func (b Board) Step(s State, a game.Action) (State, bool, error) {
	if a < game.Up || a > game.Right {
		return s, false, fmt.Errorf("invalid action %d", a)
	}
	if !b.Legal(s, a) {
		return s, false, nil
	}
	d := delta(a)
	next := position(s.Player.Row+d.Row, s.Player.Col+d.Col)
	out := State{Player: next, Boxes: append([]game.Position(nil), s.Boxes...)}
	if i := boxAt(out, next); i >= 0 {
		out.Boxes[i] = position(next.Row+d.Row, next.Col+d.Col)
	}
	return out, true, nil
}

func (b Board) Won(s State) bool {
	for _, p := range s.Boxes {
		if !b.Targets[p] {
			return false
		}
	}
	return len(s.Boxes) > 0
}

func (b Board) Deadlocked(s State) bool {
	for _, p := range s.Boxes {
		if b.Targets[p] {
			continue
		}
		if (b.blocked(position(p.Row-1, p.Col)) || b.blocked(position(p.Row+1, p.Col))) &&
			(b.blocked(position(p.Row, p.Col-1)) || b.blocked(position(p.Row, p.Col+1))) {
			return true
		}
	}
	return false
}

// MinBoxTargetDistance returns the minimum total Manhattan distance of a 1-to-1
// assignment matching every box in s to a distinct target on b.
func (b Board) MinBoxTargetDistance(s State) int {
	k := len(s.Boxes)
	if k == 0 || len(b.Targets) == 0 {
		return 0
	}
	targets := make([]game.Position, 0, len(b.Targets))
	for t := range b.Targets {
		targets = append(targets, t)
	}
	if len(targets) != k || k > 12 {
		// Fallback: greedy nearest target sum when counts differ or k is large.
		total := 0
		for _, box := range s.Boxes {
			best := -1
			for _, tgt := range targets {
				d := manhattan(box, tgt)
				if best < 0 || d < best {
					best = d
				}
			}
			if best > 0 {
				total += best
			}
		}
		return total
	}
	// Exact minimum-weight bipartite matching via bitmask DP over targets.
	size := 1 << k
	const inf = 1 << 30
	dp := make([]int, size)
	for i := 1; i < size; i++ {
		dp[i] = inf
	}
	for mask := 0; mask < size; mask++ {
		cur := dp[mask]
		if cur >= inf {
			continue
		}
		boxIdx := popcount(mask)
		if boxIdx >= k {
			continue
		}
		box := s.Boxes[boxIdx]
		for tIdx := 0; tIdx < k; tIdx++ {
			if mask&(1<<tIdx) != 0 {
				continue
			}
			nextMask := mask | (1 << tIdx)
			cost := cur + manhattan(box, targets[tIdx])
			if cost < dp[nextMask] {
				dp[nextMask] = cost
			}
		}
	}
	return dp[size-1]
}

func manhattan(a, b game.Position) int {
	dr := a.Row - b.Row
	if dr < 0 {
		dr = -dr
	}
	dc := a.Col - b.Col
	if dc < 0 {
		dc = -dc
	}
	return dr + dc
}

func popcount(x int) int {
	c := 0
	for x > 0 {
		x &= x - 1
		c++
	}
	return c
}
