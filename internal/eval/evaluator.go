package eval

import (
	"sokoban-fruit-fly/internal/features"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/readout"
	"sokoban-fruit-fly/internal/train"
	"time"
)

type Result struct {
	Level       string  `json:"level,omitempty"`
	Success     bool    `json:"success"`
	Reward      float64 `json:"reward"`
	Steps       int     `json:"steps"`
	InferenceMS int64   `json:"inference_ms"`
}

func Run(board sokoban.Board, p *readout.Policy, f *features.Extractor, max int) (Result, error) {
	s := board.Start()
	visited := map[string]bool{board.Key(s): true}
	reward := 0.0
	start := time.Now()
	for step := 0; step < max; step++ {
		x, e := f.Extract(board, s)
		if e != nil {
			return Result{}, e
		}
		legal := train.Legal(board, s)
		if len(legal) == 0 {
			return Result{Reward: reward - 10, Steps: step, InferenceMS: time.Since(start).Milliseconds()}, nil
		}
		probs, e := p.Probs(x, legal)
		if e != nil {
			return Result{}, e
		}
		a := legal[0]
		for _, candidate := range legal {
			if probs[candidate] > probs[a] {
				a = candidate
			}
		}
		next, moved, e := board.Step(s, a)
		if e != nil {
			return Result{}, e
		}
		nextKey := board.Key(next)
		if !moved || visited[nextKey] {
			reward -= 2
		} else {
			reward--
		}
		s = next
		if board.Won(s) {
			return Result{Success: true, Reward: reward + 100, Steps: step + 1, InferenceMS: time.Since(start).Milliseconds()}, nil
		}
		if board.Deadlocked(s) {
			return Result{Success: false, Reward: reward - 10, Steps: step + 1, InferenceMS: time.Since(start).Milliseconds()}, nil
		}
		if !moved || visited[nextKey] {
			return Result{Success: false, Reward: reward - 10, Steps: step + 1, InferenceMS: time.Since(start).Milliseconds()}, nil
		}
		visited[nextKey] = true
	}
	return Result{Reward: reward, Steps: max, InferenceMS: time.Since(start).Milliseconds()}, nil
}
