package eval

import (
	"math/rand"
	"sokoban-fruit-fly/internal/features"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/readout"
	"sokoban-fruit-fly/internal/train"
	"time"
)

type RandomResult struct {
	Episodes    int     `json:"episodes"`
	Successes   int     `json:"successes"`
	SuccessRate float64 `json:"success_rate"`
	AvgReward   float64 `json:"avg_reward"`
	AvgSteps    float64 `json:"avg_steps"`
}

type Result struct {
	Level          string        `json:"level,omitempty"`
	Success        bool          `json:"success"`
	Reward         float64       `json:"reward"`
	Steps          int           `json:"steps"`
	InferenceMS    int64         `json:"inference_ms"`
	RandomBaseline *RandomResult `json:"random_baseline,omitempty"`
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

// RunRandom evaluates a uniform random legal-action policy over episodes to
// provide an empirical chance baseline for a level.
func RunRandom(board sokoban.Board, maxSteps int, seed int64, episodes int) (RandomResult, error) {
	if episodes <= 0 {
		return RandomResult{}, nil
	}
	rng := rand.New(rand.NewSource(seed))
	successes := 0
	totalReward := 0.0
	totalSteps := 0
	for ep := 0; ep < episodes; ep++ {
		s := board.Start()
		visits := map[string]int{board.Key(s): 1}
		reward := 0.0
		steps := 0
		for step := 0; step < maxSteps; step++ {
			legal := train.Legal(board, s)
			if len(legal) == 0 {
				reward -= 10
				break
			}
			a := legal[rng.Intn(len(legal))]
			next, moved, err := board.Step(s, a)
			if err != nil {
				return RandomResult{}, err
			}
			steps++
			nextKey := board.Key(next)
			visits[nextKey]++
			if !moved || visits[nextKey] > 1 {
				reward -= 2
			} else {
				reward--
			}
			s = next
			if board.Won(s) {
				reward += 100
				successes++
				break
			}
			if board.Deadlocked(s) {
				reward -= 10
				break
			}
			if !moved || visits[nextKey] >= train.DefaultMaxStateVisits {
				reward -= 10
				break
			}
		}
		totalReward += reward
		totalSteps += steps
	}
	return RandomResult{
		Episodes:    episodes,
		Successes:   successes,
		SuccessRate: float64(successes) / float64(episodes),
		AvgReward:   totalReward / float64(episodes),
		AvgSteps:    float64(totalSteps) / float64(episodes),
	}, nil
}
