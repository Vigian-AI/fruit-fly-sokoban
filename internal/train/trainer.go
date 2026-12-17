package train

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"time"

	"sokoban-fruit-fly/internal/game"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/readout"
)

const DefaultMaxStateVisits = 12

type Config struct {
	Episodes           int     `json:"episodes"`
	MaxSteps           int     `json:"max_steps"`
	MaxStateVisits     int     `json:"max_state_visits,omitempty"`
	LearningRate       float64 `json:"learning_rate"`
	Gamma              float64 `json:"gamma"`
	Seed               int64   `json:"seed"`
	Neurons            int     `json:"neurons"`
	ShapingScale       float64 `json:"shaping_scale,omitempty"`
	NormalizeFeatures  bool    `json:"normalize_features,omitempty"`
	TopKFeatures       int     `json:"top_k_features,omitempty"`
	NormalizeAdvantage bool    `json:"normalize_advantage,omitempty"`
	BatchEpisodes      int     `json:"batch_episodes,omitempty"`
	EntropyCoef        float64 `json:"entropy_coef,omitempty"`
	TempStart          float64 `json:"temp_start,omitempty"`
	TempEnd            float64 `json:"temp_end,omitempty"`
}

type Level struct {
	Name  string
	Board sokoban.Board
}

type Metric struct {
	Episode    int     `json:"episode"`
	Level      string  `json:"level,omitempty"`
	Reward     float64 `json:"reward"`
	Steps      int     `json:"steps"`
	Success    bool    `json:"success"`
	Deadlock   bool    `json:"deadlock"`
	Loop       bool    `json:"loop"`
	Timeout    bool    `json:"timeout"`
	DurationMS int64   `json:"duration_ms"`
}

type Trainer struct {
	Board     sokoban.Board
	Levels    []Level
	Extractor func(sokoban.Board, sokoban.State) ([]float64, error)
	Policy    *readout.Policy
	Config    Config
}

func Legal(b sokoban.Board, s sokoban.State) []game.Action {
	out := []game.Action{}
	for _, a := range game.Actions() {
		if b.Legal(s, a) {
			out = append(out, a)
		}
	}
	return out
}

func (t *Trainer) resolvedLevels() ([]Level, error) {
	if len(t.Levels) > 0 {
		return t.Levels, nil
	}
	if t.Board.Width > 0 && t.Board.Height > 0 {
		return []Level{{Board: t.Board}}, nil
	}
	return nil, fmt.Errorf("at least one level is required")
}

func (t *Trainer) Run(output string) ([]Metric, error) {
	if t.Config.Episodes <= 0 {
		return nil, fmt.Errorf("episodes must be positive")
	}
	if t.Config.MaxSteps <= 0 {
		return nil, fmt.Errorf("max_steps must be positive")
	}
	levels, err := t.resolvedLevels()
	if err != nil {
		return nil, err
	}
	maxStateVisits := t.Config.MaxStateVisits
	if maxStateVisits <= 0 {
		maxStateVisits = DefaultMaxStateVisits
	}
	batchEpisodes := t.Config.BatchEpisodes
	if batchEpisodes <= 0 {
		batchEpisodes = 1
	}

	normSeen := map[string]bool{}
	if t.Config.NormalizeFeatures {
		if t.Policy.Normalizer == nil {
			t.Policy.Normalizer = readout.NewNormalizer(t.Policy.Dimension, t.Config.TopKFeatures)
		}
		if err := t.warmupNormalizer(levels, normSeen); err != nil {
			return nil, err
		}
	}

	updateOpts := readout.UpdateOptions{
		NormalizeAdvantage: t.Config.NormalizeAdvantage,
		EntropyCoef:        t.Config.EntropyCoef,
	}

	rng := randSource(t.Config.Seed)
	metrics := make([]Metric, 0, t.Config.Episodes)
	batch := make([]readout.Transition, 0, 256)
	batchEpCount := 0

	for ep := 1; ep <= t.Config.Episodes; ep++ {
		start := time.Now()
		temp := t.episodeTemp(ep)
		lvl := levels[(ep-1)%len(levels)]
		board := lvl.Board
		state := board.Start()
		visits := map[string]int{board.Key(state): 1}
		transitions := []readout.Transition{}
		stepRewards := []float64{}
		reward := 0.0
		steps := 0
		success, deadlock, loop, timeout := false, false, false, false
		for step := 0; step < t.Config.MaxSteps; step++ {
			x, e := t.Extractor(board, state)
			if e != nil {
				return nil, e
			}
			if t.Config.NormalizeFeatures && t.Policy.Normalizer != nil {
				sk := lvl.Name + "|" + board.Key(state)
				if !normSeen[sk] {
					t.Policy.Normalizer.Observe(x)
					normSeen[sk] = true
				}
			}
			legal := Legal(board, state)
			if len(legal) == 0 {
				deadlock = true
				reward -= 10
				if len(stepRewards) > 0 {
					stepRewards[len(stepRewards)-1] -= 10
				}
				break
			}
			nx := t.Policy.PrepareInput(x)
			probs, e := t.Policy.ProbsPrepared(nx, legal, temp)
			if e != nil {
				return nil, e
			}
			a := readout.Sample(probs, legal, rng)
			transitions = append(transitions, readout.Transition{
				Features: nx,
				Action:   a,
				Probs:    probs,
				Value:    t.Policy.ValuePrepared(nx),
				Temp:     temp,
			})
			next, moved, e := board.Step(state, a)
			if e != nil {
				return nil, e
			}
			steps++
			nextKey := board.Key(next)
			visits[nextKey]++
			stepReward := -1.0
			if !moved || visits[nextKey] > 1 {
				stepReward = -2.0
			}
			if t.Config.ShapingScale > 0 {
				phiCur := -t.Config.ShapingScale * float64(board.MinBoxTargetDistance(state))
				phiNext := -t.Config.ShapingScale * float64(board.MinBoxTargetDistance(next))
				stepReward += t.Config.Gamma*phiNext - phiCur
			}
			if board.Won(next) {
				stepReward += 100
				reward += stepReward
				stepRewards = append(stepRewards, stepReward)
				success = true
				state = next
				break
			}
			state = next
			if board.Deadlocked(state) {
				stepReward -= 10
				reward += stepReward
				stepRewards = append(stepRewards, stepReward)
				deadlock = true
				break
			}
			if !moved || visits[nextKey] >= maxStateVisits {
				stepReward -= 10
				reward += stepReward
				stepRewards = append(stepRewards, stepReward)
				loop = true
				break
			}
			reward += stepReward
			stepRewards = append(stepRewards, stepReward)
		}
		if !success && !deadlock && !loop {
			timeout = true
		}
		ret := 0.0
		for i := len(transitions) - 1; i >= 0; i-- {
			ret = stepRewards[i] + t.Config.Gamma*ret
			transitions[i].Return = ret
		}
		batch = append(batch, transitions...)
		batchEpCount++
		if batchEpCount >= batchEpisodes || ep == t.Config.Episodes {
			t.Policy.UpdateWithOptions(batch, t.Config.LearningRate, updateOpts)
			batch = batch[:0]
			batchEpCount = 0
		}
		metrics = append(metrics, Metric{
			Episode:    ep,
			Level:      lvl.Name,
			Reward:     reward,
			Steps:      steps,
			Success:    success,
			Deadlock:   deadlock,
			Loop:       loop,
			Timeout:    timeout,
			DurationMS: time.Since(start).Milliseconds(),
		})
	}
	if err := os.MkdirAll(output, 0755); err != nil {
		return nil, err
	}
	f, e := os.Create(filepath.Join(output, "training.csv"))
	if e != nil {
		return nil, e
	}
	defer f.Close()
	w := csv.NewWriter(f)
	_ = w.Write([]string{"episode", "level", "reward", "steps", "success", "deadlock", "loop", "timeout", "duration_ms"})
	for _, m := range metrics {
		_ = w.Write([]string{fmt.Sprint(m.Episode), m.Level, fmt.Sprint(m.Reward), fmt.Sprint(m.Steps), fmt.Sprint(m.Success), fmt.Sprint(m.Deadlock), fmt.Sprint(m.Loop), fmt.Sprint(m.Timeout), fmt.Sprint(m.DurationMS)})
	}
	w.Flush()
	if e = w.Error(); e != nil {
		return nil, e
	}
	b, e := json.MarshalIndent(metrics, "", "  ")
	if e != nil {
		return nil, e
	}
	if e = os.WriteFile(filepath.Join(output, "training.json"), b, 0644); e != nil {
		return nil, e
	}
	return metrics, nil
}

func (t *Trainer) warmupNormalizer(levels []Level, seen map[string]bool) error {
	for _, lvl := range levels {
		s0 := lvl.Board.Start()
		k0 := lvl.Name + "|" + lvl.Board.Key(s0)
		if !seen[k0] {
			x, err := t.Extractor(lvl.Board, s0)
			if err != nil {
				return err
			}
			t.Policy.Normalizer.Observe(x)
			seen[k0] = true
		}
		for _, a := range Legal(lvl.Board, s0) {
			next, moved, err := lvl.Board.Step(s0, a)
			if err != nil {
				return err
			}
			if !moved {
				continue
			}
			kn := lvl.Name + "|" + lvl.Board.Key(next)
			if !seen[kn] {
				x, err := t.Extractor(lvl.Board, next)
				if err != nil {
					return err
				}
				t.Policy.Normalizer.Observe(x)
				seen[kn] = true
			}
		}
	}
	return nil
}

func (t *Trainer) episodeTemp(ep int) float64 {
	start := t.Config.TempStart
	end := t.Config.TempEnd
	if start <= 0 && end <= 0 {
		return 1.0
	}
	if start <= 0 {
		return end
	}
	if end <= 0 || t.Config.Episodes <= 1 {
		return start
	}
	progress := float64(ep-1) / float64(t.Config.Episodes-1)
	return start + progress*(end-start)
}

func randSource(seed int64) *rand.Rand { return rand.New(rand.NewSource(seed)) }
