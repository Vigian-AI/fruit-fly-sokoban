package eval

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"time"

	"sokoban-fruit-fly/internal/features"
	"sokoban-fruit-fly/internal/games/sokoban"
	"sokoban-fruit-fly/internal/readout"
	"sokoban-fruit-fly/internal/train"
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
	Deadlock       bool          `json:"deadlock"`
	Loop           bool          `json:"loop,omitempty"`
	Timeout        bool          `json:"timeout"`
	Reward         float64       `json:"reward"`
	Steps          int           `json:"steps"`
	InferenceMS    int64         `json:"inference_ms"`
	SeenInTraining *bool         `json:"seen_in_training,omitempty"`
	RandomBaseline *RandomResult `json:"random_baseline,omitempty"`
}

type SuccessRateMetrics struct {
	SolvedLevels int     `json:"solved_levels"`
	TotalLevels  int     `json:"total_levels"`
	RatePct      float64 `json:"rate_pct"`
}

type StepEfficiencyMetrics struct {
	SolvedLevels   int     `json:"solved_levels"`
	AvgStepsSolved float64 `json:"avg_steps_solved"`
	MinStepsSolved int     `json:"min_steps_solved"`
	MaxStepsSolved int     `json:"max_steps_solved"`
	AvgStepsAll    float64 `json:"avg_steps_all"`
}

type ConvergenceMetrics struct {
	Available             bool    `json:"available"`
	Converged             bool    `json:"converged"`
	EpisodesToConverge    int     `json:"episodes_to_converge"`
	TotalEpisodes         int     `json:"total_episodes"`
	WindowSize            int     `json:"window_size"`
	TolerancePct          float64 `json:"tolerance_pct"`
	FinalWindowSuccessPct float64 `json:"final_window_success_pct"`
	FinalWindowAvgReward  float64 `json:"final_window_avg_reward"`
	Status                string  `json:"status"`
}

type TrainingEffectivenessMetrics struct {
	Available            bool      `json:"available"`
	TotalEpisodes        int       `json:"total_episodes"`
	SegmentEpisodes      int       `json:"segment_episodes"`
	InitialSuccessPct    float64   `json:"initial_success_pct"`
	FinalSuccessPct      float64   `json:"final_success_pct"`
	DeltaSuccessPct      float64   `json:"delta_success_pct"`
	OverallSuccessPct    float64   `json:"overall_success_pct"`
	InitialAvgReward     float64   `json:"initial_avg_reward"`
	FinalAvgReward       float64   `json:"final_avg_reward"`
	DeltaAvgReward       float64   `json:"delta_avg_reward"`
	PhaseSuccessRatesPct []float64 `json:"phase_success_rates_pct,omitempty"`
}

type GeneralizationMetrics struct {
	Available            bool     `json:"available"`
	TrainedLevels        []string `json:"trained_levels,omitempty"`
	SeenLevels           []string `json:"seen_levels,omitempty"`
	SeenSolved           int      `json:"seen_solved"`
	SeenTotal            int      `json:"seen_total"`
	SeenSuccessRatePct   float64  `json:"seen_success_rate_pct"`
	UnseenLevels         []string `json:"unseen_levels,omitempty"`
	UnseenSolved         int      `json:"unseen_solved"`
	UnseenTotal          int      `json:"unseen_total"`
	UnseenSuccessRatePct float64  `json:"unseen_success_rate_pct"`
	UnseenAvgStepsSolved float64  `json:"unseen_avg_steps_solved"`
	GeneralizationGapPct float64  `json:"generalization_gap_pct"`
	Note                 string   `json:"note,omitempty"`
}

type Report struct {
	Mode                  string                       `json:"mode,omitempty"`
	Checkpoint            string                       `json:"checkpoint,omitempty"`
	AvgReward             float64                      `json:"avg_reward"`
	TotalInferenceMS      int64                        `json:"total_inference_ms"`
	SuccessRate           SuccessRateMetrics           `json:"success_rate"`
	StepEfficiency        StepEfficiencyMetrics        `json:"step_efficiency"`
	Convergence           ConvergenceMetrics           `json:"convergence"`
	TrainingEffectiveness TrainingEffectivenessMetrics `json:"training_effectiveness"`
	Generalization        GeneralizationMetrics        `json:"generalization"`
	Results               []Result                     `json:"results"`
}

type SuiteOptions struct {
	Mode                 string
	Checkpoint           string
	MaxSteps             int
	TrainingMetrics      []train.Metric
	TrainedLevels        []string
	ConvergenceWindow    int
	ConvergenceTolerance float64 // percentage points (default 5.0)
	RandomEpisodes       int
	Seed                 int64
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
			return Result{
				Success:     false,
				Deadlock:    true,
				Reward:      reward - 10,
				Steps:       step,
				InferenceMS: time.Since(start).Milliseconds(),
			}, nil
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
			return Result{
				Success:     true,
				Reward:      reward + 100,
				Steps:       step + 1,
				InferenceMS: time.Since(start).Milliseconds(),
			}, nil
		}
		if board.Deadlocked(s) {
			return Result{
				Success:     false,
				Deadlock:    true,
				Reward:      reward - 10,
				Steps:       step + 1,
				InferenceMS: time.Since(start).Milliseconds(),
			}, nil
		}
		if !moved || visited[nextKey] {
			return Result{
				Success:     false,
				Loop:        true,
				Reward:      reward - 10,
				Steps:       step + 1,
				InferenceMS: time.Since(start).Milliseconds(),
			}, nil
		}
		visited[nextKey] = true
	}
	return Result{
		Success:     false,
		Timeout:     true,
		Reward:      reward,
		Steps:       max,
		InferenceMS: time.Since(start).Milliseconds(),
	}, nil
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

func RunSuite(levels []train.Level, p *readout.Policy, f *features.Extractor, opts SuiteOptions) (Report, error) {
	if opts.MaxSteps <= 0 {
		return Report{}, fmt.Errorf("max_steps must be positive")
	}
	results := make([]Result, 0, len(levels))
	for i, lvl := range levels {
		r, err := Run(lvl.Board, p, f, opts.MaxSteps)
		if err != nil {
			return Report{}, err
		}
		r.Level = lvl.Name
		if opts.RandomEpisodes > 0 {
			rb, err := RunRandom(lvl.Board, opts.MaxSteps, opts.Seed+int64(i), opts.RandomEpisodes)
			if err != nil {
				return Report{}, err
			}
			r.RandomBaseline = &rb
		}
		results = append(results, r)
	}
	return Summarize(results, opts), nil
}

func Summarize(results []Result, opts SuiteOptions) Report {
	trainedSet := map[string]bool{}
	for _, name := range opts.TrainedLevels {
		if name != "" {
			trainedSet[name] = true
		}
	}
	if len(trainedSet) == 0 {
		for _, m := range opts.TrainingMetrics {
			if m.Level != "" {
				trainedSet[m.Level] = true
			}
		}
	}

	outResults := make([]Result, len(results))
	copy(outResults, results)

	solved := 0
	totalStepsSolved := 0
	minStepsSolved := 0
	maxStepsSolved := 0
	totalStepsAll := 0
	totalReward := 0.0
	var totalInf int64

	var seenLevels, unseenLevels []string
	seenSolved, unseenSolved := 0, 0
	unseenStepsSolved := 0

	for i := range outResults {
		r := &outResults[i]
		totalStepsAll += r.Steps
		totalReward += r.Reward
		totalInf += r.InferenceMS
		if r.Success {
			solved++
			totalStepsSolved += r.Steps
			if minStepsSolved == 0 || r.Steps < minStepsSolved {
				minStepsSolved = r.Steps
			}
			if r.Steps > maxStepsSolved {
				maxStepsSolved = r.Steps
			}
		}
		if len(trainedSet) > 0 && r.Level != "" {
			seen := trainedSet[r.Level]
			r.SeenInTraining = &seen
			if seen {
				seenLevels = append(seenLevels, r.Level)
				if r.Success {
					seenSolved++
				}
			} else {
				unseenLevels = append(unseenLevels, r.Level)
				if r.Success {
					unseenSolved++
					unseenStepsSolved += r.Steps
				}
			}
		}
	}

	total := len(outResults)
	ratePct := 0.0
	avgReward := 0.0
	avgStepsAll := 0.0
	if total > 0 {
		ratePct = round2(float64(solved) * 100.0 / float64(total))
		avgReward = round2(totalReward / float64(total))
		avgStepsAll = round2(float64(totalStepsAll) / float64(total))
	}
	avgStepsSolved := 0.0
	if solved > 0 {
		avgStepsSolved = round2(float64(totalStepsSolved) / float64(solved))
	}

	return Report{
		Mode:             opts.Mode,
		Checkpoint:       opts.Checkpoint,
		AvgReward:        avgReward,
		TotalInferenceMS: totalInf,
		SuccessRate: SuccessRateMetrics{
			SolvedLevels: solved,
			TotalLevels:  total,
			RatePct:      ratePct,
		},
		StepEfficiency: StepEfficiencyMetrics{
			SolvedLevels:   solved,
			AvgStepsSolved: avgStepsSolved,
			MinStepsSolved: minStepsSolved,
			MaxStepsSolved: maxStepsSolved,
			AvgStepsAll:    avgStepsAll,
		},
		Convergence:           computeConvergence(opts.TrainingMetrics, opts.ConvergenceWindow, opts.ConvergenceTolerance),
		TrainingEffectiveness: computeTrainingEffectiveness(opts.TrainingMetrics),
		Generalization:        computeGeneralization(trainedSet, seenLevels, seenSolved, unseenLevels, unseenSolved, unseenStepsSolved),
		Results:               outResults,
	}
}

func computeConvergence(metrics []train.Metric, window int, tolerancePct float64) ConvergenceMetrics {
	n := len(metrics)
	if n == 0 {
		return ConvergenceMetrics{
			Available: false,
			Status:    "data training tidak tersedia",
		}
	}
	if tolerancePct <= 0 {
		tolerancePct = 5.0
	}
	if window <= 0 {
		window = n / 5
		if window < 5 {
			window = 5
		}
		if window > 20 {
			window = 20
		}
	}
	if window > n {
		window = n
	}

	rollingSR := make([]float64, n-window+1)
	rollingReward := make([]float64, n-window+1)
	winSuccess := 0
	winReward := 0.0
	for i := 0; i < n; i++ {
		if metrics[i].Success {
			winSuccess++
		}
		winReward += metrics[i].Reward
		if i >= window {
			if metrics[i-window].Success {
				winSuccess--
			}
			winReward -= metrics[i-window].Reward
		}
		if i >= window-1 {
			idx := i - (window - 1)
			rollingSR[idx] = float64(winSuccess) * 100.0 / float64(window)
			rollingReward[idx] = winReward / float64(window)
		}
	}

	finalSR := rollingSR[len(rollingSR)-1]
	finalReward := rollingReward[len(rollingReward)-1]

	totalSuccess := 0
	for _, m := range metrics {
		if m.Success {
			totalSuccess++
		}
	}

	cm := ConvergenceMetrics{
		Available:             true,
		TotalEpisodes:         n,
		WindowSize:            window,
		TolerancePct:          round2(tolerancePct),
		FinalWindowSuccessPct: round2(finalSR),
		FinalWindowAvgReward:  round2(finalReward),
	}

	if totalSuccess == 0 || finalSR == 0 {
		cm.Converged = false
		cm.EpisodesToConverge = 0
		cm.Status = "belum konvergen (tingkat keberhasilan akhir 0%)"
		return cm
	}

	stableStart := len(rollingSR) - 1
	for i := 0; i < len(rollingSR); i++ {
		stable := true
		for j := i; j < len(rollingSR); j++ {
			if math.Abs(rollingSR[j]-finalSR) > tolerancePct {
				stable = false
				break
			}
		}
		if stable {
			stableStart = i
			break
		}
	}

	if len(rollingSR) > 1 && stableStart == len(rollingSR)-1 {
		cm.Converged = false
		cm.EpisodesToConverge = 0
		cm.Status = "belum stabil hingga episode terakhir"
		return cm
	}

	epIdx := stableStart + window - 1
	epNum := metrics[epIdx].Episode
	if epNum <= 0 {
		epNum = epIdx + 1
	}
	cm.Converged = true
	cm.EpisodesToConverge = epNum
	cm.Status = fmt.Sprintf("stabil sejak episode %d (window %d, ±%.1f%%)", epNum, window, tolerancePct)
	return cm
}

func computeTrainingEffectiveness(metrics []train.Metric) TrainingEffectivenessMetrics {
	n := len(metrics)
	if n == 0 {
		return TrainingEffectivenessMetrics{Available: false}
	}
	seg := n / 5
	if seg < 1 {
		seg = 1
	}

	initialSR, initialReward := sliceStats(metrics[:seg])
	finalSR, finalReward := sliceStats(metrics[n-seg:])
	overallSR, _ := sliceStats(metrics)

	phases := make([]float64, 0, 4)
	numPhases := 4
	if n < 4 {
		numPhases = n
	}
	for p := 0; p < numPhases; p++ {
		start := p * n / numPhases
		end := (p + 1) * n / numPhases
		if end > start {
			sr, _ := sliceStats(metrics[start:end])
			phases = append(phases, round2(sr))
		}
	}

	return TrainingEffectivenessMetrics{
		Available:            true,
		TotalEpisodes:        n,
		SegmentEpisodes:      seg,
		InitialSuccessPct:    round2(initialSR),
		FinalSuccessPct:      round2(finalSR),
		DeltaSuccessPct:      round2(finalSR - initialSR),
		OverallSuccessPct:    round2(overallSR),
		InitialAvgReward:     round2(initialReward),
		FinalAvgReward:       round2(finalReward),
		DeltaAvgReward:       round2(finalReward - initialReward),
		PhaseSuccessRatesPct: phases,
	}
}

func sliceStats(ms []train.Metric) (successPct float64, avgReward float64) {
	if len(ms) == 0 {
		return 0, 0
	}
	wins := 0
	rewardSum := 0.0
	for _, m := range ms {
		if m.Success {
			wins++
		}
		rewardSum += m.Reward
	}
	return float64(wins) * 100.0 / float64(len(ms)), rewardSum / float64(len(ms))
}

func computeGeneralization(trainedSet map[string]bool, seenLevels []string, seenSolved int, unseenLevels []string, unseenSolved int, unseenStepsSolved int) GeneralizationMetrics {
	trainedList := make([]string, 0, len(trainedSet))
	for name := range trainedSet {
		trainedList = append(trainedList, name)
	}
	sort.Strings(trainedList)

	gm := GeneralizationMetrics{
		TrainedLevels: trainedList,
		SeenLevels:    seenLevels,
		SeenSolved:    seenSolved,
		SeenTotal:     len(seenLevels),
		UnseenLevels:  unseenLevels,
		UnseenSolved:  unseenSolved,
		UnseenTotal:   len(unseenLevels),
	}

	if len(trainedSet) == 0 {
		gm.Available = false
		gm.Note = "daftar level training tidak diketahui (sediakan training.json atau flag -train-levels)"
		return gm
	}
	if len(seenLevels) > 0 {
		gm.SeenSuccessRatePct = round2(float64(seenSolved) * 100.0 / float64(len(seenLevels)))
	}
	if len(unseenLevels) == 0 {
		gm.Available = false
		gm.Note = "semua level evaluasi pernah dipakai saat training; latih pada subset level lalu evaluasi pada -levels all untuk mengukur generalisasi"
		return gm
	}

	gm.Available = true
	gm.UnseenSuccessRatePct = round2(float64(unseenSolved) * 100.0 / float64(len(unseenLevels)))
	if unseenSolved > 0 {
		gm.UnseenAvgStepsSolved = round2(float64(unseenStepsSolved) / float64(unseenSolved))
	}
	if len(seenLevels) > 0 {
		gm.GeneralizationGapPct = round2(gm.SeenSuccessRatePct - gm.UnseenSuccessRatePct)
	}
	return gm
}

func LoadTrainingMetrics(path string) ([]train.Metric, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var metrics []train.Metric
	if err := json.Unmarshal(raw, &metrics); err != nil {
		return nil, err
	}
	return metrics, nil
}

func SaveReport(path string, report Report) error {
	b, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0644)
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
