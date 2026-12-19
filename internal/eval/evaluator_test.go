package eval

import (
	"testing"

	"sokoban-fruit-fly/internal/train"
)

func TestSummarizeAllIndicators(t *testing.T) {
	// Simulate 20 episodes trained on level01 & level02:
	// First 6 episodes fail, episodes 7..20 succeed consistently -> converges early and improves effectiveness.
	training := make([]train.Metric, 20)
	for i := 0; i < 20; i++ {
		lvl := "level01"
		if i%2 == 1 {
			lvl = "level02"
		}
		ok := i >= 6
		rew := -20.0
		if ok {
			rew = 95.0
		}
		training[i] = train.Metric{
			Episode: i + 1,
			Level:   lvl,
			Reward:  rew,
			Steps:   5,
			Success: ok,
		}
	}

	evalResults := []Result{
		{Level: "level01", Success: true, Reward: 99, Steps: 1, InferenceMS: 2},
		{Level: "level02", Success: false, Timeout: true, Reward: -50, Steps: 50, InferenceMS: 5},
		{Level: "level03", Success: true, Reward: 95, Steps: 5, InferenceMS: 3},                   // unseen
		{Level: "level04", Success: false, Deadlock: true, Reward: -14, Steps: 4, InferenceMS: 2}, // unseen
	}

	rep := Summarize(evalResults, SuiteOptions{
		Mode:                 "lightweight",
		TrainingMetrics:      training,
		ConvergenceWindow:    5,
		ConvergenceTolerance: 5.0,
	})

	// 1. Tingkat keberhasilan: 2/4 = 50%
	if rep.SuccessRate.SolvedLevels != 2 || rep.SuccessRate.TotalLevels != 4 || rep.SuccessRate.RatePct != 50 {
		t.Fatalf("unexpected success_rate: %+v", rep.SuccessRate)
	}

	// 2. Efisiensi langkah: solved steps = (1 + 5)/2 = 3.0
	if rep.StepEfficiency.AvgStepsSolved != 3 || rep.StepEfficiency.MinStepsSolved != 1 || rep.StepEfficiency.MaxStepsSolved != 5 {
		t.Fatalf("unexpected step_efficiency: %+v", rep.StepEfficiency)
	}
	if rep.StepEfficiency.AvgStepsAll != 15 {
		t.Fatalf("expected avg_steps_all=15, got %v", rep.StepEfficiency.AvgStepsAll)
	}

	// 3. Konvergensi: episodes 7..11 is the first full window of 5 with 100% success -> episode 11
	if !rep.Convergence.Available || !rep.Convergence.Converged {
		t.Fatalf("expected converged, got %+v", rep.Convergence)
	}
	if rep.Convergence.EpisodesToConverge != 11 {
		t.Fatalf("expected episodes_to_converge=11, got %d (%+v)", rep.Convergence.EpisodesToConverge, rep.Convergence)
	}

	// 4. Efektivitas pelatihan: initial 4 episodes = 0%, final 4 episodes = 100%, delta = +100%
	if !rep.TrainingEffectiveness.Available {
		t.Fatalf("expected training_effectiveness available")
	}
	if rep.TrainingEffectiveness.InitialSuccessPct != 0 || rep.TrainingEffectiveness.FinalSuccessPct != 100 || rep.TrainingEffectiveness.DeltaSuccessPct != 100 {
		t.Fatalf("unexpected training_effectiveness: %+v", rep.TrainingEffectiveness)
	}
	if len(rep.TrainingEffectiveness.PhaseSuccessRatesPct) != 4 {
		t.Fatalf("expected 4 phase rates, got %v", rep.TrainingEffectiveness.PhaseSuccessRatesPct)
	}

	// 5. Generalisasi: seen=[level01,level02] (1/2=50%), unseen=[level03,level04] (1/2=50%)
	if !rep.Generalization.Available {
		t.Fatalf("expected generalization available: %+v", rep.Generalization)
	}
	if rep.Generalization.SeenSolved != 1 || rep.Generalization.SeenTotal != 2 || rep.Generalization.SeenSuccessRatePct != 50 {
		t.Fatalf("unexpected seen stats: %+v", rep.Generalization)
	}
	if rep.Generalization.UnseenSolved != 1 || rep.Generalization.UnseenTotal != 2 || rep.Generalization.UnseenSuccessRatePct != 50 {
		t.Fatalf("unexpected unseen stats: %+v", rep.Generalization)
	}
	if rep.Generalization.UnseenAvgStepsSolved != 5 {
		t.Fatalf("expected unseen_avg_steps_solved=5, got %v", rep.Generalization.UnseenAvgStepsSolved)
	}
}

func TestConvergenceZeroSuccessNotConverged(t *testing.T) {
	training := make([]train.Metric, 15)
	for i := range training {
		training[i] = train.Metric{Episode: i + 1, Level: "level02", Reward: -50, Steps: 50, Success: false}
	}
	rep := Summarize([]Result{{Level: "level02", Timeout: true, Steps: 50, Reward: -50}}, SuiteOptions{
		TrainingMetrics: training,
	})
	if rep.Convergence.Converged {
		t.Fatalf("zero-success run should not be marked converged: %+v", rep.Convergence)
	}
	if rep.Generalization.Available {
		t.Fatalf("all-seen run should mark generalization unavailable: %+v", rep.Generalization)
	}
}
