package readout

import (
	"math"
	"sokoban-fruit-fly/internal/game"
	"testing"
)

func TestProbsMaskAndNormalize(t *testing.T) {
	p := New(2)
	got, err := p.Probs([]float64{1, 2}, []game.Action{game.Left, game.Right})
	if err != nil {
		t.Fatal(err)
	}
	if got[game.Up] != 0 || got[game.Down] != 0 {
		t.Fatal("illegal action was not masked")
	}
	if got[game.Left]+got[game.Right] < .999 || got[game.Left]+got[game.Right] > 1.001 {
		t.Fatal("probabilities do not sum to one")
	}
}

func TestUpdatePureReinforceAndBaselineGradient(t *testing.T) {
	p := New(2)
	x := []float64{1.0, 2.0}
	legal := []game.Action{game.Up, game.Down}
	probs, err := p.Probs(x, legal)
	if err != nil {
		t.Fatal(err)
	}
	val := p.Value(x) // 0.0
	ret := 10.0
	lr := 0.1

	p.Update([]Transition{{
		Features: x,
		Action:   game.Up,
		Probs:    probs,
		Return:   ret,
		Value:    val,
	}}, lr)

	// Pure baseline gradient descent on 0.5*(V - G)^2:
	// ValueWeights += lr * (G - V) * x, ValueBias += lr * (G - V)
	wantVW0 := lr * (ret - val) * x[0]
	wantVW1 := lr * (ret - val) * x[1]
	wantVB := lr * (ret - val)
	if math.Abs(p.ValueWeights[0]-wantVW0) > 1e-9 || math.Abs(p.ValueWeights[1]-wantVW1) > 1e-9 {
		t.Fatalf("ValueWeights = %v, want [%v %v]", p.ValueWeights, wantVW0, wantVW1)
	}
	if math.Abs(p.ValueBias-wantVB) > 1e-9 {
		t.Fatalf("ValueBias = %v, want %v", p.ValueBias, wantVB)
	}

	// Policy gradient for chosen action (Up, prob=0.5) should increase logit
	// and decrease logit for unchosen legal action (Down, prob=0.5), leaving illegal actions untouched.
	wantBiasUp := lr * (ret - val) * (1.0 - probs[game.Up])
	wantBiasDown := -lr * (ret - val) * probs[game.Down]
	if math.Abs(p.Bias[game.Up]-wantBiasUp) > 1e-9 {
		t.Fatalf("Bias[Up] = %v, want %v", p.Bias[game.Up], wantBiasUp)
	}
	if math.Abs(p.Bias[game.Down]-wantBiasDown) > 1e-9 {
		t.Fatalf("Bias[Down] = %v, want %v", p.Bias[game.Down], wantBiasDown)
	}
	if p.Bias[game.Left] != 0 || p.Bias[game.Right] != 0 {
		t.Fatalf("illegal action biases modified: %v", p.Bias)
	}
}
