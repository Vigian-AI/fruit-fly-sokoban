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

func TestNormalizerMasksConstantAndTopK(t *testing.T) {
	// Dim 0: always 0 (silent), Dim 1: always 0.8 (constant), Dim 2: small variation, Dim 3: large variation
	s1 := []float64{0, 0.8, 0.1, 1.0}
	s2 := []float64{0, 0.8, 0.2, 5.0}
	n := NewNormalizer(4, 0)
	n.Observe(s1)
	n.Observe(s2)

	if n.ActiveCount() != 2 {
		t.Fatalf("ActiveCount = %d, want 2 (dims 2 and 3)", n.ActiveCount())
	}
	z1 := n.Normalize(s1)
	z2 := n.Normalize(s2)
	if z1[0] != 0 || z1[1] != 0 || z2[0] != 0 || z2[1] != 0 {
		t.Fatalf("expected silent/constant dims to be zeroed: z1=%v z2=%v", z1, z2)
	}
	if math.Abs(z1[3]+1.0) > 1e-6 || math.Abs(z2[3]-1.0) > 1e-6 {
		t.Fatalf("expected standardized dim 3 to be [-1, +1], got [%v, %v]", z1[3], z2[3])
	}
	rawCos := CosineSimilarity(s1, s2)
	normCos := CosineSimilarity(z1, z2)
	if normCos >= rawCos {
		t.Fatalf("expected normalized cosine (%v) < raw cosine (%v)", normCos, rawCos)
	}

	// TopK=1 should retain only the highest-variance dimension (dim 3)
	nTop := NewNormalizer(4, 1)
	nTop.Observe(s1)
	nTop.Observe(s2)
	if nTop.ActiveCount() != 1 {
		t.Fatalf("TopK=1 ActiveCount = %d, want 1", nTop.ActiveCount())
	}
	zt := nTop.Normalize(s2)
	if zt[2] != 0 || zt[3] == 0 {
		t.Fatalf("expected TopK=1 to keep only dim 3, got %v", zt)
	}
}

func TestUpdateAdvantageNormAndEntropyBonus(t *testing.T) {
	p := New(2)
	// Make Up strongly preferred over Down
	p.Bias[game.Up] = 2.0
	p.Bias[game.Down] = 0.0
	x := []float64{1.0, 0.0}
	legal := []game.Action{game.Up, game.Down}
	probs, err := p.Probs(x, legal)
	if err != nil {
		t.Fatal(err)
	}
	beforeUp := p.Bias[game.Up]
	beforeDown := p.Bias[game.Down]

	// Equal advantages -> after advantage norm or with zero advantage, only entropy bonus acts:
	// it should reduce the dominant logit (Up) and raise the minor logit (Down).
	p.UpdateWithOptions([]Transition{{
		Features: x,
		Action:   game.Up,
		Probs:    probs,
		Return:   p.Value(x),
		Value:    p.Value(x),
		Temp:     1.0,
	}}, 0.5, UpdateOptions{NormalizeAdvantage: true, EntropyCoef: 0.1})

	if p.Bias[game.Up] >= beforeUp {
		t.Fatalf("entropy bonus should lower dominant action bias: before=%v after=%v", beforeUp, p.Bias[game.Up])
	}
	if p.Bias[game.Down] <= beforeDown {
		t.Fatalf("entropy bonus should raise minor action bias: before=%v after=%v", beforeDown, p.Bias[game.Down])
	}
}

func TestProbsWithTempAndMLPRoundTrip(t *testing.T) {
	p := NewMLP(3, 8, 42)
	p.Normalizer = NewNormalizer(3, 0)
	p.Normalizer.Observe([]float64{1, 2, 3})
	p.Normalizer.Observe([]float64{2, 4, 3})

	x := []float64{2, 4, 3}
	legal := []game.Action{game.Up, game.Right}
	p.Bias[game.Up] = 1.5

	pHigh, err := p.ProbsWithTemp(x, legal, 3.0)
	if err != nil {
		t.Fatal(err)
	}
	pLow, err := p.ProbsWithTemp(x, legal, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	if pLow[game.Up] <= pHigh[game.Up] {
		t.Fatalf("expected lower temperature to sharpen probability: low=%v high=%v", pLow[game.Up], pHigh[game.Up])
	}

	nx := p.PrepareInput(x)
	p.UpdateWithOptions([]Transition{{
		Features: nx,
		Action:   game.Up,
		Probs:    pLow,
		Return:   5.0,
		Value:    p.ValuePrepared(nx),
		Temp:     0.5,
	}}, 0.05, UpdateOptions{NormalizeAdvantage: false, EntropyCoef: 0.01})

	path := t.TempDir() + "/mlp_ckpt.json"
	if err := p.Save(path); err != nil {
		t.Fatalf("Save MLP: %v", err)
	}
	loaded, err := Load(path)
	if err != nil {
		t.Fatalf("Load MLP: %v", err)
	}
	if loaded.HiddenDim != 8 || loaded.Normalizer == nil || loaded.Normalizer.ActiveCount() != 2 {
		t.Fatalf("unexpected loaded MLP metadata: hidden=%d norm=%+v", loaded.HiddenDim, loaded.Normalizer)
	}
	origProbs, _ := p.Probs(x, legal)
	loadedProbs, _ := loaded.Probs(x, legal)
	if math.Abs(origProbs[game.Up]-loadedProbs[game.Up]) > 1e-9 {
		t.Fatalf("loaded MLP probs mismatch: %v vs %v", origProbs, loadedProbs)
	}
}
