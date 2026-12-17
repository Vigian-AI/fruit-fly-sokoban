package readout

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sokoban-fruit-fly/internal/game"
)

type Policy struct {
	Dimension    int         `json:"dimension"`
	HiddenDim    int         `json:"hidden_dim,omitempty"`
	HiddenW      [][]float64 `json:"hidden_weights,omitempty"`
	HiddenB      []float64   `json:"hidden_bias,omitempty"`
	Weights      [][]float64 `json:"weights"`
	Bias         []float64   `json:"bias"`
	ValueWeights []float64   `json:"value_weights"`
	ValueBias    float64     `json:"value_bias"`
	Normalizer   *Normalizer `json:"normalizer,omitempty"`
}

func New(d int) *Policy {
	p := &Policy{
		Dimension:    d,
		Weights:      make([][]float64, 4),
		Bias:         make([]float64, 4),
		ValueWeights: make([]float64, d),
	}
	for i := range p.Weights {
		p.Weights[i] = make([]float64, d)
	}
	return p
}

// NewMLP creates a one-hidden-layer ReLU readout head when hidden > 0, or a
// linear readout head when hidden <= 0.
func NewMLP(d, hidden int, seed int64) *Policy {
	if hidden <= 0 {
		return New(d)
	}
	rng := rand.New(rand.NewSource(seed))
	heScale := math.Sqrt(2.0 / float64(d))
	outScale := 0.01
	p := &Policy{
		Dimension:    d,
		HiddenDim:    hidden,
		HiddenW:      make([][]float64, hidden),
		HiddenB:      make([]float64, hidden),
		Weights:      make([][]float64, 4),
		Bias:         make([]float64, 4),
		ValueWeights: make([]float64, hidden),
	}
	for j := 0; j < hidden; j++ {
		p.HiddenW[j] = make([]float64, d)
		for i := 0; i < d; i++ {
			p.HiddenW[j][i] = rng.NormFloat64() * heScale
		}
	}
	for a := 0; a < 4; a++ {
		p.Weights[a] = make([]float64, hidden)
		for j := 0; j < hidden; j++ {
			p.Weights[a][j] = rng.NormFloat64() * outScale
		}
	}
	return p
}

// PrepareInput applies the policy's feature normalizer if enabled.
func (p *Policy) PrepareInput(x []float64) []float64 {
	if p.Normalizer != nil {
		return p.Normalizer.Normalize(x)
	}
	return x
}

func (p *Policy) hidden(nx []float64) []float64 {
	if p.HiddenDim <= 0 {
		return nx
	}
	h := make([]float64, p.HiddenDim)
	for j := 0; j < p.HiddenDim; j++ {
		sum := p.HiddenB[j]
		w := p.HiddenW[j]
		for i, v := range nx {
			sum += w[i] * v
		}
		if sum > 0 {
			h[j] = sum
		}
	}
	return h
}

func (p *Policy) logitsFromRep(rep []float64) []float64 {
	z := make([]float64, 4)
	for a := range z {
		z[a] = p.Bias[a]
		for i, v := range rep {
			z[a] += p.Weights[a][i] * v
		}
	}
	return z
}

// Probs computes masked softmax probabilities for raw feature vector x at temperature 1.0.
func (p *Policy) Probs(x []float64, legal []game.Action) ([]float64, error) {
	return p.ProbsWithTemp(x, legal, 1.0)
}

// ProbsWithTemp computes masked softmax probabilities for raw feature vector x at temperature temp.
func (p *Policy) ProbsWithTemp(x []float64, legal []game.Action, temp float64) ([]float64, error) {
	return p.ProbsPrepared(p.PrepareInput(x), legal, temp)
}

// ProbsPrepared computes masked softmax probabilities for an already-prepared feature vector.
func (p *Policy) ProbsPrepared(nx []float64, legal []game.Action, temp float64) ([]float64, error) {
	if len(legal) == 0 {
		return nil, fmt.Errorf("cannot compute policy with no legal actions")
	}
	if temp <= 0 {
		temp = 1.0
	}
	rep := p.hidden(nx)
	z := p.logitsFromRep(rep)
	maxz := math.Inf(-1)
	allowed := map[game.Action]bool{}
	for _, a := range legal {
		if a < game.Up || a > game.Right {
			return nil, fmt.Errorf("invalid legal action %d", a)
		}
		allowed[a] = true
		scaled := z[a] / temp
		if scaled > maxz {
			maxz = scaled
		}
	}
	out := make([]float64, 4)
	sum := 0.0
	for _, a := range legal {
		out[a] = math.Exp(z[a]/temp - maxz)
		sum += out[a]
	}
	for a := range out {
		if allowed[game.Action(a)] {
			out[a] /= sum
		}
	}
	return out, nil
}

func Sample(probs []float64, legal []game.Action, r *rand.Rand) game.Action {
	x := r.Float64()
	total := 0.0
	for _, a := range legal {
		total += probs[a]
		if x <= total {
			return a
		}
	}
	return legal[len(legal)-1]
}

// Value evaluates the baseline value head for raw feature vector x.
func (p *Policy) Value(x []float64) float64 {
	return p.ValuePrepared(p.PrepareInput(x))
}

// ValuePrepared evaluates the baseline value head for an already-prepared feature vector.
func (p *Policy) ValuePrepared(nx []float64) float64 {
	rep := p.hidden(nx)
	v := p.ValueBias
	for i, w := range rep {
		v += w * p.ValueWeights[i]
	}
	return v
}

type Transition struct {
	Features []float64
	Action   game.Action
	Probs    []float64
	Return   float64
	Value    float64
	Temp     float64
}

type UpdateOptions struct {
	NormalizeAdvantage bool
	EntropyCoef        float64
}

// Update performs a pure REINFORCE with linear/MLP value baseline gradient step.
func (p *Policy) Update(batch []Transition, lr float64) {
	p.UpdateWithOptions(batch, lr, UpdateOptions{})
}

// UpdateWithOptions updates policy and value baseline parameters with optional
// batch advantage normalization and entropy regularization.
func (p *Policy) UpdateWithOptions(batch []Transition, lr float64, opts UpdateOptions) {
	if len(batch) == 0 {
		return
	}
	advs := make([]float64, len(batch))
	for k, t := range batch {
		advs[k] = t.Return - t.Value
	}
	if opts.NormalizeAdvantage && len(batch) > 1 {
		mean := 0.0
		for _, a := range advs {
			mean += a
		}
		mean /= float64(len(advs))
		variance := 0.0
		for _, a := range advs {
			d := a - mean
			variance += d * d
		}
		std := math.Sqrt(variance / float64(len(advs)))
		if std > 1e-8 {
			for k := range advs {
				advs[k] = (advs[k] - mean) / std
			}
		}
	}

	repDim := p.Dimension
	if p.HiddenDim > 0 {
		repDim = p.HiddenDim
	}

	gw := make([][]float64, 4)
	for a := range gw {
		gw[a] = make([]float64, repDim)
	}
	gb := make([]float64, 4)
	gv := make([]float64, repDim)
	gc := 0.0

	var ghw [][]float64
	var ghb []float64
	if p.HiddenDim > 0 {
		ghw = make([][]float64, p.HiddenDim)
		for j := range ghw {
			ghw[j] = make([]float64, p.Dimension)
		}
		ghb = make([]float64, p.HiddenDim)
	}

	for k, t := range batch {
		temp := t.Temp
		if temp <= 0 {
			temp = 1.0
		}
		invTemp := 1.0 / temp
		adv := advs[k]

		entropy := 0.0
		if opts.EntropyCoef != 0 {
			for a := 0; a < 4; a++ {
				if t.Probs[a] > 0 {
					entropy -= t.Probs[a] * math.Log(t.Probs[a])
				}
			}
		}

		rep := p.hidden(t.Features)
		var dzArr [4]float64
		for a := 0; a < 4; a++ {
			if t.Probs[a] == 0 {
				continue
			}
			dz := adv * (t.Probs[a] - boolFloat(a == int(t.Action))) * invTemp
			if opts.EntropyCoef != 0 {
				dz += opts.EntropyCoef * t.Probs[a] * (math.Log(t.Probs[a]) + entropy) * invTemp
			}
			dzArr[a] = dz
			for j, v := range rep {
				gw[a][j] += dz * v
			}
			gb[a] += dz
		}

		dv := t.Value - t.Return
		for j, v := range rep {
			gv[j] += dv * v
		}
		gc += dv

		if p.HiddenDim > 0 {
			for j := 0; j < p.HiddenDim; j++ {
				if rep[j] <= 0 {
					continue
				}
				dh := dv * p.ValueWeights[j]
				for a := 0; a < 4; a++ {
					dh += dzArr[a] * p.Weights[a][j]
				}
				for i, x := range t.Features {
					ghw[j][i] += dh * x
				}
				ghb[j] += dh
			}
		}
	}

	scale := lr / float64(len(batch))
	for a := 0; a < 4; a++ {
		for j := range p.Weights[a] {
			p.Weights[a][j] -= scale * gw[a][j]
		}
		p.Bias[a] -= scale * gb[a]
	}
	for j := range p.ValueWeights {
		p.ValueWeights[j] -= scale * gv[j]
	}
	p.ValueBias -= scale * gc

	if p.HiddenDim > 0 {
		for j := 0; j < p.HiddenDim; j++ {
			for i := range p.HiddenW[j] {
				p.HiddenW[j][i] -= scale * ghw[j][i]
			}
			p.HiddenB[j] -= scale * ghb[j]
		}
	}
}

func boolFloat(v bool) float64 {
	if v {
		return 1
	}
	return 0
}

func (p *Policy) Save(path string) error {
	b, e := json.MarshalIndent(p, "", "  ")
	if e != nil {
		return e
	}
	return os.WriteFile(path, b, 0644)
}

func Load(path string) (*Policy, error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return nil, e
	}
	var p Policy
	if e = json.Unmarshal(b, &p); e != nil {
		return nil, e
	}
	if p.Dimension <= 0 || len(p.Weights) != 4 {
		return nil, fmt.Errorf("invalid policy checkpoint")
	}
	if p.HiddenDim > 0 && (len(p.HiddenW) != p.HiddenDim || len(p.HiddenB) != p.HiddenDim) {
		return nil, fmt.Errorf("invalid MLP policy checkpoint")
	}
	return &p, nil
}
