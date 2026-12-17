package readout

import (
	"math"
	"sort"
)

const (
	normMinVariance = 1e-12
	normClipValue   = 5.0
)

// Normalizer tracks per-dimension running mean and variance (Welford's
// algorithm) over observed feature vectors, standardizes varying dimensions
// to zero mean and unit variance, and masks out silent/constant (or low-variance
// when TopK > 0) dimensions.
type Normalizer struct {
	Dimension int       `json:"dimension"`
	Count     int       `json:"count"`
	Mean      []float64 `json:"mean"`
	M2        []float64 `json:"m2"`
	TopK      int       `json:"top_k,omitempty"`
	Active    []bool    `json:"active"`
}

func NewNormalizer(dim, topK int) *Normalizer {
	active := make([]bool, dim)
	for i := range active {
		active[i] = true
	}
	return &Normalizer{
		Dimension: dim,
		Mean:      make([]float64, dim),
		M2:        make([]float64, dim),
		TopK:      topK,
		Active:    active,
	}
}

// Observe incorporates a raw feature vector into the running statistics and
// refreshes the active-dimension mask.
func (n *Normalizer) Observe(x []float64) {
	if n == nil || len(x) != n.Dimension {
		return
	}
	n.Count++
	c := float64(n.Count)
	for i, v := range x {
		delta := v - n.Mean[i]
		n.Mean[i] += delta / c
		delta2 := v - n.Mean[i]
		n.M2[i] += delta * delta2
	}
	n.refreshActive()
}

func (n *Normalizer) refreshActive() {
	if n.Count < 2 {
		for i := range n.Active {
			n.Active[i] = true
		}
		return
	}
	inv := 1.0 / float64(n.Count)
	type dimVar struct {
		idx int
		v   float64
	}
	varying := make([]dimVar, 0, n.Dimension)
	for i := 0; i < n.Dimension; i++ {
		variance := n.M2[i] * inv
		if variance > normMinVariance {
			n.Active[i] = true
			varying = append(varying, dimVar{idx: i, v: variance})
		} else {
			n.Active[i] = false
		}
	}
	if n.TopK > 0 && len(varying) > n.TopK {
		sort.Slice(varying, func(i, j int) bool {
			if varying[i].v != varying[j].v {
				return varying[i].v > varying[j].v
			}
			return varying[i].idx < varying[j].idx
		})
		for i := range n.Active {
			n.Active[i] = false
		}
		for i := 0; i < n.TopK; i++ {
			n.Active[varying[i].idx] = true
		}
	}
}

// Normalize returns a standardized copy of x with constant/silent dimensions zeroed.
func (n *Normalizer) Normalize(x []float64) []float64 {
	out := make([]float64, len(x))
	if n == nil || n.Count < 2 || len(x) != n.Dimension {
		copy(out, x)
		return out
	}
	inv := 1.0 / float64(n.Count)
	for i, v := range x {
		if i < len(n.Active) && !n.Active[i] {
			continue
		}
		variance := n.M2[i] * inv
		if variance <= normMinVariance {
			continue
		}
		z := (v - n.Mean[i]) / math.Sqrt(variance)
		if z > normClipValue {
			z = normClipValue
		} else if z < -normClipValue {
			z = -normClipValue
		}
		out[i] = z
	}
	return out
}

// ActiveCount returns the number of varying (non-masked) feature dimensions.
func (n *Normalizer) ActiveCount() int {
	if n == nil {
		return 0
	}
	count := 0
	for _, ok := range n.Active {
		if ok {
			count++
		}
	}
	return count
}

// CosineSimilarity computes the cosine similarity between two equal-length vectors.
func CosineSimilarity(a, b []float64) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}
