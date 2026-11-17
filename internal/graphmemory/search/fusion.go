package search

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// FusionMethod selects how filtered BM25 and cosine candidate windows combine.
type FusionMethod string

const (
	FusionRRF         FusionMethod = "rrf"
	FusionSoftmax     FusionMethod = "softmax"
	FusionSmoothRRF   FusionMethod = "smooth_rrf"
	FusionLinear      FusionMethod = "linear"
	FusionPower       FusionMethod = "power"
	FusionExponential FusionMethod = "exponential"
)

// FusionOptions controls fusion only; channel admission floors remain independent.
// Ranks are one-based. A nil Recipe.Fusion preserves the legacy RRF path.
type FusionOptions struct {
	Method            FusionMethod
	RankConstant      float64
	BM25Weight        float64
	CosineWeight      float64
	BM25Temperature   float64
	CosineTemperature float64
	Normalization     string
	Power             float64
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// Validate rejects malformed options without consulting retrieval dependencies.
func (o FusionOptions) Validate() error {
	switch o.Method {
	case FusionRRF, FusionSoftmax, FusionSmoothRRF, FusionLinear, FusionPower, FusionExponential:
	default:
		return fmt.Errorf("unknown fusion method %q", o.Method)
	}
	if !finite(o.RankConstant) || o.RankConstant < 0 {
		return fmt.Errorf("fusion rank_constant must be finite and nonnegative")
	}
	if !finite(o.BM25Weight) || !finite(o.CosineWeight) || o.BM25Weight < 0 || o.CosineWeight < 0 || o.BM25Weight == 0 && o.CosineWeight == 0 {
		return fmt.Errorf("fusion weights must be finite and nonnegative, with at least one positive")
	}
	if o.Normalization != "minmax" && o.Normalization != "l2" {
		return fmt.Errorf("unknown fusion normalization %q", o.Normalization)
	}
	if o.Method == FusionSoftmax || o.Method == FusionSmoothRRF || o.Method == FusionExponential {
		if !finite(o.BM25Temperature) || !finite(o.CosineTemperature) || o.BM25Temperature <= 0 || o.CosineTemperature <= 0 {
			return fmt.Errorf("fusion temperatures must be finite and positive")
		}
	}
	if o.Method == FusionPower && (!finite(o.Power) || o.Power <= 0) {
		return fmt.Errorf("fusion power must be finite and positive")
	}
	return nil
}

func validateFusionRecipe(r Recipe) error {
	if r.Fusion == nil {
		return nil
	}
	err := r.Fusion.Validate()
	if err == nil && (r.Scope != ScopeNode && r.Scope != ScopeEdge || r.Reranker != RerankerRRF && r.Reranker != RerankerCrossEncoder) {
		err = fmt.Errorf("explicit fusion supports only node/edge RRF or cross-encoder recipes")
	}
	if err == nil {
		for _, method := range r.Methods {
			if method != MethodBM25 && method != MethodCosineSimilarity {
				err = fmt.Errorf("explicit fusion does not support method %s", method)
				break
			}
		}
	}
	if err != nil {
		return grapherr.NewValidationError(opPublicSearch, err.Error())
	}
	return nil
}

func fuseCandidates(r Recipe, windows [][]Candidate, floor float64) ([]utils.ScoredID, error) {
	if r.Fusion == nil {
		return fusedScored(rankListsFrom(windows), floor), nil
	}
	o := *r.Fusion
	if err := o.Validate(); err != nil {
		return nil, grapherr.NewValidationError(opScopeSearch, err.Error())
	}
	if len(windows) != len(r.Methods) {
		return nil, grapherr.NewValidationError(opScopeSearch, "fusion candidate windows do not match methods")
	}
	var out []utils.ScoredID
	index := make(map[string]int)
	// Scaling weights before the weighted mean avoids an overflowing sum.
	weightScale := math.Max(o.BM25Weight, o.CosineWeight)
	denominator := o.BM25Weight/weightScale + o.CosineWeight/weightScale
	for k, window := range windows {
		weight, temperature := o.BM25Weight, o.BM25Temperature
		if r.Methods[k] == MethodCosineSimilarity {
			weight, temperature = o.CosineWeight, o.CosineTemperature
		}
		if weight == 0 {
			continue
		}
		if o.Method == FusionSoftmax || o.Method == FusionLinear || o.Method == FusionSmoothRRF {
			var err error
			window, err = uniqueFusionScores(window)
			if err != nil {
				return nil, grapherr.NewValidationError(opScopeSearch, err.Error())
			}
		}
		var scores []float64
		switch o.Method {
		case FusionRRF:
			scores = rrfFusion(window, o.RankConstant)
		case FusionPower:
			scores = powerFusion(window, o.Power)
		case FusionExponential:
			scores = exponentialFusion(window, temperature)
		case FusionSoftmax:
			scores = softmaxFusion(window, temperature)
		case FusionLinear:
			scores = linearFusion(window, o.Normalization)
		case FusionSmoothRRF:
			scores = smoothRRFFusion(window, o.RankConstant, temperature)
		}
		if o.Method == FusionSoftmax || o.Method == FusionLinear {
			weight = weight / weightScale / denominator
		}
		for i, candidate := range window {
			pos, ok := index[candidate.UUID]
			if !ok {
				pos = len(out)
				index[candidate.UUID] = pos
				out = append(out, utils.ScoredID{ID: candidate.UUID})
			}
			out[pos].Score += weight * scores[i]
			if !finite(out[pos].Score) {
				return nil, grapherr.NewValidationError(opScopeSearch, "fusion score overflow")
			}
		}
	}
	slices.SortStableFunc(out, func(a, b utils.ScoredID) int { return cmp.Compare(b.Score, a.Score) })
	return slices.DeleteFunc(out, func(s utils.ScoredID) bool { return s.Score < floor }), nil
}

// Score-based families use one maximum score per UUID, in first-seen order.
func uniqueFusionScores(window []Candidate) ([]Candidate, error) {
	out := make([]Candidate, 0, len(window))
	positions := make(map[string]int)
	for _, c := range window {
		if !finite(c.Score) {
			return nil, fmt.Errorf("fusion candidate %q has non-finite score", c.UUID)
		}
		if i, ok := positions[c.UUID]; ok {
			out[i].Score = math.Max(out[i].Score, c.Score)
		} else {
			positions[c.UUID] = len(out)
			out = append(out, c)
		}
	}
	return out, nil
}

func rrfFusion(window []Candidate, c float64) []float64 {
	scores := make([]float64, len(window))
	for i := range scores {
		scores[i] = 1 / (c + float64(i+1))
	}
	return scores
}
func powerFusion(window []Candidate, p float64) []float64 {
	scores := make([]float64, len(window))
	for i := range scores {
		scores[i] = math.Pow(float64(i+1), -p)
	}
	return scores
}
func exponentialFusion(window []Candidate, t float64) []float64 {
	scores := make([]float64, len(window))
	for i := range scores {
		scores[i] = math.Exp(-float64(i) / t)
	}
	return scores
}

func softmaxFusion(window []Candidate, t float64) []float64 {
	scores := make([]float64, len(window))
	if len(window) == 0 {
		return scores
	}
	maxScore := window[0].Score
	for _, c := range window {
		maxScore = math.Max(maxScore, c.Score)
	}
	total := 0.0
	for i, c := range window {
		scores[i] = math.Exp(temperatureDifference(c.Score, maxScore, t))
		total += scores[i]
	}
	for i := range scores {
		scores[i] /= total
	}
	return scores
}

func linearFusion(window []Candidate, normalization string) []float64 {
	scores := make([]float64, len(window))
	if len(window) == 0 {
		return scores
	}
	scale := 0.0
	for _, c := range window {
		scale = math.Max(scale, math.Abs(c.Score))
	}
	if normalization == "l2" {
		if scale == 0 {
			return scores
		}
		norm := 0.0
		for i, c := range window {
			scores[i] = c.Score / scale
			norm = math.Hypot(norm, scores[i])
		}
		for i := range scores {
			scores[i] /= norm
		}
		return scores
	}
	lo, hi := window[0].Score, window[0].Score
	for _, c := range window {
		lo = math.Min(lo, c.Score)
		hi = math.Max(hi, c.Score)
	}
	if lo == hi {
		for i := range scores {
			scores[i] = 1
		}
		return scores
	}
	// Scaling first keeps subtraction finite for opposite extreme scores.
	lo /= scale
	hi /= scale
	for i, c := range window {
		scores[i] = (c.Score/scale - lo) / (hi - lo)
	}
	return scores
}

func smoothRRFFusion(window []Candidate, c, t float64) []float64 {
	scores := make([]float64, len(window))
	for i, a := range window {
		rank := 1.0
		for j, b := range window {
			if i == j {
				continue
			}
			x := temperatureDifference(b.Score, a.Score, t)
			if x >= 0 {
				rank += 1 / (1 + math.Exp(-x))
			} else {
				e := math.Exp(x)
				rank += e / (1 + e)
			}
		}
		scores[i] = 1 / (c + rank)
	}
	return scores
}

// Subtract after scaling only when the unscaled difference overflows.
func temperatureDifference(a, b, temperature float64) float64 {
	difference := a - b
	if math.IsInf(difference, 0) {
		return a/temperature - b/temperature
	}
	return difference / temperature
}
