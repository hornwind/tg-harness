package parameterscaling

import (
	"fmt"
	"math"
)

// SigmoidScaler implements an S-curve for smooth transitions between two states.
// It stays flat near startVal before the midpoint, transitions rapidly around
// the midpoint, then flattens near endVal after the midpoint.
//
// Use case: Two-state behavior ("free conversation" -> "strict economy mode")
// without abrupt changes.
//
// Recommended values:
//   - Steepness 10-12: Moderate transition
//   - Steepness 15-20: Sharp transition
//   - Midpoint 0.75: Late transition
//   - Midpoint 0.80: Very late transition
type SigmoidScaler struct {
	Steepness float64 // Controls how sharp the transition is (e.g., 10.0 to 15.0)
	Midpoint  float64 // The utilization point (0.0 to 1.0) where transition happens (e.g., 0.75)
}

// NewSigmoidScaler creates a SigmoidScaler with validated parameters.
func NewSigmoidScaler(steepness, midpoint float64) (*SigmoidScaler, error) {
	if steepness == 0 {
		return nil, fmt.Errorf("steepness must not be 0")
	}
	if midpoint < 0 || midpoint > 1 {
		return nil, fmt.Errorf("midpoint must be between 0 and 1, got %f", midpoint)
	}
	return &SigmoidScaler{Steepness: steepness, Midpoint: midpoint}, nil
}

// Scale calculates the sigmoid-scaled value.
func (s *SigmoidScaler) Scale(startVal, endVal, utilization float64) float64 {
	u := clampUtilization(utilization)

	steepness := s.Steepness
	if steepness == 0 {
		steepness = 1.0
	}

	sigmoid := 1.0 / (1.0 + math.Exp(-steepness*(u-s.Midpoint)))
	s0 := 1.0 / (1.0 + math.Exp(-steepness*(0-s.Midpoint)))
	s1 := 1.0 / (1.0 + math.Exp(-steepness*(1-s.Midpoint)))
	normalized := (sigmoid - s0) / (s1 - s0)

	return startVal + (endVal-startVal)*normalized
}
