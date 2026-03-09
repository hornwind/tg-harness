package parameterscaling

import (
	"fmt"
	"math"
)

// PowerScaler implements polynomial scaling (e.g., quadratic, cubic).
// It keeps the value closer to startVal for a long time, then spikes towards endVal.
//
// Use case: Frequency/Presence penalty - allow natural speech early,
// aggressively prevent repetition when context is saturated.
//
// Recommended degrees:
//   - 2.0: Quadratic - moderate acceleration
//   - 3.0: Cubic - aggressive spike at 90%+
type PowerScaler struct {
	Degree float64 // Example: 2.0 for quadratic, 3.0 for cubic curve
}

// NewPowerScaler creates a PowerScaler with validated degree.
func NewPowerScaler(degree float64) (*PowerScaler, error) {
	if degree <= 0 {
		return nil, fmt.Errorf("degree must be > 0, got %f", degree)
	}
	return &PowerScaler{Degree: degree}, nil
}

// Scale calculates the power-scaled value.
// Formula: V = startVal + (endVal - startVal) * utilization^Degree
func (s *PowerScaler) Scale(startVal, endVal, utilization float64) float64 {
	u := clampUtilization(utilization)

	degree := s.Degree
	if degree <= 0 {
		degree = 1.0
	}

	// Formula: V = start + (end - start) * U^Degree
	return startVal + (endVal-startVal)*math.Pow(u, degree)
}
