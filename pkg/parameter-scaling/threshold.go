package parameterscaling

import "fmt"

// ThresholdScaler implements piecewise scaling with hard triggers.
// It uses startVal below LowThreshold, endVal above HighThreshold,
// and linear interpolation between them.
//
// Use case: Maximum predictability, easiest to debug.
//
// Example:
//   - Below 60%: use startVal
//   - 60% to 90%: linear interpolation
//   - Above 90%: use endVal
type ThresholdScaler struct {
	LowThreshold  float64 // Below this: use startVal (e.g., 0.60)
	HighThreshold float64 // Above this: use endVal (e.g., 0.90)
}

// NewThresholdScaler creates a ThresholdScaler with validated thresholds.
func NewThresholdScaler(low, high float64) (*ThresholdScaler, error) {
	if low < 0 || low >= high || high > 1 {
		return nil, fmt.Errorf("require 0 <= low < high <= 1, got low=%f high=%f", low, high)
	}
	return &ThresholdScaler{LowThreshold: low, HighThreshold: high}, nil
}

// Scale calculates the threshold-scaled value.
// Below LowThreshold: returns startVal
// Above HighThreshold: returns endVal
// Between: linear interpolation
func (s *ThresholdScaler) Scale(startVal, endVal, utilization float64) float64 {
	u := clampUtilization(utilization)

	if s.LowThreshold >= s.HighThreshold {
		if u < s.LowThreshold {
			return startVal
		}
		return endVal
	}

	switch {
	case u < s.LowThreshold:
		return startVal
	case u >= s.HighThreshold:
		return endVal
	default:
		// Linear interpolation between thresholds
		// Normalize utilization to [0, 1] range within [LowThreshold, HighThreshold]
		normalized := (u - s.LowThreshold) / (s.HighThreshold - s.LowThreshold)
		return startVal + (endVal-startVal)*normalized
	}
}
