package parameterscaling

import "math"

// ParameterScaler defines the interface for all scaling algorithms.
// It allows you to easily swap scaling logic without changing the core bot code.
type ParameterScaler interface {
	// Scale calculates the dynamic parameter value.
	// utilization must be between 0.0 (empty context) and 1.0 (full context).
	// Values outside this range are clamped to [0.0, 1.0].
	Scale(startVal, endVal, utilization float64) float64
}

// Ratio calculates the ratio of part to total, clamped to [0.0, 1.0].
// Returns 0.0 if total is zero to avoid division by zero.
//
// This is useful for converting raw values (e.g., token counts) into
// utilization values for scaler functions.
//
// Example: Ratio(50000, 128000) returns 0.39 (39% utilization)
func Ratio(part, total int) float64 {
	if total <= 0 {
		return 0.0
	}
	r := float64(part) / float64(total)
	return math.Max(0.0, math.Min(1.0, r))
}

func clampUtilization(u float64) float64 {
	if math.IsNaN(u) {
		return 0.0
	}
	return math.Max(0.0, math.Min(1.0, u))
}
