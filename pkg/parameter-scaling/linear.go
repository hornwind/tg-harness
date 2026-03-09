package parameterscaling

// LinearScaler implements simple uniform transition from startVal to endVal.
// At 0% utilization, returns startVal. At 100% utilization, returns endVal.
// At 50% utilization, returns the average of startVal and endVal.
//
// Use case: Temperature - smoothly reduce creativity as context fills.
type LinearScaler struct{}

// Scale calculates the linear interpolated value.
// Formula: V = startVal + (endVal - startVal) * utilization
func (s *LinearScaler) Scale(startVal, endVal, utilization float64) float64 {
	// Clamp utilization between 0.0 and 1.0 to prevent unexpected behavior
	u := clampUtilization(utilization)

	// Formula: V = start + (end - start) * U
	return startVal + (endVal-startVal)*u
}
