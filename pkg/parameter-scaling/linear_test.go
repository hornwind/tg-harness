package parameterscaling

import (
	"math"
	"testing"
)

func TestLinearScaler_Scale(t *testing.T) {
	scaler := &LinearScaler{}
	epsilon := 1e-10

	tests := []struct {
		name        string
		startVal    float64
		endVal      float64
		utilization float64
		want        float64
	}{
		// Boundary tests
		{"0% utilization returns startVal", 1.0, 0.5, 0.0, 1.0},
		{"100% utilization returns endVal", 1.0, 0.5, 1.0, 0.5},

		// Midpoint test
		{"50% utilization returns midpoint", 1.0, 0.5, 0.5, 0.75},

		// Clamping tests
		{"negative utilization clamped to 0", 1.0, 0.5, -0.5, 1.0},
		{"utilization > 1 clamped to 1", 1.0, 0.5, 1.5, 0.5},

		// Bidirectional tests (decreasing)
		{"decreasing: 25% from 1.0 to 0.5", 1.0, 0.5, 0.25, 0.875},
		{"decreasing: 75% from 1.0 to 0.5", 1.0, 0.5, 0.75, 0.625},

		// Bidirectional tests (increasing)
		{"increasing: 25% from 0.0 to 1.5", 0.0, 1.5, 0.25, 0.375},
		{"increasing: 75% from 0.0 to 1.5", 0.0, 1.5, 0.75, 1.125},

		// Edge case: same start and end
		{"same start and end returns same value", 0.7, 0.7, 0.5, 0.7},

		// Real-world scenario
		{"temperature scaling at 75%", 1.0, 0.5, 0.75, 0.625},

		// NaN utilization → clamped to 0 → startVal
		{"NaN utilization", 1.0, 2.0, math.NaN(), 1.0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := scaler.Scale(tt.startVal, tt.endVal, tt.utilization)
			if math.Abs(got-tt.want) > epsilon {
				t.Errorf("Scale(%v, %v, %v) = %v, want %v",
					tt.startVal, tt.endVal, tt.utilization, got, tt.want)
			}
		})
	}
}

func TestLinearScaler_InterfaceCompliance(t *testing.T) {
	// Compile-time check that LinearScaler implements ParameterScaler
	var _ ParameterScaler = &LinearScaler{}
}
