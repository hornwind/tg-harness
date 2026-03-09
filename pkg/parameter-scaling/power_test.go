package parameterscaling

import (
	"math"
	"testing"
)

func TestPowerScaler_Scale(t *testing.T) {
	epsilon := 1e-9

	// Default scaler: cubic (degree 3)
	scaler := &PowerScaler{Degree: 3.0}

	tests := []struct {
		name        string
		scaler      *PowerScaler
		startVal    float64
		endVal      float64
		utilization float64
		want        float64
	}{
		// Boundary tests
		{"0% utilization returns startVal", scaler, 0.0, 1.5, 0.0, 0.0},
		{"100% utilization returns endVal", scaler, 0.0, 1.5, 1.0, 1.5},

		// Low utilization - stays close to startVal (cubic curve)
		{"25% utilization: 0.25^3 = 0.0156", scaler, 0.0, 1.5, 0.25, 0.0234375},
		{"50% utilization: 0.5^3 = 0.125", scaler, 0.0, 1.5, 0.50, 0.1875},

		// High utilization - accelerates toward endVal
		{"75% utilization: 0.75^3 = 0.4219", scaler, 0.0, 1.5, 0.75, 0.6328125},
		{"90% utilization: 0.9^3 = 0.729", scaler, 0.0, 1.5, 0.90, 1.0935},

		// Clamping tests
		{"negative utilization clamped to 0", scaler, 0.0, 1.5, -0.5, 0.0},
		{"utilization > 1 clamped to 1", scaler, 0.0, 1.5, 1.5, 1.5},

		// Bidirectional (decreasing)
		{"decreasing: 50% from 1.0 to 0.5", scaler, 1.0, 0.5, 0.50, 0.9375},
		{"decreasing: 25% from 1.0 to 0.0", scaler, 1.0, 0.0, 0.25, 1.0 + (0.0-1.0)*math.Pow(0.25, 3)},
		{"decreasing: 75% from 2.0 to 0.5", scaler, 2.0, 0.5, 0.75, 2.0 + (0.5-2.0)*math.Pow(0.75, 3)},

		// Edge case: same start and end
		{"same start and end", scaler, 0.7, 0.7, 0.75, 0.7},

		// Zero-value struct (Degree defaults to 1.0 → linear behavior)
		{"zero-value struct at 0%", &PowerScaler{}, 1.0, 2.0, 0.0, 1.0},
		{"zero-value struct at 50%", &PowerScaler{}, 1.0, 2.0, 0.5, 1.5},
		{"zero-value struct at 100%", &PowerScaler{}, 1.0, 2.0, 1.0, 2.0},

		// NaN utilization → clamped to 0 → startVal
		{"NaN utilization", scaler, 1.0, 2.0, math.NaN(), 1.0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.scaler.Scale(tt.startVal, tt.endVal, tt.utilization)
			if math.Abs(got-tt.want) > epsilon {
				t.Errorf("Scale(%v, %v, %v) = %v, want %v",
					tt.startVal, tt.endVal, tt.utilization, got, tt.want)
			}
		})
	}
}

func TestPowerScaler_Quadratic(t *testing.T) {
	epsilon := 1e-9

	// Quadratic scaler (degree 2)
	scaler := &PowerScaler{Degree: 2.0}

	tests := []struct {
		name        string
		startVal    float64
		endVal      float64
		utilization float64
		want        float64
	}{
		// Quadratic curve: U^2
		{"0% utilization", 0.0, 1.5, 0.0, 0.0},
		{"25% utilization: 0.25^2 = 0.0625", 0.0, 1.5, 0.25, 0.09375},
		{"50% utilization: 0.5^2 = 0.25", 0.0, 1.5, 0.50, 0.375},
		{"75% utilization: 0.75^2 = 0.5625", 0.0, 1.5, 0.75, 0.84375},
		{"100% utilization", 0.0, 1.5, 1.0, 1.5},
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

func TestNewPowerScaler(t *testing.T) {
	// Valid
	s, err := NewPowerScaler(2.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if s.Degree != 2.0 {
		t.Fatalf("expected Degree 2.0, got %f", s.Degree)
	}

	// Invalid
	_, err = NewPowerScaler(0)
	if err == nil {
		t.Fatal("expected error for degree 0")
	}
	_, err = NewPowerScaler(-1)
	if err == nil {
		t.Fatal("expected error for negative degree")
	}
}

func TestPowerScaler_InterfaceCompliance(t *testing.T) {
	// Compile-time check that PowerScaler implements ParameterScaler
	var _ ParameterScaler = &PowerScaler{}
}
