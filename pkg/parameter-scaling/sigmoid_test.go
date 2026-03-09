package parameterscaling

import (
	"math"
	"testing"
)

// sigmoidExpected computes the exact expected value for the normalized sigmoid formula.
func sigmoidExpected(steepness, midpoint, startVal, endVal, u float64) float64 {
	s0 := 1.0 / (1.0 + math.Exp(-steepness*(0-midpoint)))
	s1 := 1.0 / (1.0 + math.Exp(-steepness*(1-midpoint)))
	sig := 1.0 / (1.0 + math.Exp(-steepness*(u-midpoint)))
	norm := (sig - s0) / (s1 - s0)
	return startVal + (endVal-startVal)*norm
}

func TestSigmoidScaler_Scale(t *testing.T) {
	epsilon := 1e-9

	// Default scaler: steepness 12, midpoint 0.75
	defaultScaler := &SigmoidScaler{Steepness: 12.0, Midpoint: 0.75}
	zeroScaler := &SigmoidScaler{}

	tests := []struct {
		name        string
		scaler      *SigmoidScaler
		startVal    float64
		endVal      float64
		utilization float64
		want        float64
	}{
		// Boundary tests — normalized sigmoid returns exact boundaries
		{"at 0% utilization returns startVal", defaultScaler, 1.0, 0.5, 0.0, 1.0},
		{"at 100% utilization returns endVal", defaultScaler, 1.0, 0.5, 1.0, 0.5},

		// Below midpoint — stays close to startVal
		{"below midpoint: 20%", defaultScaler, 1.0, 0.5, 0.20, sigmoidExpected(12, 0.75, 1.0, 0.5, 0.20)},
		{"below midpoint: 50%", defaultScaler, 1.0, 0.5, 0.50, sigmoidExpected(12, 0.75, 1.0, 0.5, 0.50)},

		// At midpoint
		{"at midpoint: 75%", defaultScaler, 1.0, 0.5, 0.75, sigmoidExpected(12, 0.75, 1.0, 0.5, 0.75)},

		// Above midpoint — transitioning toward endVal
		{"above midpoint: 90%", defaultScaler, 1.0, 0.5, 0.90, sigmoidExpected(12, 0.75, 1.0, 0.5, 0.90)},

		// Clamping tests — clamped values hit exact boundaries
		{"negative utilization clamped", defaultScaler, 1.0, 0.5, -0.5, 1.0},
		{"utilization > 1 clamped", defaultScaler, 1.0, 0.5, 1.5, 0.5},

		// Bidirectional (increasing)
		{"increasing: at midpoint", defaultScaler, 0.0, 1.5, 0.75, sigmoidExpected(12, 0.75, 0.0, 1.5, 0.75)},

		// Bidirectional (decreasing) — extra cases
		{"decreasing: 25% from 1.0 to 0.5", defaultScaler, 1.0, 0.5, 0.25, sigmoidExpected(12, 0.75, 1.0, 0.5, 0.25)},
		{"decreasing: 60% from 1.0 to 0.5", defaultScaler, 1.0, 0.5, 0.60, sigmoidExpected(12, 0.75, 1.0, 0.5, 0.60)},

		// Edge case: same start and end
		{"same start and end", defaultScaler, 0.7, 0.7, 0.75, 0.7},

		// Zero-value struct (Steepness defaults to 1.0, Midpoint=0)
		{"zero-value struct at 0%", zeroScaler, 1.0, 2.0, 0.0, 1.0},
		{"zero-value struct at 50%", zeroScaler, 1.0, 2.0, 0.5, sigmoidExpected(1.0, 0.0, 1.0, 2.0, 0.5)},
		{"zero-value struct at 100%", zeroScaler, 1.0, 2.0, 1.0, 2.0},

		// NaN utilization → clamped to 0 → startVal
		{"NaN utilization", defaultScaler, 1.0, 2.0, math.NaN(), 1.0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.scaler.Scale(tt.startVal, tt.endVal, tt.utilization)
			if math.Abs(got-tt.want) > epsilon {
				t.Errorf("Scale(%v, %v, %v) = %v, want %v (tolerance %v)",
					tt.startVal, tt.endVal, tt.utilization, got, tt.want, epsilon)
			}
		})
	}
}

func TestSigmoidScaler_VariousSteepness(t *testing.T) {
	epsilon := 1e-9

	tests := []struct {
		name        string
		steepness   float64
		midpoint    float64
		utilization float64
		startVal    float64
		endVal      float64
		want        float64
	}{
		// Low steepness - gentler transition
		{"low steepness: 8 at midpoint", 8.0, 0.75, 0.75, 1.0, 0.5,
			sigmoidExpected(8.0, 0.75, 1.0, 0.5, 0.75)},

		// High steepness - sharper transition
		{"high steepness: 20 at midpoint", 20.0, 0.75, 0.75, 1.0, 0.5,
			sigmoidExpected(20.0, 0.75, 1.0, 0.5, 0.75)},

		// Different midpoint
		{"midpoint 0.80 at 80%", 12.0, 0.80, 0.80, 1.0, 0.5,
			sigmoidExpected(12.0, 0.80, 1.0, 0.5, 0.80)},
		{"midpoint 0.80 at 70%", 12.0, 0.80, 0.70, 1.0, 0.5,
			sigmoidExpected(12.0, 0.80, 1.0, 0.5, 0.70)},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			scaler := &SigmoidScaler{Steepness: tt.steepness, Midpoint: tt.midpoint}
			got := scaler.Scale(tt.startVal, tt.endVal, tt.utilization)
			if math.Abs(got-tt.want) > epsilon {
				t.Errorf("Scale(%v, %v, %v) = %v, want %v (tolerance %v)",
					tt.startVal, tt.endVal, tt.utilization, got, tt.want, epsilon)
			}
		})
	}
}

func TestNewSigmoidScaler(t *testing.T) {
	s, err := NewSigmoidScaler(12.0, 0.75)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if s.Steepness != 12.0 || s.Midpoint != 0.75 {
		t.Fatal("wrong fields")
	}

	_, err = NewSigmoidScaler(0, 0.5)
	if err == nil {
		t.Fatal("expected error for zero steepness")
	}
	_, err = NewSigmoidScaler(12.0, -0.1)
	if err == nil {
		t.Fatal("expected error for midpoint < 0")
	}
	_, err = NewSigmoidScaler(12.0, 1.1)
	if err == nil {
		t.Fatal("expected error for midpoint > 1")
	}
}

func TestSigmoidScaler_InterfaceCompliance(t *testing.T) {
	// Compile-time check that SigmoidScaler implements ParameterScaler
	var _ ParameterScaler = &SigmoidScaler{}
}
