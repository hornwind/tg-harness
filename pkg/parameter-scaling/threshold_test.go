package parameterscaling

import (
	"math"
	"testing"
)

func TestThresholdScaler_Scale(t *testing.T) {
	epsilon := 1e-10

	// Default scaler: 60% low, 90% high
	scaler := &ThresholdScaler{LowThreshold: 0.60, HighThreshold: 0.90}

	tests := []struct {
		name        string
		scaler      *ThresholdScaler
		startVal    float64
		endVal      float64
		utilization float64
		want        float64
	}{
		// Below LowThreshold
		{"below low threshold: 30%", scaler, 1.0, 0.5, 0.30, 1.0},
		{"below low threshold: 50%", scaler, 1.0, 0.5, 0.50, 1.0},
		{"just below low threshold: 59.9%", scaler, 1.0, 0.5, 0.599, 1.0},

		// At/above HighThreshold
		{"at high threshold: 90%", scaler, 1.0, 0.5, 0.90, 0.5},
		{"above high threshold: 95%", scaler, 1.0, 0.5, 0.95, 0.5},
		{"above high threshold: 100%", scaler, 1.0, 0.5, 1.0, 0.5},

		// Within threshold range (linear interpolation)
		{"at low threshold: 60%", scaler, 1.0, 0.5, 0.60, 1.0},
		{"mid-range: 75%", scaler, 1.0, 0.5, 0.75, 0.75},
		{"just before high: 89.9%", scaler, 1.0, 0.5, 0.899, 0.5016666666666667},

		// Clamping
		{"negative clamped to 0, below low", scaler, 1.0, 0.5, -0.5, 1.0},
		{"above 1 clamped to 1, above high", scaler, 1.0, 0.5, 1.5, 0.5},

		// Bidirectional (increasing)
		{"increasing: 75% from 0.0 to 1.5", scaler, 0.0, 1.5, 0.75, 0.75},

		// Bidirectional (decreasing) — extra cases
		{"decreasing: 70% from 2.0 to 0.5", scaler, 2.0, 0.5, 0.70, 2.0 + (0.5-2.0)*((0.70-0.60)/(0.90-0.60))},
		{"decreasing: 80% from 2.0 to 0.5", scaler, 2.0, 0.5, 0.80, 2.0 + (0.5-2.0)*((0.80-0.60)/(0.90-0.60))},

		// Edge case: same start and end
		{"same start and end", scaler, 0.7, 0.7, 0.75, 0.7},

		// Zero-value struct (LowThreshold=0, HighThreshold=0 → step function at 0)
		{"zero-value struct at 0%", &ThresholdScaler{}, 1.0, 2.0, 0.0, 2.0},
		{"zero-value struct at 50%", &ThresholdScaler{}, 1.0, 2.0, 0.5, 2.0},

		// Equal thresholds — step function
		{"equal thresholds below", &ThresholdScaler{LowThreshold: 0.5, HighThreshold: 0.5}, 1.0, 2.0, 0.3, 1.0},
		{"equal thresholds at", &ThresholdScaler{LowThreshold: 0.5, HighThreshold: 0.5}, 1.0, 2.0, 0.5, 2.0},
		{"equal thresholds above", &ThresholdScaler{LowThreshold: 0.5, HighThreshold: 0.5}, 1.0, 2.0, 0.8, 2.0},

		// Inverted thresholds — step function at LowThreshold
		{"inverted thresholds below", &ThresholdScaler{LowThreshold: 0.8, HighThreshold: 0.3}, 1.0, 2.0, 0.5, 1.0},
		{"inverted thresholds at low", &ThresholdScaler{LowThreshold: 0.8, HighThreshold: 0.3}, 1.0, 2.0, 0.8, 2.0},

		// NaN utilization → clamped to 0 → below any threshold → startVal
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

func TestThresholdScaler_CustomThresholds(t *testing.T) {
	epsilon := 1e-10

	// Custom thresholds: 40% low, 80% high
	scaler := &ThresholdScaler{LowThreshold: 0.40, HighThreshold: 0.80}

	tests := []struct {
		name        string
		startVal    float64
		endVal      float64
		utilization float64
		want        float64
	}{
		{"below low: 20%", 1.0, 0.5, 0.20, 1.0},
		{"at low: 40%", 1.0, 0.5, 0.40, 1.0},
		{"mid-range: 60%", 1.0, 0.5, 0.60, 0.75},
		{"at high: 80%", 1.0, 0.5, 0.80, 0.5},
		{"above high: 90%", 1.0, 0.5, 0.90, 0.5},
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

func TestNewThresholdScaler(t *testing.T) {
	s, err := NewThresholdScaler(0.3, 0.8)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if s.LowThreshold != 0.3 || s.HighThreshold != 0.8 {
		t.Fatal("wrong fields")
	}

	_, err = NewThresholdScaler(0.8, 0.3)
	if err == nil {
		t.Fatal("expected error for low >= high")
	}
	_, err = NewThresholdScaler(-0.1, 0.5)
	if err == nil {
		t.Fatal("expected error for low < 0")
	}
	_, err = NewThresholdScaler(0.3, 1.1)
	if err == nil {
		t.Fatal("expected error for high > 1")
	}
}

func TestThresholdScaler_InterfaceCompliance(t *testing.T) {
	// Compile-time check that ThresholdScaler implements ParameterScaler
	var _ ParameterScaler = &ThresholdScaler{}
}
