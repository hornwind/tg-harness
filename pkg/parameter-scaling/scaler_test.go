package parameterscaling

import (
	"math"
	"testing"
)

func TestRatio(t *testing.T) {
	epsilon := 1e-10

	tests := []struct {
		name  string
		part  int
		total int
		want  float64
	}{
		// Normal ratio calculation
		{"normal ratio 50/100", 50, 100, 0.5},
		{"normal ratio 1/4", 1, 4, 0.25},
		{"normal ratio 3/4", 3, 4, 0.75},

		// Zero total (division safety)
		{"zero total returns 0", 50, 0, 0.0},
		{"negative total returns 0", 50, -10, 0.0},

		// Part > total (clamping to 1.0)
		{"part exceeds total clamped to 1", 150, 100, 1.0},
		{"part double total clamped to 1", 200, 100, 1.0},

		// Negative values (clamping to 0.0)
		{"negative part returns 0", -50, 100, 0.0},
		{"both negative returns 0", -50, -100, 0.0},

		// Zero part (returns 0.0)
		{"zero part returns 0", 0, 100, 0.0},

		// Real-world scenarios
		{"token utilization 50k/128k", 50000, 128000, 50000.0 / 128000.0},
		{"token utilization 100k/128k", 100000, 128000, 100000.0 / 128000.0},
		{"full utilization", 128000, 128000, 1.0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := Ratio(tt.part, tt.total)
			if math.Abs(got-tt.want) > epsilon {
				t.Errorf("Ratio(%v, %v) = %v, want %v", tt.part, tt.total, got, tt.want)
			}
		})
	}
}

func TestRatio_BoundaryValues(t *testing.T) {
	// Test exact boundary conditions
	if Ratio(0, 100) != 0.0 {
		t.Error("Ratio(0, 100) should be exactly 0.0")
	}
	if Ratio(100, 100) != 1.0 {
		t.Error("Ratio(100, 100) should be exactly 1.0")
	}
}
