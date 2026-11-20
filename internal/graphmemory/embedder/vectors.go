package embedder

import (
	"fmt"
	"math"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// Truncate returns the first dim floats of vec. Longer input is valid;
// shorter input passes through unchanged and is an error condition
// detected by Check, not here.
func Truncate(vec []float32, dim int) []float32 {
	if dim <= 0 || len(vec) <= dim {
		return vec
	}
	return vec[:dim]
}

// Check validates a vector that will be stored or used as a query:
// exact configured dimension and all-finite values. The returned error
// explains the violation (len got vs want, or the first non-finite
// index). purpose names the vector in the message, e.g. "stored vector".
func Check(vec []float32, dim int, purpose string) error {
	if len(vec) != dim {
		return grapherr.NewValidationError("vector-check", fmt.Sprintf("%s has the wrong dimension: got %d floats, want %d", purpose, len(vec), dim))
	}
	for i, v := range vec {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return grapherr.NewValidationError("vector-check", fmt.Sprintf("%s contains a non-finite value at index %d (%s); re-embed or replace the vector before storing or querying with it", purpose, i, describeFloat(v)))
		}
	}
	return nil
}

// CheckStored validates a vector about to be written to the graph.
func CheckStored(vec []float32, dim int) error {
	return Check(vec, dim, "stored vector")
}

// CheckQuery validates a vector about to be used as a search query.
func CheckQuery(vec []float32, dim int) error {
	return Check(vec, dim, "query vector")
}

func describeFloat(v float32) string {
	switch {
	case math.IsNaN(float64(v)):
		return "NaN"
	case math.IsInf(float64(v), 1):
		return "+Inf"
	default:
		return "-Inf"
	}
}
