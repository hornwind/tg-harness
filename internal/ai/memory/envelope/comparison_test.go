package envelope

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestFactComparisonBudgetPreservesFacts(t *testing.T) {
	facts := []FactResult{{UUID: "one", Text: "Member likes tea"}, {UUID: "two", Text: "Member likes coffee"}}
	plain := FactEnvelope{Results: facts, CandidateLimit: 2}
	plainBytes, err := json.Marshal(plain)
	require.NoError(t, err)
	env := plain
	env.ComparisonPairs = []FactComparison{{FactUUIDs: [2]string{"one", "two"}, TemporalOverlap: "unknown"}}
	encoded, err := EncodeUnderBudget(&env, len(plainBytes)+1)
	require.NoError(t, err)
	require.Len(t, env.Results, 2)
	require.Empty(t, env.ComparisonPairs)
	require.NotContains(t, string(encoded), "comparison_pairs")
	require.True(t, env.Truncated)
	_, err = EncodeUnderBudget(&env, len(plainBytes)-20)
	require.NoError(t, err)
	require.Empty(t, env.ComparisonPairs)
}
