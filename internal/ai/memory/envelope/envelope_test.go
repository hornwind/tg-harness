package envelope

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"regexp"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestEncodeUnderBudgetFitsUnclipped(t *testing.T) {
	budget := 16 * 1024

	t.Run("node envelope", func(t *testing.T) {
		env := NodeEnvelope{Results: []NodeResult{{UUID: "n1", Name: "Ada", Type: "Entity", Summary: "a summary"}}}
		encoded, err := EncodeUnderBudget(&env, budget)
		require.NoError(t, err)
		want, err := json.Marshal(env)
		require.NoError(t, err)
		assert.Equal(t, want, encoded)
		assert.False(t, env.Truncated)
	})

	t.Run("fact envelope", func(t *testing.T) {
		env := FactEnvelope{
			Results: []FactResult{{
				UUID: "f1", Text: "ada likes belle",
				Source:   FactEndpoint{UUID: "uuid-a", Name: "node A"},
				Target:   FactEndpoint{UUID: "uuid-b", NameMissing: true},
				Episodes: []string{"ep-1", "ep-2"},
			}},
			CandidateLimit: 60,
			ScanLimited:    true,
		}
		encoded, err := EncodeUnderBudget(&env, budget)
		require.NoError(t, err)
		want, err := json.Marshal(env)
		require.NoError(t, err)
		assert.Equal(t, want, encoded)
		assert.False(t, env.Truncated)
	})

	t.Run("episode envelope", func(t *testing.T) {
		env := EpisodeEnvelope{Results: []EpisodeResult{{
			UUID: "ep-1", Name: "first", CreatedAt: "2026-11-02T12:00:00Z",
			SourceDescription: `{"kind":"message"}`,
		}}}
		encoded, err := EncodeUnderBudget(&env, budget)
		require.NoError(t, err)
		want, err := json.Marshal(env)
		require.NoError(t, err)
		assert.Equal(t, want, encoded)
		assert.False(t, env.Truncated)
	})
}

// uuidTokenPattern matches canonical UUIDs in encoded output; every match
// must be a member of the input UUID set, proving no UUID was cut midway.
var uuidTokenPattern = regexp.MustCompile(`[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}`)

func TestEncodeUnderBudgetClipsHostileEnvelope(t *testing.T) {
	hostile := strings.Repeat(`he said "hi" \ and left; line
	tab 🔐🎉 Ωμ𝔘𝔫 -- `, 700) // ~30 KiB of escaping-heavy multibyte text
	factUUID := "123e4567-e89b-12d3-a456-426614174001"
	sourceUUID := "123e4567-e89b-12d3-a456-426614174002"
	targetUUID := "123e4567-e89b-12d3-a456-426614174003"
	env := FactEnvelope{
		Results: []FactResult{{
			UUID:     factUUID,
			Text:     hostile,
			Source:   FactEndpoint{UUID: sourceUUID, Name: "source"},
			Target:   FactEndpoint{UUID: targetUUID, Name: "target"},
			Episodes: []string{"123e4567-e89b-12d3-a456-426614174004"},
			ValidAt:  "2026-01-01T00:00:00Z",
		}},
		CandidateLimit: 60,
	}

	encoded, err := EncodeUnderBudget(&env, 16*1024)
	require.NoError(t, err)
	assert.LessOrEqual(t, len(encoded), 16*1024)
	assert.True(t, json.Valid(encoded), "clipped output stays valid JSON")

	var decoded FactEnvelope
	require.NoError(t, json.Unmarshal(encoded, &decoded))
	assert.True(t, decoded.Truncated, "any clip sets the truncation flag")
	require.NotEmpty(t, decoded.Results)
	assert.Less(t, len(decoded.Results[0].Text), len(hostile), "the oversized text was actually clipped")

	inputUUIDs := map[string]bool{
		factUUID: true, sourceUUID: true, targetUUID: true,
		"123e4567-e89b-12d3-a456-426614174004": true,
	}
	for _, token := range uuidTokenPattern.FindAllString(string(encoded), -1) {
		assert.True(t, inputUUIDs[token], "output contains a partial or foreign UUID: %s", token)
	}
}

func TestEncodeUnderBudgetUTF8NeverSplitsRunes(t *testing.T) {
	// Deterministic sweep: multibyte-heavy payloads across a spread of
	// budgets, cycling the three envelope families.
	rng := rand.New(rand.NewPCG(7, 11))
	runes := []rune("あいうえお漢字🔐🎉Ωμ𝔘𝔫🙂家居élève")
	for i := range 300 {
		payload := make([]rune, 1+rng.IntN(400))
		for j := range payload {
			payload[j] = runes[rng.IntN(len(runes))]
		}
		original := string(payload)
		budget := 100 + rng.IntN(2048)

		var encoded []byte
		var err error
		switch i % 3 {
		case 0:
			env := &NodeEnvelope{Results: []NodeResult{{UUID: "n", Name: "name", Summary: original}}}
			encoded, err = EncodeUnderBudget(env, budget)
			if err == nil {
				var decoded NodeEnvelope
				require.NoError(t, json.Unmarshal(encoded, &decoded))
				if len(decoded.Results) > 0 {
					assert.True(t, strings.HasPrefix(original, decoded.Results[0].Summary),
						"trimmed summary must stay a prefix of the original")
				}
			}
		case 1:
			env := &FactEnvelope{Results: []FactResult{{UUID: "f", Text: original, Episodes: []string{"ep"}}}}
			encoded, err = EncodeUnderBudget(env, budget)
			if err == nil {
				var decoded FactEnvelope
				require.NoError(t, json.Unmarshal(encoded, &decoded))
				if len(decoded.Results) > 0 {
					assert.True(t, strings.HasPrefix(original, decoded.Results[0].Text),
						"trimmed fact text must stay a prefix of the original")
				}
			}
		case 2:
			env := &EpisodeEnvelope{Results: []EpisodeResult{{UUID: "e", Name: "name", SourceDescription: original}}}
			encoded, err = EncodeUnderBudget(env, budget)
			if err == nil {
				var decoded EpisodeEnvelope
				require.NoError(t, json.Unmarshal(encoded, &decoded))
				if len(decoded.Results) > 0 {
					assert.True(t, strings.HasPrefix(original, decoded.Results[0].SourceDescription),
						"trimmed source description must stay a prefix of the original")
				}
			}
		}
		require.NoError(t, err, "every swept budget exceeds the minimal envelope")
		assert.True(t, json.Valid(encoded))
		assert.True(t, utf8.ValidString(string(encoded)), "iteration %d split a rune", i)
		assert.LessOrEqual(t, len(encoded), budget, "iteration %d exceeded the budget", i)
	}
}

func TestEncodeUnderBudgetMinimalEnvelopeImpossible(t *testing.T) {
	env := NodeEnvelope{Results: []NodeResult{{
		UUID: "n", Name: strings.Repeat("n", 4096), Summary: strings.Repeat("s", 4096),
	}}}
	_, err := EncodeUnderBudget(&env, 10)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "graph_memory.search.result_budget_bytes")
	assert.Contains(t, err.Error(), "cannot hold even the minimal mandatory result envelope")
}

// TestMinBudgetBytes checks the read-side coverage of the budget floor.
// The exact nine-tool floor value, dominated by the mutation completion
// envelopes and pinned against hand-written JSON literals, is proven by
// the tool envelope tests.
func TestMinBudgetBytes(t *testing.T) {
	t.Run("floor covers every read envelope's empty encoding", func(t *testing.T) {
		for _, candidateLimit := range []int{6, 60, 600, math.MaxInt32 - 1} {
			assert.GreaterOrEqual(t, MinBudgetBytes(candidateLimit),
				emptyEncodedLen(&NodeEnvelope{Results: []NodeResult{}}),
				"candidate limit %d", candidateLimit)
			assert.GreaterOrEqual(t, MinBudgetBytes(candidateLimit),
				emptyEncodedLen(&FactEnvelope{Results: []FactResult{}, CandidateLimit: candidateLimit,
					EvaluatedAt: "9999-12-31T23:59:59.999999999Z", Basis: "server_time"}),
				"candidate limit %d", candidateLimit)
			assert.GreaterOrEqual(t, MinBudgetBytes(candidateLimit),
				emptyEncodedLen(&EpisodeEnvelope{Results: []EpisodeResult{}}),
				"candidate limit %d", candidateLimit)
		}
	})

	t.Run("empty fact envelope encodes results as an array, never null", func(t *testing.T) {
		encoded, err := json.Marshal(&FactEnvelope{Results: []FactResult{}, CandidateLimit: 60})
		require.NoError(t, err)
		assert.Contains(t, string(encoded), `"results":[]`)
		assert.NotContains(t, string(encoded), `"results":null`)
		assert.Len(t, encoded, 103)
	})

	t.Run("fact metadata working UUIDs never encode", func(t *testing.T) {
		encoded, err := json.Marshal(FactResult{UUID: "f", SourceUUID: "src", TargetUUID: "tgt"})
		require.NoError(t, err)
		assert.NotContains(t, string(encoded), "src")
		assert.NotContains(t, string(encoded), "tgt")
		assert.NotContains(t, string(encoded), "validity_status", "shared fact results omit status outside fact search")
	})

	t.Run("fact edge name is optional and backward compatible", func(t *testing.T) {
		encoded, err := json.Marshal(FactResult{UUID: "f"})
		require.NoError(t, err)
		assert.NotContains(t, string(encoded), "name", "an absent edge name must not encode")
		named, err := json.Marshal(FactResult{UUID: "f", Name: "KNOWS"})
		require.NoError(t, err)
		assert.Contains(t, string(named), `"name":"KNOWS"`)
	})
}
