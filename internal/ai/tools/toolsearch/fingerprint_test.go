package toolsearch

import (
	"encoding/json"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSourceFingerprintStableAcrossMapIterationOrder(t *testing.T) {
	topKeys := []string{"type", "properties", "additionalProperties"}
	innerKeys := []string{"path", "glob", "contents"}

	want, err := SourceFingerprint("mcp_fs_search", "Search files by pattern", map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"properties": map[string]any{
			"path":     map[string]any{"type": "string"},
			"glob":     map[string]any{"type": "boolean"},
			"contents": map[string]any{"type": "number"},
		},
	})
	require.NoError(t, err)

	for i := range 20 {
		inner := make(map[string]any, len(innerKeys))
		for offset := range innerKeys {
			key := innerKeys[(i+offset)%len(innerKeys)]
			inner[key] = map[string]any{"type": keyType(key)}
		}
		// Rotate insertion order at both nesting levels; json.Marshal
		// sorts keys, so every permutation must yield the same hash.
		params := make(map[string]any, len(topKeys))
		for offset := range topKeys {
			key := topKeys[(i+offset)%len(topKeys)]
			switch key {
			case "properties":
				params[key] = inner
			case "additionalProperties":
				params[key] = false
			default:
				params[key] = "object"
			}
		}
		got, err := SourceFingerprint("mcp_fs_search", "Search files by pattern", params)
		require.NoError(t, err)
		assert.Equal(t, want, got, "repetition %d", i)
	}
}

// keyType gives each inner property a distinct value so a permuted build
// cannot accidentally collide through identical values.
func keyType(key string) string {
	switch key {
	case "path":
		return "string"
	case "glob":
		return "boolean"
	default:
		return "number"
	}
}

func TestSourceFingerprintChangesOnEachField(t *testing.T) {
	baseParams := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"path": map[string]any{"type": "string"},
		},
	}
	base, err := SourceFingerprint("search_files", "Search files by name", baseParams)
	require.NoError(t, err)

	renamed, err := SourceFingerprint("find_files", "Search files by name", baseParams)
	require.NoError(t, err)
	assert.NotEqual(t, base, renamed, "changing only the name must change the hash")

	redescribed, err := SourceFingerprint("search_files", "Search files by name pattern", baseParams)
	require.NoError(t, err)
	assert.NotEqual(t, base, redescribed, "changing only the description must change the hash")

	reschemedParams := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"path": map[string]any{"type": "string"},
			"glob": map[string]any{"type": "boolean"},
		},
	}
	reschemed, err := SourceFingerprint("search_files", "Search files by name", reschemedParams)
	require.NoError(t, err)
	assert.NotEqual(t, base, reschemed, "changing only the schema must change the hash")

	// The three variants differ pairwise: each field contributes
	// independently.
	assert.NotEqual(t, renamed, redescribed)
	assert.NotEqual(t, renamed, reschemed)
	assert.NotEqual(t, redescribed, reschemed)
}

func TestSourceFingerprintIgnoresFormattingOfSameContent(t *testing.T) {
	compact := `{"properties":{"query":{"type":"string"},"limit":{"type":"integer"}},"required":["query"],"type":"object"}`
	reformatted := `{
	  "type": "object",
	  "required": ["query"],
	  "properties": {
	    "limit": {"type": "integer"},
	    "query": {"type": "string"}
	  }
	}`

	var fromCompact, fromReformatted map[string]any
	require.NoError(t, json.Unmarshal([]byte(compact), &fromCompact))
	require.NoError(t, json.Unmarshal([]byte(reformatted), &fromReformatted))

	fingerprint, err := SourceFingerprint("search", "desc", fromCompact)
	require.NoError(t, err)
	reformattedHash, err := SourceFingerprint("search", "desc", fromReformatted)
	require.NoError(t, err)
	assert.Equal(t, fingerprint, reformattedHash)

	// A hand-built map with the same logical content matches too.
	handBuilt := map[string]any{
		"type":     "object",
		"required": []any{"query"},
		"properties": map[string]any{
			"query": map[string]any{"type": "string"},
			"limit": map[string]any{"type": "integer"},
		},
	}
	handBuiltHash, err := SourceFingerprint("search", "desc", handBuilt)
	require.NoError(t, err)
	assert.Equal(t, fingerprint, handBuiltHash)
}

func TestSourceFingerprintNonSerializableParametersError(t *testing.T) {
	got, err := SourceFingerprint("mcp_bad_nan", "Carries a NaN default.", map[string]any{
		"type": "object",
		"properties": map[string]any{
			"bad": math.NaN(),
		},
	})

	assert.Empty(t, got)
	require.Error(t, err)
	// The message must name the tool: it is the only recovery guidance the
	// operator-facing warning carries.
	assert.Contains(t, err.Error(), "mcp_bad_nan")
	var unsupported *json.UnsupportedValueError
	assert.ErrorAs(t, err, &unsupported, "the encoder error must stay wrapped for diagnostics")
}
