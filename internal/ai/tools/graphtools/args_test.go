package graphtools

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/config"
)

// testLimits mirrors the configured defaults so byte-boundary rows pin
// the shipped caps, independent of config wiring.
func testLimits() config.GraphMemoryToolLimitsConfig {
	return config.GraphMemoryToolLimitsConfig{
		MaxRawArgsBytes:           64 * 1024,
		MaxNameBytes:              256,
		MaxTextBytes:              32 * 1024,
		MaxSourceDescriptionBytes: 2 * 1024,
		MaxQueryBytes:             2 * 1024,
	}
}

const canonicalUUID = "123e4567-e89b-12d3-a456-426614174000"

func TestParseAddMemoryArgs(t *testing.T) {
	limits := testLimits()
	nameAtCap := strings.Repeat("a", 256)
	multibyteOverCap := fmt.Sprintf("%s%s", strings.Repeat("a", 255), "ä") // 255 bytes plus a 2-byte rune = 257
	tests := []struct {
		name     string
		input    string
		limits   config.GraphMemoryToolLimitsConfig
		wantArgs addMemoryArgs
		wantOK   bool
		reasonIn string
	}{
		{
			name:     "valid with source description",
			input:    `{"name":"meeting","text":"met the smiths","source_description":"day 3"}`,
			limits:   limits,
			wantOK:   true,
			wantArgs: addMemoryArgs{name: "meeting", text: "met the smiths", sourceDescription: "day 3"},
		},
		{
			name:     "valid without source description stays absent",
			input:    `{"name":"meeting","text":"met the smiths"}`,
			limits:   limits,
			wantOK:   true,
			wantArgs: addMemoryArgs{name: "meeting", text: "met the smiths"},
		},
		{
			name:     "name at exactly the cap passes",
			input:    fmt.Sprintf(`{"name":%q,"text":"t"}`, nameAtCap),
			limits:   limits,
			wantOK:   true,
			wantArgs: addMemoryArgs{name: nameAtCap, text: "t"},
		},
		{
			name:     "name one byte over the cap rejects",
			input:    fmt.Sprintf(`{"name":%q,"text":"t"}`, strings.Repeat("a", 257)),
			limits:   limits,
			reasonIn: "name exceeds the 256-byte limit (got 257 bytes)",
		},
		{
			name:     "multibyte name over the cap rejects on bytes not runes",
			input:    fmt.Sprintf(`{"name":%q,"text":"t"}`, multibyteOverCap),
			limits:   limits,
			reasonIn: "name exceeds the 256-byte limit (got 257 bytes)",
		},
		{
			name:     "text at exactly the cap passes",
			input:    fmt.Sprintf(`{"name":"n","text":%q}`, strings.Repeat("t", 32*1024)),
			limits:   limits,
			wantOK:   true,
			wantArgs: addMemoryArgs{name: "n", text: strings.Repeat("t", 32*1024)},
		},
		{
			name:     "text one byte over the cap rejects",
			input:    fmt.Sprintf(`{"name":"n","text":%q}`, strings.Repeat("t", 32*1024+1)),
			limits:   limits,
			reasonIn: "text exceeds the 32768-byte limit (got 32769 bytes)",
		},
		{
			name:     "source description over the cap rejects",
			input:    fmt.Sprintf(`{"name":"n","text":"t","source_description":%q}`, strings.Repeat("s", 2049)),
			limits:   limits,
			reasonIn: "source_description exceeds the 2048-byte limit (got 2049 bytes)",
		},
		{name: "missing name", input: `{"text":"t"}`, limits: limits, reasonIn: "name is required"},
		{name: "null name", input: `{"name":null,"text":"t"}`, limits: limits, reasonIn: "name must be a string, not null"},
		{name: "blank name", input: `{"name":"   ","text":"t"}`, limits: limits, reasonIn: "name must not be blank"},
		{name: "non-string name", input: `{"name":7,"text":"t"}`, limits: limits, reasonIn: "name must be a string"},
		{name: "missing text", input: `{"name":"n"}`, limits: limits, reasonIn: "text is required"},
		{name: "null text", input: `{"name":"n","text":null}`, limits: limits, reasonIn: "text must be a string, not null"},
		{name: "blank text", input: `{"name":"n","text":"  "}`, limits: limits, reasonIn: "text must not be blank"},
		{
			name:     "null source description rejects even though optional",
			input:    `{"name":"n","text":"t","source_description":null}`,
			limits:   limits,
			reasonIn: "source_description must be a string, not null",
		},
		{
			name:     "unknown key lists the allowed set",
			input:    `{"name":"n","text":"t","actor":"x"}`,
			limits:   limits,
			reasonIn: `unknown argument "actor"; allowed arguments are name, text, source_description, and reference_time`,
		},
		{name: "array json rejects", input: `[1,2]`, limits: limits, reasonIn: "exactly one valid JSON object"},
		{name: "scalar json rejects", input: `"nope"`, limits: limits, reasonIn: "exactly one valid JSON object"},
		{name: "trailing json rejects", input: `{"name":"n","text":"t"} {"x":1}`, limits: limits, reasonIn: "exactly one valid JSON object"},
		{name: "empty input rejects", input: ``, limits: limits, reasonIn: "exactly one valid JSON object"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			args, reason := parseAddMemoryArgs(tt.input, tt.limits)
			if tt.wantOK {
				require.Empty(t, reason)
				assert.Equal(t, tt.wantArgs, args)
				return
			}
			assert.NotEmpty(t, reason)
			assert.Contains(t, reason, tt.reasonIn)
		})
	}
}

func TestParseSearchArgs(t *testing.T) {
	limits := testLimits()
	tests := []struct {
		name     string
		input    string
		limits   config.GraphMemoryToolLimitsConfig
		wantArgs searchArgs
		wantOK   bool
		reasonIn string
	}{
		{
			name:     "valid query",
			input:    `{"query":"who is the blacksmith"}`,
			limits:   limits,
			wantOK:   true,
			wantArgs: searchArgs{query: "who is the blacksmith"},
		},
		{
			name:     "query at exactly the cap passes",
			input:    fmt.Sprintf(`{"query":%q}`, strings.Repeat("q", 2048)),
			limits:   limits,
			wantOK:   true,
			wantArgs: searchArgs{query: strings.Repeat("q", 2048)},
		},
		{
			name:     "query one byte over the cap rejects",
			input:    fmt.Sprintf(`{"query":%q}`, strings.Repeat("q", 2049)),
			limits:   limits,
			reasonIn: "query exceeds the 2048-byte limit (got 2049 bytes)",
		},
		{name: "missing query", input: `{}`, limits: limits, reasonIn: "query is required"},
		{name: "null query", input: `{"query":null}`, limits: limits, reasonIn: "query must be a string, not null"},
		{name: "blank query", input: `{"query":"   "}`, limits: limits, reasonIn: "query must not be blank"},
		{name: "non-string query", input: `{"query":3}`, limits: limits, reasonIn: "query must be a string"},
		{
			name:     "unknown key names the only allowed argument",
			input:    `{"query":"q","group":"123"}`,
			limits:   limits,
			reasonIn: `unknown argument "group"; the only allowed argument is query`,
		},
		{name: "non-object json rejects", input: `[]`, limits: limits, reasonIn: "exactly one valid JSON object"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			args, reason := parseSearchArgs(tt.input, tt.limits)
			if tt.wantOK {
				require.Empty(t, reason)
				assert.Equal(t, tt.wantArgs, args)
				return
			}
			assert.NotEmpty(t, reason)
			assert.Contains(t, reason, tt.reasonIn)
		})
	}
}

func TestParseEpisodesArgs(t *testing.T) {
	limits := testLimits()
	tests := []struct {
		name      string
		input     string
		wantLimit *int
		wantOK    bool
		reasonIn  string
	}{
		{name: "absent limit crosses as nil", input: `{}`, wantOK: true, wantLimit: nil},
		{name: "limit one crosses", input: `{"limit":1}`, wantOK: true, wantLimit: new(int(1))},
		{
			// The raw request crosses unclamped: the default and hard-cap
			// clamps belong to the shaping layer.
			name:      "large limit crosses unclamped",
			input:     `{"limit":999}`,
			wantOK:    true,
			wantLimit: new(int(999)),
		},
		{name: "zero limit rejects", input: `{"limit":0}`, reasonIn: "limit must be a positive integer"},
		{name: "negative limit rejects", input: `{"limit":-3}`, reasonIn: "limit must be a positive integer"},
		{name: "null limit rejects", input: `{"limit":null}`, reasonIn: "limit must be a positive integer, not null"},
		{name: "string limit rejects", input: `{"limit":"5"}`, reasonIn: "limit must be a positive integer"},
		{name: "fractional limit rejects", input: `{"limit":1.5}`, reasonIn: "limit must be a positive integer"},
		{name: "unknown key rejects", input: `{"limit":5,"offset":2}`, reasonIn: `unknown argument "offset"`},
		{name: "non-object json rejects", input: `5`, reasonIn: "exactly one valid JSON object"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			args, reason := parseEpisodesArgs(tt.input, limits)
			if tt.wantOK {
				require.Empty(t, reason)
				if tt.wantLimit == nil {
					assert.Nil(t, args.limit)
					return
				}
				require.NotNil(t, args.limit)
				assert.Equal(t, *tt.wantLimit, *args.limit)
				return
			}
			assert.NotEmpty(t, reason)
			assert.Contains(t, reason, tt.reasonIn)
		})
	}
}

func TestParseDeleteArgs(t *testing.T) {
	limits := testLimits()
	tests := []struct {
		name     string
		input    string
		wantUUID string
		wantOK   bool
		reasonIn string
	}{
		{name: "canonical uuid passes", input: fmt.Sprintf(`{"edge_uuid":%q}`, canonicalUUID), wantOK: true, wantUUID: canonicalUUID},
		{name: "missing edge uuid", input: `{}`, reasonIn: "edge_uuid is required"},
		{name: "null edge uuid", input: `{"edge_uuid":null}`, reasonIn: "edge_uuid must be a string, not null"},
		{name: "non-string edge uuid", input: `{"edge_uuid":12}`, reasonIn: "edge_uuid must be a string"},
		{name: "empty edge uuid", input: `{"edge_uuid":""}`, reasonIn: "is not a UUID"},
		{name: "non-uuid text rejects with canonical example", input: `{"edge_uuid":"not-a-uuid"}`, reasonIn: "pass the edge UUID in canonical form"},
		{name: "unknown key rejects", input: fmt.Sprintf(`{"edge_uuid":%q,"force":true}`, canonicalUUID), reasonIn: `unknown argument "force"`},
		{name: "non-object json rejects", input: `[]`, reasonIn: "exactly one valid JSON object"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			args, reason := parseDeleteArgs(tt.input, limits)
			if tt.wantOK {
				require.Empty(t, reason)
				assert.Equal(t, tt.wantUUID, args.edgeUUID.String())
				return
			}
			assert.NotEmpty(t, reason)
			assert.Contains(t, reason, tt.reasonIn)
		})
	}
}

// TestParseToolObjectRawCap pins the raw byte cap boundary: the cap runs
// before decode, so exactly-at-cap input proceeds to decoding.
func TestParseToolObjectRawCap(t *testing.T) {
	exact := `{"name":"aa","text":"b"}`
	small := testLimits()
	small.MaxRawArgsBytes = len(exact)

	raw, reason := parseToolObject(exact, small.MaxRawArgsBytes)
	assert.Empty(t, reason)
	assert.NotEmpty(t, raw)

	_, reason = parseToolObject(fmt.Sprintf("%s ", exact), small.MaxRawArgsBytes)
	assert.Contains(t, reason, fmt.Sprintf("arguments exceed the %d-byte raw JSON limit (got %d bytes)", small.MaxRawArgsBytes, len(exact)+1))
}
