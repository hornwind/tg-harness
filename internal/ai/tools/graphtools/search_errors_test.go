package graphtools

import (
	"errors"
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
)

func TestReadToolErrorDetailBounded(t *testing.T) {
	const chat = int64(5)
	// One reader scripts all three seams (fakeReader implements
	// NodeSearcher, FactSearcher, and EpisodeLister); build one per case
	// because the error is fixed at construction.
	newTools := func(err error) []struct {
		op   string
		tool Tool
	} {
		reader := &fakeReader{err: err}
		return []struct {
			op   string
			tool Tool
		}{
			{"search_nodes", NewSearchNodesTool(&fakeLifecycle{}, reader, testLimits())},
			{"search_memory_facts", NewSearchMemoryFactsTool(&fakeLifecycle{}, reader, testLimits())},
			{"get_episodes", NewGetEpisodesTool(&fakeLifecycle{}, reader, testLimits())},
		}
	}
	inputs := map[string]string{
		"search_nodes":        `{"query":"q"}`,
		"search_memory_facts": `{"query":"q"}`,
		"get_episodes":        `{}`,
	}

	cases := []struct {
		name      string
		detail    string
		forbidden string // a raw run that must NOT survive into the returned error
	}{
		// 600 ASCII bytes: sanitized to 498 bytes plus the marker.
		{name: "long ascii detail", detail: strings.Repeat("e", 600), forbidden: strings.Repeat("e", 513)},
		// Invalid lead bytes plus two-byte runes past the cap: output must
		// stay valid UTF-8 with whole runes only.
		{name: "invalid utf8 and multibyte detail", detail: fmt.Sprintf("\xff\xfe%s", strings.Repeat("é", 400)), forbidden: "\xff\xfe"},
		// Short valid detail passes through unchanged, without a marker;
		// nothing was clipped, so no raw run is forbidden (empty skips).
		{name: "short detail unchanged", detail: strings.Repeat("a", 100)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := mainScopeCtx(t, chat)
			want := memory.SanitizeErrorText(tc.detail)
			require.LessOrEqual(t, len(want), memory.MaxLoggedErrorBytes)
			require.True(t, utf8.ValidString(want))

			for _, entry := range newTools(errors.New(tc.detail)) {
				t.Run(entry.op, func(t *testing.T) {
					_, err := entry.tool.Call(ctx, inputs[entry.op])
					require.Error(t, err)
					got := err.Error()

					// The sanitized detail reaches the model verbatim and
					// the raw run does not.
					assert.Contains(t, got, want)
					if tc.forbidden != "" {
						assert.NotContains(t, got, tc.forbidden)
					}
					assert.True(t, utf8.ValidString(got),
						"operation name and guidance are ASCII literals, so the whole string inherits the detail's validity")
					// Operation name and plain-language outcome present.
					assert.Contains(t, got, entry.op)
					assert.Contains(t, got, "retry shortly")
					// Loose whole-string ceiling: bounded detail plus at
					// most ~121 bytes of static wording.
					assert.LessOrEqual(t, len(got), memory.MaxLoggedErrorBytes+256)
				})
			}
		})
	}

	t.Run("truncation marker present only when clipping happened", func(t *testing.T) {
		ctx := mainScopeCtx(t, chat)
		clipped := newTools(errors.New(strings.Repeat("e", 600)))
		_, err := clipped[0].tool.Call(ctx, inputs[clipped[0].op])
		require.Error(t, err)
		assert.Contains(t, err.Error(), "...[truncated]")

		whole := newTools(errors.New(strings.Repeat("a", 100)))
		_, err = whole[0].tool.Call(ctx, inputs[whole[0].op])
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "...[truncated]")
	})
}
