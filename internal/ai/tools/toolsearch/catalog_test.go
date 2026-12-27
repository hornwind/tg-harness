package toolsearch

import (
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The expected escaped rendering of the fixture name, as ASCII literals so
// the expectation never depends on how the fixture file encoded the raw
// characters: backslash doubled, then each control as its escape text.
const (
	wantEscapedName     = `mcp_x_y\\\n\r\t\u0001`
	wantEscapedNameTail = `\u0001: a &amp;`
)

// The literal display escapes for the Unicode line separators, plus the
// raw runes they stand for.
const (
	ls2028  = "\\u2028"
	ls2029  = "\\u2029"
	lsRune  = "\u2028"
	lsRune2 = "\u2029"
)

// cand is one catalog fixture: a FINAL member with its resolved summary.
type cand struct {
	Name    string
	Summary string
}

// setWith builds a DeferredSet whose members carry exactly the given
// resolved summaries, bypassing finalization so escaping tests control the
// rendered values directly.
func setWith(t *testing.T, cands ...cand) *DeferredSet {
	t.Helper()
	final := make(map[string]struct{}, len(cands))
	metas := make([]ToolMeta, 0, len(cands))
	summaries := make(ResolvedSummaries, len(cands))
	for _, c := range cands {
		final[c.Name] = struct{}{}
		metas = append(metas, ToolMeta{Name: c.Name, Description: c.Summary, Parameters: simpleSchema})
		summaries[c.Name] = c.Summary
	}
	return &DeferredSet{final: final, snapshot: newSnapshot(metas), summaries: summaries}
}

// setWithFallback builds a set whose summary map deliberately lacks every
// member, forcing Summary onto the deterministic-extraction path.
func setWithFallback(t *testing.T, descriptions ...string) *DeferredSet {
	t.Helper()
	final := make(map[string]struct{}, len(descriptions))
	metas := make([]ToolMeta, 0, len(descriptions))
	for _, description := range descriptions {
		name := fmt.Sprintf("mcp_f_%d", len(metas))
		final[name] = struct{}{}
		metas = append(metas, ToolMeta{Name: name, Description: description, Parameters: simpleSchema})
	}
	return &DeferredSet{final: final, snapshot: newSnapshot(metas)}
}

// catalogEntryLines returns the rendered output's entry lines: the physical
// lines starting with "- ", which is what the one-line-per-entry invariant
// is asserted against.
func catalogEntryLines(out string) []string {
	var lines []string
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, "- ") {
			lines = append(lines, line)
		}
	}
	return lines
}

// TestCatalogGuardTextExact pins the rendered message layout against the
// canonical document: the guard parts are byte-equal to the tool-description
// fence and the entries sit alone between them.
func TestCatalogGuardTextExact(t *testing.T) {
	out := RenderCatalog(setWith(t, cand{Name: "mcp_a_b", Summary: "does things"}), requeststate.ScopeMain)
	require.NotEmpty(t, out)

	doc := docFence(t, "Catalog system message", "")
	require.Contains(t, doc, "ENTRIES\n")
	guard := strings.Replace(doc, "ENTRIES\n", "", 1)
	header := strings.TrimSuffix(guard, catalogGuardFooter)

	assert.True(t, strings.HasPrefix(out, header), "rendered output must open with the exact guard header")
	assert.True(t, strings.HasSuffix(out, catalogGuardFooter), "rendered output must end with the exact closing delimiter and nothing else")
	assert.Equal(t, fmt.Sprintf("%s- mcp_a_b: does things\n%s", header, catalogGuardFooter), out,
		"one entry renders as a single line between the guard parts")
}

// TestCatalogSortedEligibleOnly pins entry selection and ordering: only the
// scope-eligible members appear, sorted by exact registry name, one line per
// tool, no parameter names.
func TestCatalogSortedEligibleOnly(t *testing.T) {
	set := setWith(t,
		cand{Name: "zeta_x", Summary: "z"},
		cand{Name: "mcp_lightpanda_goto", Summary: "wiki-excluded surface"},
		cand{Name: "mcp_alpha", Summary: "a"},
	)

	out := RenderCatalog(set, requeststate.ScopeMain)
	lines := catalogEntryLines(out)
	require.Len(t, lines, 3)
	assert.Equal(t, "- mcp_alpha: a", lines[0])
	assert.Equal(t, "- mcp_lightpanda_goto: wiki-excluded surface", lines[1])
	assert.Equal(t, "- zeta_x: z", lines[2])

	// Wiki-scope eligibility drops the excluded name; the remaining lines
	// keep their exact-name order.
	wiki := catalogEntryLines(RenderCatalog(set, requeststate.ScopeWiki))
	assert.Equal(t, []string{"- mcp_alpha: a", "- zeta_x: z"}, wiki)
}

// TestCatalogEscaping pins the display-escaping contract: HTML five on
// summaries, single-line escapes on names, and the deterministic 120-cap
// applied before escaping.
func TestCatalogEscaping(t *testing.T) {
	t.Run("names and summaries render as single escaped lines", func(t *testing.T) {
		set := setWith(t,
			cand{Name: "mcp_x_y\\\n\r\t\x01", Summary: "a & <b> 'q' \"d\""},
		)
		out := RenderCatalog(set, requeststate.ScopeMain)
		assert.Contains(t, out, wantEscapedName)
		assert.Contains(t, out, "a &amp; &lt;b&gt; &#39;q&#39; &#34;d&#34;")
		for _, raw := range []string{"\r", "\t", "\x01"} {
			assert.NotContains(t, out, raw)
		}
		entryLines := 0
		for _, line := range strings.Split(out, "\n") { // keep intentional guard newlines
			if strings.HasPrefix(line, "- ") {
				entryLines++
				assert.Contains(t, line, wantEscapedNameTail)
				assert.Contains(t, line, "&#34;d&#34;")
			}
		}
		assert.Equal(t, 1, entryLines)
	})

	t.Run("line separators in names and summaries become literal escapes", func(t *testing.T) {
		name := fmt.Sprintf("mcp_ls_x%s%s", lsRune, lsRune2)
		summary := fmt.Sprintf("before%safter%s", lsRune, lsRune2)

		out := RenderCatalog(setWith(t, cand{Name: name, Summary: summary}), requeststate.ScopeMain)
		assert.Contains(t, out, fmt.Sprintf("mcp_ls_x%s%s: before%safter%s", ls2028, ls2029, ls2028, ls2029))
		assert.NotContains(t, out, lsRune)
		assert.NotContains(t, out, lsRune2)
		assert.Len(t, catalogEntryLines(out), 1, "a candidate with line separators still renders one physical entry line")
	})

	t.Run("deterministic fallback cap applies before escaping", func(t *testing.T) {
		// The ampersand sits inside the first 120 code points, so it must
		// survive the cap and then be escaped.
		early := fmt.Sprintf("early & value. %s", strings.Repeat("x", 200))
		// Everything interesting sits past the cap, so nothing of it may
		// render, not even a partially-escaped entity.
		late := fmt.Sprintf("%s& <tail>", strings.Repeat("y", 130))

		out := RenderCatalog(setWithFallback(t, early, late), requeststate.ScopeMain)
		lines := catalogEntryLines(out)
		require.Len(t, lines, 2)

		earlyLine := lines[0]
		assert.Contains(t, earlyLine, "early &amp; value.")
		assert.NotContains(t, earlyLine, " & ", "the surviving ampersand must be HTML-escaped, not raw")

		lateLine := lines[1]
		assert.NotContains(t, lateLine, "&", "a cap applied after escaping would leave a cut entity here")
		assert.NotContains(t, lateLine, "<tail>")
		assert.Equal(t, deterministicSummaryCap, strings.Count(lateLine, "y"),
			"exactly the first 120 code points render")
	})
}

// TestCatalogGeneratedSummaryVerbatimNoTruncation pins that a generated
// summary at the acceptance bound renders whole: no 120 cap, no re-cut.
func TestCatalogGeneratedSummaryVerbatimNoTruncation(t *testing.T) {
	generated := strings.Repeat("写", summaryMaxCodePoints)
	set := setWith(t, cand{Name: "mcp_gen_x", Summary: generated})

	out := RenderCatalog(set, requeststate.ScopeMain)
	lines := catalogEntryLines(out)
	require.Len(t, lines, 1)
	assert.Equal(t, summaryMaxCodePoints, strings.Count(lines[0], "写"),
		"every code point of the generated summary must be rendered")
	assert.Greater(t, utf8.RuneCountInString(lines[0]), deterministicSummaryCap,
		"a generated summary is never capped to the fallback bound")
}

// TestCatalogEmptySkipsMessage pins the no-message contract: a nil set, an
// empty FINAL, and a scope that excludes every member all render as the
// empty string, so no catalog message is ever emitted for them.
func TestCatalogEmptySkipsMessage(t *testing.T) {
	assert.Empty(t, RenderCatalog(nil, requeststate.ScopeMain))
	assert.Empty(t, RenderCatalog(setWith(t), requeststate.ScopeMain))
	assert.Empty(t, RenderCatalog(setWith(t, cand{Name: "mcp_lightpanda_goto", Summary: "x"}), requeststate.ScopeWiki))
}

// TestCatalogNativeShellScopeVisibility pins the native shell catalog rules:
// the names render on Main, disappear on Wiki and Summarization, remain
// deferrable (not protected), and stay eager unless explicitly configured as
// extra_deferred.
func TestCatalogNativeShellScopeVisibility(t *testing.T) {
	native := []string{"execute_command", "shell_info"}

	t.Run("eager by default", func(t *testing.T) {
		view := newFakeRegistryView(
			ftool("execute_command", "Run a shell command.", simpleSchema),
			ftool("shell_info", "Report shell runtime status.", simpleSchema),
			ftool("mcp_alpha", "Alpha fixture.", simpleSchema),
		)
		cfg := enabledCfg()
		set := Finalize(cfg, DeriveCandidates(view, cfg), ResolvedSummaries{}, nil)
		require.NotNil(t, set)
		assert.True(t, set.IsDeferred("mcp_alpha"))
		for _, name := range native {
			assert.False(t, set.IsDeferred(name), "%s must stay eager by default", name)
			assert.NotContains(t, set.Eligible(requeststate.ScopeMain), name)
		}
	})

	t.Run("extra_deferred exposes native shell tools with scope filtering", func(t *testing.T) {
		view := newFakeRegistryView(
			ftool("execute_command", "Run a shell command.", simpleSchema),
			ftool("shell_info", "Report shell runtime status.", simpleSchema),
			ftool("mcp_alpha", "Alpha fixture.", simpleSchema),
		)
		cfg := enabledCfg()
		cfg.ExtraDeferred = append([]string(nil), native...)
		set := Finalize(cfg, DeriveCandidates(view, cfg), ResolvedSummaries{}, nil)
		require.NotNil(t, set)
		for _, name := range native {
			require.True(t, set.IsDeferred(name))
			require.True(t, set.IsEligible(name, requeststate.ScopeMain))
			assert.False(t, set.IsEligible(name, requeststate.ScopeWiki))
			assert.False(t, set.IsEligible(name, requeststate.ScopeSummarization))
		}

		mainEntries := strings.Join(catalogEntryLines(RenderCatalog(set, requeststate.ScopeMain)), "\n")
		assert.Contains(t, mainEntries, "- execute_command: Run a shell command.")
		assert.Contains(t, mainEntries, "- shell_info: Report shell runtime status.")

		for _, scope := range []requeststate.ToolScope{requeststate.ScopeWiki, requeststate.ScopeSummarization} {
			out := RenderCatalog(set, scope)
			assert.Contains(t, out, "- mcp_alpha: Alpha fixture.")
			assert.NotContains(t, out, "- execute_command:")
			assert.NotContains(t, out, "- shell_info:")
		}
	})
}
