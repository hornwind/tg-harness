package dreaming

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestConsolidatorPromptCarriesDedupContractAndSentinelLiteral(t *testing.T) {
	def := loadDefinition(t, consolidatorAgentName)

	assert.Equal(t, consolidatorAgentName, def.Name, "the definition name is the name the run loads")
	assert.NotEmpty(t, def.Description)

	// The template block carries exactly the seven labeled fields, in order.
	var fields []string
	for line := range strings.SplitSeq(def.Content, "\n") {
		if label, _, found := strings.Cut(line, ": <"); found {
			fields = append(fields, label)
		}
	}
	assert.Equal(t, []string{"text", "author", "time", "qualifiers", "position", "sources", "markers"}, fields)

	for _, rule := range []string{
		"Merge ONLY genuinely identical facts",
		"Do not merge paraphrases that change the meaning",
		"Mentions with different authors or with different time references are not genuinely identical",
		"Do NOT resolve contradictions",
		"carry BOTH statements",
		"Drop nothing",
		"Never infer an author",
		"`unresolved` when the source gives no time",
	} {
		assert.Contains(t, def.Content, rule)
	}
	assert.Contains(t, def.Content, consolidatorSentinel, "the prompt states the exact sentinel literal")
}

func TestGraphPromptCarriesPolicyWording(t *testing.T) {
	def := loadDefinition(t, graphAgentName)
	assert.Equal(t, graphAgentName, def.Name, "the definition name is the name the run loads")
	assert.NotEmpty(t, def.Description)

	cases := []struct {
		element string
		phrases []string
	}{
		{"autonomy", []string{"without asking for confirmation"}},
		{"only the listed tools exist in this pass", []string{
			"The tools in your tool list are the only ones that exist in this pass",
			"is not available here and must not be called",
		}},
		{"pre-check before additions", []string{"Pre-check first", "Add only what the graph is missing"}},
		{"own earlier additions are checked too", []string{"also check the additions you have already made in this run"}},
		{"unknown-outcome additions are not added again", []string{"whose outcome was unknown: its recorded UUID may already be durable"}},
		{"additions limited to supported facts", []string{"Add only facts that the statements support"}},
		{"single-fact statements", []string{"one clean single-fact statement"}},
		{"author in text and source_description", []string{"the author lives in `text` and in `source_description`"}},
		{"time reference in text and source_description", []string{
			"`text` carries the fact together with its author, its time reference",
			"`source_description` repeats the provenance: the author, the qualifiers, the time reference",
		}},
		{"no actor field", []string{"no actor or author field"}},
		{"reference_time only where established", []string{"Set `reference_time` only when the statements establish a time"}},
		{"caps", []string{
			"`name` at most 256",
			"`text` at most 32768 (32KiB)",
			"`source_description` at most 2048 (2KiB)",
			"at most 65536 bytes (64KiB)",
		}},
		{"closure only on supported cessation", []string{"Close a fact only when the statements explicitly support that it ceased or was succeeded"}},
		{"cessation date in the fact text", []string{"in the `text` itself"}},
		{"reference_time alone does not close", []string{"`reference_time` alone does not close a fact"}},
		{"future date clamp", []string{"clamp a cessation date that lies in the future to the reference time"}},
		{"unparseable date skipped", []string{"A date that cannot be parsed is skipped, and the fact keeps its previous validity bounds"}},
		{"no date defers the closure", []string{"defer the closure"}},
		{"run time is never an event time", []string{"Never substitute the run time"}},
		{"erroneous-fact deletion", []string{
			"erroneous from the start",
			"A contradiction, an absence, or a newer state of affairs is not enough",
			"Never re-add a claim established to be erroneous from the start",
			"The historical record of who made that claim can still be valid",
		}},
		{"nickname branch: unique match", []string{"Exactly one node has that exact name"}},
		{"nickname branch: no match", []string{"No node has that exact name", "Claim nothing about it resembling or being any other existing node"}},
		{"nickname branch: ambiguous", []string{"Two or more nodes have that exact name"}},
		{"nickname branch: display name only", []string{"display name only and no nickname"}},
		{"no fuzzy matching", []string{"Never match people fuzzily", "never match a person across chats"}},
		{"nickname rules cover people only", []string{"These rules apply to people only"}},
		{"episode deletion preserves retained support", []string{
			"Use `delete_episode` only for a clearly erroneous or redundant episode as a whole",
			"Confirm that useful material has equivalent retained support before deleting a redundant episode",
			"Pending writes and partial results cannot establish that support",
		}},
		{"node deletion respects support refusals", []string{
			"may use `delete_entity_node` when offered",
			"Delete only a clearly erroneous or redundant node",
			"Respect connected-fact and episode-support refusals",
		}},
		{"triplet additions require supported endpoints", []string{
			"Use `add_triplet` for a clearly missing, supported relationship with unambiguous endpoints",
			"Supply verified endpoint UUIDs where known",
			"Use only one addition tool for the same fact",
		}},
		{"no merge", []string{"do not merge nodes"}},
		{"sequentialthinking available", []string{"`sequentialthinking` is available"}},
		{"retry counts, both of them", []string{"at most 1 initial attempt plus 2 repeats", "3 attempts in total"}},
		{"delete unknown: one idempotent retry", []string{"Retry the same UUID exactly once", "`deleted: 0` confirms"}},
		{"add unknown: no blind retry", []string{"Do NOT retry it"}},
		{"skips are normal", []string{"Skip unsupported or ambiguous changes with a reason"}},
		{"dateless additions differ from cessation", []string{
			"Ordinary additions can have unknown dates",
			"If the date is missing or unusable, defer the closure",
			"report `dateless cessation` or `unparseable cessation date`",
		}},
		{"failures are never skips", []string{"A technical failure is never a skip"}},
		{"outcome summary", []string{
			"OUTCOME SUMMARY", "added:", "closed:", "deleted:", "skipped:",
			"skip reasons:", "failed operations:", "unknown outcomes:",
		}},
		{"each accepted addition is counted once", []string{"an addition under `added` and a closure under `closed`"}},
	}
	for _, tc := range cases {
		t.Run(tc.element, func(t *testing.T) {
			for _, phrase := range tc.phrases {
				assert.Contains(t, def.Content, phrase)
			}
		})
	}
	// A contradiction, an absence, or a newer state of affairs must never read
	// as grounds for a closure: the definition reserves closures for explicit
	// cessation support.
	assert.NotContains(t, def.Content, "additions or closures")
}

func TestSentinelCheckMissingFailsTask(t *testing.T) {
	t.Run("the checker rejects unfinished output", func(t *testing.T) {
		for _, tc := range []struct{ name, output string }{
			{"empty output", ""},
			{"statements only", "text: a\nauthor: unknown\n"},
			{"a misspelled sentinel", "text: a\n=== END CONSOLIDATED STATEMENT ==="},
			{"text after the sentinel", fmt.Sprintf("text: a\n%s\nmore text\n", consolidatorSentinel)},
		} {
			t.Run(tc.name, func(t *testing.T) {
				require.ErrorIs(t, verifyConsolidated(tc.output), errMissingSentinel)
			})
		}
	})

	t.Run("the checker accepts finished output", func(t *testing.T) {
		for _, tc := range []struct{ name, output string }{
			{"sentinel as the last line", fmt.Sprintf("text: a\n%s", consolidatorSentinel)},
			{"trailing whitespace", fmt.Sprintf("text: a\n%s\n\t  ", consolidatorSentinel)},
			{"other line breaks", fmt.Sprintf("text: a\r\n%s\r\n", consolidatorSentinel)},
		} {
			t.Run(tc.name, func(t *testing.T) {
				require.NoError(t, verifyConsolidated(tc.output))
			})
		}
	})

	t.Run("the pass fails the run", func(t *testing.T) {
		rig, pool, src := newFakePoolRig(t, newBaseExecutor(t))
		done := runPassAsync(func() error {
			_, err := rig.coord.runConsolidator(t.Context(), rig.run, passLog(rig.coord), src, nil)
			return err
		})
		pool.awaitSubmission(t).OnComplete(textResult("text: a\nauthor: unknown"))

		require.ErrorIs(t, awaitPass(t, done), errMissingSentinel, "output without the sentinel is a task failure")
		rig.coord.guard.finish(rig.run)
		assert.False(t, guardHeldFor(rig.coord), "the observed task releases the ownership")
	})
}

func TestSentinelLiteralPromptCheckerAgreement(t *testing.T) {
	def := loadDefinition(t, consolidatorAgentName)

	// The prompt states the sentinel once, as a line of its own.
	var stated []string
	for line := range strings.SplitSeq(def.Content, "\n") {
		if strings.Contains(line, "END CONSOLIDATED") {
			stated = append(stated, line)
		}
	}
	require.Len(t, stated, 1, "the prompt must state the sentinel exactly once, on its own line")
	assert.Equal(t, consolidatorSentinel, stated[0], "the prompt line and the checker constant are the same bytes")

	// Output ending with the line taken from the prompt is what the checker
	// accepts.
	require.NoError(t, verifyConsolidated(fmt.Sprintf("text: a\n%s", stated[0])))
}

func TestHandoffEmbedsVerbatimUntrustedEnvelope(t *testing.T) {
	output := fmt.Sprintf("text: a\n\n  \ntext: b\n%s\n\t ", consolidatorSentinel)
	input := graphInput(output)

	const (
		openTag  = `<untrusted_data source="dreaming-consolidator">`
		closeTag = `</untrusted_data>`
	)
	openAt := strings.Index(input, openTag)
	bodyAt := strings.Index(input, output)
	closeAt := strings.Index(input, closeTag)
	require.NotEqual(t, -1, openAt, "the envelope is marked and names its source")
	require.NotEqual(t, -1, bodyAt, "the output is embedded verbatim, untrimmed")
	require.NotEqual(t, -1, closeAt)
	assert.Less(t, openAt, bodyAt, "the envelope opens before the output")
	assert.Equal(t, bodyAt+len(output)+len("\n"), closeAt, "nothing but the line break separates the output from the closing tag")
	assert.True(t, strings.HasSuffix(input, graphTaskPrompt), "the instruction follows the envelope")
	assert.NotContains(t, input, "You are the graph-repair stage", "the task message carries no system prompt")
}
