package graphtools

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// captureGraphToolLogs swaps the logging singleton's zap core for an
// observer. The singleton core is restored on cleanup so later tests in
// the package keep their logs.
func captureGraphToolLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
}

// loggingSubmitter scripts the admission seam and records every request;
// Sequence is injectable so the accepted log row carries a real value.
type loggingSubmitter struct {
	outcome memory.SubmitOutcome
	err     error
	seq     uint64
	calls   []memory.SubmitRequest
}

func (f *loggingSubmitter) Submit(_ context.Context, req memory.SubmitRequest) memory.SubmitResult {
	f.calls = append(f.calls, req)
	return memory.SubmitResult{Outcome: f.outcome, UUID: req.UUID, Sequence: f.seq, Err: f.err}
}

func TestGraphtoolsLoggingFieldsAndNoPayloadLeak(t *testing.T) {
	const chat = int64(5)
	ctx := mainScopeCtx(t, chat)

	t.Run("accepted admission carries scope uuid and sequence", func(t *testing.T) {
		logs := captureGraphToolLogs(t)
		submitter := &loggingSubmitter{outcome: memory.SubmitAccepted, seq: 7}
		tool := NewAddMemoryTool(submitter, testLimits())

		_, err := tool.Call(ctx, `{"name":"n","text":"t"}`)
		require.NoError(t, err)

		entries := logs.FilterMessage("memory submission accepted").All()
		require.Len(t, entries, 1)
		assert.Equal(t, zapcore.InfoLevel, entries[0].Level)
		fields := entries[0].ContextMap()
		assert.Equal(t, "graphtools", fields["component"])
		assert.Equal(t, "add_memory", fields["tool"])
		assert.Equal(t, chat, fields["chat_id"])
		assert.Equal(t, submitter.calls[0].UUID, fields["uuid"])
		assert.Equal(t, uint64(7), fields["sequence"])
	})

	t.Run("definite rejection and unknown outcome carry the classified cause", func(t *testing.T) {
		logs := captureGraphToolLogs(t)
		rejected := NewAddMemoryTool(&loggingSubmitter{
			outcome: memory.SubmitNotAccepted,
			err:     errors.New("the chat retention quota is full"),
		}, testLimits())
		_, err := rejected.Call(ctx, `{"name":"n","text":"t"}`)
		require.Error(t, err)

		entries := logs.FilterMessage("memory submission not accepted").All()
		require.Len(t, entries, 1)
		assert.Equal(t, zapcore.WarnLevel, entries[0].Level)
		fields := entries[0].ContextMap()
		assert.Equal(t, "graphtools", fields["component"])
		assert.Equal(t, "add_memory", fields["tool"])
		assert.Equal(t, chat, fields["chat_id"])
		assert.Equal(t, "definitely_not_accepted", fields["cause"])

		unknown := NewAddMemoryTool(&loggingSubmitter{outcome: memory.SubmitOutcomeUnknown}, testLimits())
		_, err = unknown.Call(ctx, `{"name":"n","text":"t"}`)
		require.Error(t, err)

		entries = logs.FilterMessage("memory submission outcome unknown").All()
		require.Len(t, entries, 1)
		assert.Equal(t, zapcore.ErrorLevel, entries[0].Level)
		fields = entries[0].ContextMap()
		assert.Equal(t, "graphtools", fields["component"])
		assert.Equal(t, "add_memory", fields["tool"])
		assert.Equal(t, chat, fields["chat_id"])
		assert.Equal(t, "outcome_unknown", fields["cause"])
	})

	t.Run("no raw argument or payload field reaches any log entry", func(t *testing.T) {
		logs := captureGraphToolLogs(t)
		markers := []string{
			"CANARY-NAME-4f7a",
			"CANARY-TEXT-8b2c",
			"CANARY-SOURCE-1d9e",
			"CANARY-QUERY-6a3f",
			"CANARY-BAD-UUID-c52d",
			"CANARY-TRIPLET-FACT-77aa",
			"CANARY-TRIPLET-SRCNAME-31bb",
			"CANARY-TRIPLET-TGTNAME-52cc",
			"CANARY-TRIPLET-EDGE-93dd",
			"CANARY-EP-READ-SUMMARY-a1b2",
			"CANARY-BAD-EP-UUID-e3f4",
		}
		lifecycle := &fakeLifecycle{}

		add := NewAddMemoryTool(&loggingSubmitter{outcome: memory.SubmitAccepted, seq: 1}, testLimits())
		_, err := add.Call(ctx, fmt.Sprintf(
			`{"name":"%s","text":"%s","source_description":"%s"}`,
			markers[0], markers[1], markers[2]))
		require.NoError(t, err)

		nodes := NewSearchNodesTool(lifecycle, &fakeReader{out: `{"results":[]}`}, testLimits())
		_, err = nodes.Call(ctx, fmt.Sprintf(`{"query":"%s"}`, markers[3]))
		require.NoError(t, err)

		facts := NewSearchMemoryFactsTool(lifecycle, &fakeReader{out: `{"results":[]}`}, testLimits())
		_, err = facts.Call(ctx, fmt.Sprintf(`{"query":"%s"}`, markers[3]))
		require.NoError(t, err)

		episodes := NewGetEpisodesTool(lifecycle, &fakeReader{out: `{"results":[]}`}, testLimits())
		_, err = episodes.Call(ctx, `{}`)
		require.NoError(t, err)

		// The invalid edge UUID echoes into the returned error by design;
		// the canary proves the bounded echo never crosses into logs.
		deleter := NewDeleteEntityEdgeTool(&scriptedDeleter{}, testLimits())
		_, err = deleter.Call(ctx, fmt.Sprintf(`{"edge_uuid":"%s"}`, markers[4]))
		require.Error(t, err)

		// add_triplet: the fact text, both endpoint names, and the edge
		// name are raw arguments; none may cross into any log entry.
		adder := newAddTripletTool(&fakeTripletAdder{result: scriptedTripletResult(
			"33333333-3333-3333-3333-333333333333",
			"123e4567-e89b-12d3-a456-426614174000",
			"987e6543-21c0-b19a-9c21-654321098765")}, testResultCaps())
		_, err = adder.Call(ctx, fmt.Sprintf(
			`{"source_node_name":"%s","edge_name":"%s","fact":"%s","target_node_name":"%s"}`,
			markers[6], markers[8], markers[5], markers[7]))
		require.NoError(t, err)

		// get_episode_entities: shaped result content (a node summary) must
		// stay out of logs even though the result is a success payload.
		episodeReader := &fakeEpisodeEntityReader{result: graphmemory.EpisodeContents{
			Nodes: []models.EntityNode{{
				UUID: canonicalUUID, Name: "n", Labels: []string{"Entity"}, Summary: markers[9],
			}},
		}}
		_, err = newGetEpisodeEntitiesTool(episodeReader, testResultCaps()).Call(ctx,
			fmt.Sprintf(`{"episode_uuids":[%q]}`, canonicalUUID))
		require.NoError(t, err)

		// delete_episode: the invalid episode UUID echoes into the returned
		// error by design; the canary proves the bounded echo never crosses
		// into logs.
		_, err = newDeleteEpisodeTool(&scriptedEpisodeDeleter{}).Call(ctx,
			fmt.Sprintf(`{"uuid":"%s"}`, markers[10]))
		require.Error(t, err)

		entries := logs.All()
		require.NotEmpty(t, entries, "the instrumented calls must have logged")
		for _, entry := range entries {
			for _, marker := range markers {
				assert.NotContains(t, entry.Message, marker)
				for key, value := range entry.ContextMap() {
					assert.NotContains(t, fmt.Sprintf("%v", value), marker,
						"field %s leaked raw argument content", key)
				}
			}
		}
	})

	t.Run("failure log bounds the error text to the shared cap", func(t *testing.T) {
		logs := captureGraphToolLogs(t)
		longErr := errors.New(strings.Repeat("e", 600))
		nodes := NewSearchNodesTool(&fakeLifecycle{}, &fakeReader{err: longErr}, testLimits())

		_, err := nodes.Call(ctx, `{"query":"q"}`)
		require.Error(t, err)

		entries := logs.FilterMessage("graph tool call failed").All()
		require.Len(t, entries, 1)
		fields := entries[0].ContextMap()
		logged, ok := fields["error"].(string)
		require.True(t, ok, "WithError must emit zap's error field as text")
		assert.LessOrEqual(t, len(logged), memory.MaxLoggedErrorBytes)
		assert.True(t, utf8.ValidString(logged))
		assert.True(t, strings.HasSuffix(logged, "...[truncated]"))
		assert.Equal(t, "graphtools", fields["component"])
		assert.Equal(t, "search_nodes", fields["tool"])
		assert.Equal(t, chat, fields["chat_id"])
	})

	t.Run("deletion outcomes report the outcome without a count on unknown", func(t *testing.T) {
		logs := captureGraphToolLogs(t)

		one := newDeleteTool(&scriptedDeleter{steps: []scriptedDeleterStep{{deleted: 1}}})
		_, err := one.Call(ctx, deleteInput(canonicalUUID))
		require.NoError(t, err)

		zero := newDeleteTool(&scriptedDeleter{steps: []scriptedDeleterStep{{deleted: 0}}})
		_, err = zero.Call(ctx, deleteInput(canonicalUUID))
		require.NoError(t, err)

		unknown := newDeleteTool(&scriptedDeleter{steps: []scriptedDeleterStep{
			{err: fmt.Errorf("%w: engine dispatch failed", memory.ErrDeleteUnknownOutcome)},
		}})
		_, err = unknown.Call(ctx, deleteInput(canonicalUUID))
		require.Error(t, err)

		entries := logs.FilterMessage("edge deletion outcome").All()
		require.Len(t, entries, 3)
		byOutcome := make(map[string]*observer.LoggedEntry, 3)
		for i := range entries {
			byOutcome[entries[i].ContextMap()["outcome"].(string)] = &entries[i]
		}
		for outcome, entry := range byOutcome {
			fields := entry.ContextMap()
			assert.Equal(t, "graphtools", fields["component"])
			assert.Equal(t, "delete_entity_edge", fields["tool"])
			assert.Equal(t, chat, fields["chat_id"])
			assert.Equal(t, canonicalUUID, fields["uuid"])
			switch outcome {
			case "deleted_one":
				assert.Equal(t, zapcore.InfoLevel, entry.Level)
			case "deleted_zero":
				assert.Equal(t, zapcore.InfoLevel, entry.Level)
			case "unknown_outcome":
				assert.Equal(t, zapcore.WarnLevel, entry.Level)
				assert.NotContains(t, fields, "count", "unknown must never carry a certain count")
				assert.NotContains(t, fields, "deleted", "unknown must never carry a certain count")
			default:
				t.Fatalf("unexpected deletion outcome %q", outcome)
			}
		}
	})

	t.Run("unknown-outcome wording stays honest for the model", func(t *testing.T) {
		logs := captureGraphToolLogs(t)
		submitter := &loggingSubmitter{outcome: memory.SubmitOutcomeUnknown}
		tool := NewAddMemoryTool(submitter, testLimits())

		_, err := tool.Call(ctx, `{"name":"n","text":"t"}`)
		require.Error(t, err)

		require.Len(t, submitter.calls, 1)
		episodeUUID := submitter.calls[0].UUID
		assert.Contains(t, err.Error(), episodeUUID)
		assert.Contains(t, err.Error(), phraseOutcomeUnknown)
		assert.Contains(t, err.Error(), fmt.Sprintf("in chat %d", chat))
		assert.Contains(t, err.Error(), "fresh UUID")
		assert.Contains(t, err.Error(), "duplicate memory")
		assert.NotContains(t, err.Error(), "reject")
		assert.NotContains(t, err.Error(), "safe to resubmit")
		require.Len(t, logs.FilterMessage("memory submission outcome unknown").All(), 1)
	})
}
