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
	"go.uber.org/zap/zapcore"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/graphmemory"
)

// sentinelWrap builds the seam error the fakes return on the uncertainty
// path: the package sentinel wrapped around raw, unbounded engine text,
// exactly as a seam that does not pre-bound its own causes emits.
func sentinelWrap(sentinel error, cause string) error {
	return fmt.Errorf("%w: %s", sentinel, cause)
}

// TestNewToolErrorDetailBounded mirrors the read-tool bounding test over
// the three new calls: every uncertainty or failure exit embeds the seam
// cause through the shared sanitizer, so the returned error carries the
// bounded span verbatim, stays valid UTF-8, and never exceeds its own
// static wording plus the sanitizer cap. The whole-string ceiling is
// calibrated per tool against its empty-cause error because the pinned
// guidance wording is far longer than the read tools' precedent.
func TestNewToolErrorDetailBounded(t *testing.T) {
	const chat = int64(5)
	ctx := mainScopeCtx(t, chat)

	drivers := []struct {
		op       string
		input    string
		makeTool func(cause string) Tool
		span     func(cause string) string
	}{
		{
			op:    "delete_episode",
			input: episodeInput(canonicalUUID),
			makeTool: func(cause string) Tool {
				return newDeleteEpisodeTool(&scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{
					{err: sentinelWrap(memory.ErrDeleteEpisodeUnknownOutcome, cause)},
				}})
			},
			span: func(cause string) string {
				return memory.SanitizeErrorText(sentinelWrap(memory.ErrDeleteEpisodeUnknownOutcome, cause).Error())
			},
		},
		{
			op:    "add_triplet",
			input: validTripletInput(),
			makeTool: func(cause string) Tool {
				return newAddTripletTool(&fakeTripletAdder{
					err: sentinelWrap(memory.ErrAddTripletUnknownOutcome, cause),
				}, testResultCaps())
			},
			span: func(cause string) string {
				return memory.SanitizeErrorText(sentinelWrap(memory.ErrAddTripletUnknownOutcome, cause).Error())
			},
		},
		{
			op:    "get_episode_entities",
			input: validEpisodeEntitiesInput(),
			makeTool: func(cause string) Tool {
				return newGetEpisodeEntitiesTool(&fakeEpisodeEntityReader{err: errors.New(cause)}, testResultCaps())
			},
			span: func(cause string) string {
				return memory.SanitizeErrorText(cause)
			},
		},
	}

	// Each tool's static wording budget: its uncertainty or failure error
	// with an empty cause, so the span contributes nothing.
	staticBudget := make(map[string]int, len(drivers))
	for _, d := range drivers {
		_, err := d.makeTool("").Call(ctx, d.input)
		require.Error(t, err)
		staticBudget[d.op] = len(err.Error())
	}

	cases := []struct {
		name      string
		detail    string
		forbidden string // a raw run that must NOT survive into the returned error
		clipped   bool
	}{
		// 600 ASCII bytes: the sanitized span clips to the marker budget.
		{name: "long ascii cause", detail: strings.Repeat("e", 600), forbidden: strings.Repeat("e", 513), clipped: true},
		// Invalid lead bytes plus two-byte runes past the cap: the span must
		// stay valid UTF-8 with whole runes only.
		{name: "invalid utf8 and multibyte cause", detail: fmt.Sprintf("\xff\xfe%s", strings.Repeat("é", 400)), forbidden: "\xff\xfe", clipped: true},
		// A short valid cause passes through unchanged, without a marker.
		{name: "short cause unchanged", detail: strings.Repeat("a", 100), clipped: false},
	}
	for _, tc := range cases {
		for _, d := range drivers {
			t.Run(fmt.Sprintf("%s/%s", d.op, tc.name), func(t *testing.T) {
				_, err := d.makeTool(tc.detail).Call(ctx, d.input)
				require.Error(t, err)
				got := err.Error()

				assert.Contains(t, got, d.span(tc.detail), "the sanitized cause span must reach the model verbatim")
				if tc.forbidden != "" {
					assert.NotContains(t, got, tc.forbidden)
				}
				assert.True(t, utf8.ValidString(got),
					"operation name and guidance are ASCII literals, so the whole string inherits the span's validity")
				assert.LessOrEqual(t, len(got), staticBudget[d.op]+memory.MaxLoggedErrorBytes+8,
					"static wording plus at most the sanitized span and separator slack")
				if tc.clipped {
					assert.Contains(t, got, "...[truncated]")
				} else {
					assert.NotContains(t, got, "...[truncated]")
				}
			})
		}
	}
}

// TestNewToolErrorsNameOperationAndOutcome pins the error wording of the
// three new calls: refusals and validation rejections name the operation
// and the no-dispatch boundary, uncertainty errors name the operation, the
// UUID the seam resolved, and the unknown outcome without any counts, and
// the predispatch wrap keeps its cause chain without ever claiming the
// uncertainty sentinel.
func TestNewToolErrorsNameOperationAndOutcome(t *testing.T) {
	const chat = int64(5)
	ctx := mainScopeCtx(t, chat)

	t.Run("predispatch refusals name the operation and the no-dispatch boundary", func(t *testing.T) {
		shutdown := errors.New("memory service is shutting down; retry after the service restarts")
		rows := []struct {
			op       string
			tool     Tool
			input    string
			boundary string
		}{
			{
				op:       "delete_episode",
				tool:     newDeleteEpisodeTool(&scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{err: shutdown}}}),
				input:    episodeInput(canonicalUUID),
				boundary: "before any graph change was dispatched",
			},
			{
				op:       "add_triplet",
				tool:     newAddTripletTool(&fakeTripletAdder{err: shutdown}, testResultCaps()),
				input:    validTripletInput(),
				boundary: "before any graph write was attempted",
			},
			{
				// A read dispatches nothing, so its wording names the
				// operation and the failure instead of a dispatch boundary.
				op:       "get_episode_entities",
				tool:     newGetEpisodeEntitiesTool(&fakeEpisodeEntityReader{err: errors.New("memory service is shutting down")}, testResultCaps()),
				input:    validEpisodeEntitiesInput(),
				boundary: "get_episode_entities failed",
			},
		}
		for _, row := range rows {
			t.Run(row.op, func(t *testing.T) {
				_, err := row.tool.Call(ctx, row.input)
				require.Error(t, err)
				assert.Contains(t, err.Error(), row.op)
				assert.Contains(t, err.Error(), row.boundary)
			})
		}
	})

	t.Run("argument validation rejections name the operation", func(t *testing.T) {
		rows := []struct {
			op    string
			tool  Tool
			input string
		}{
			{"delete_episode", newDeleteEpisodeTool(&scriptedEpisodeDeleter{}), `{"uuid":"nope"}`},
			{"add_triplet", newAddTripletTool(&fakeTripletAdder{}, testResultCaps()), `{}`},
			{"get_episode_entities", newGetEpisodeEntitiesTool(&fakeEpisodeEntityReader{}, testResultCaps()), `{}`},
		}
		for _, row := range rows {
			t.Run(row.op, func(t *testing.T) {
				_, err := row.tool.Call(ctx, row.input)
				require.Error(t, err)
				assert.Contains(t, err.Error(), fmt.Sprintf("%s failed argument validation", row.op))
			})
		}
	})

	t.Run("uncertainty errors name the operation, the uuid, and the unknown outcome", func(t *testing.T) {
		countWording := []string{`"deleted":`, "nodes_saved", "edges_saved", "facts_deleted", "affected"}
		const resolvedEdgeUUID = "33333333-3333-3333-3333-333333333333"

		deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{
			{err: sentinelWrap(memory.ErrDeleteEpisodeUnknownOutcome, "engine dispatch failed")},
		}}
		_, err := newDeleteEpisodeTool(deleter).Call(ctx, episodeInput(canonicalUUID))
		require.Error(t, err)
		msg := err.Error()
		assert.Contains(t, msg, "delete_episode")
		assert.Contains(t, msg, canonicalUUID, "the episode UUID is the seam's target and must ride the error")
		assert.Contains(t, msg, "unknown outcome")
		for _, banned := range countWording {
			assert.NotContains(t, msg, banned, "no count may ride an unknown outcome")
		}

		// add_triplet with a zero-valued seam result: no UUID is invented.
		adder := &fakeTripletAdder{err: sentinelWrap(memory.ErrAddTripletUnknownOutcome, "engine dispatch failed")}
		_, err = newAddTripletTool(adder, testResultCaps()).Call(ctx, validTripletInput())
		require.Error(t, err)
		msg = err.Error()
		assert.Contains(t, msg, "add_triplet")
		assert.Contains(t, msg, "unknown outcome")
		assert.NotContains(t, msg, resolvedEdgeUUID, "no UUID may be invented when the seam resolved none")
		for _, banned := range countWording {
			assert.NotContains(t, msg, banned, "no count may ride an unknown outcome")
		}
		assert.NotContains(t, msg, "safe to retry", "a triplet retry is not safe to bless")
		assert.NotContains(t, msg, "idempotent", "a triplet retry is not idempotent and the wording must never imply it")

		// add_triplet with a resolved fact UUID supplied by the seam before
		// the outcome turned unknown: the UUID rides the error.
		known := &fakeTripletAdder{
			result: scriptedTripletResult(
				resolvedEdgeUUID,
				"123e4567-e89b-12d3-a456-426614174000",
				"987e6543-21c0-b19a-9c21-654321098765"),
			err: sentinelWrap(memory.ErrAddTripletUnknownOutcome, "engine dispatch failed"),
		}
		_, err = newAddTripletTool(known, testResultCaps()).Call(ctx, validTripletInput())
		require.Error(t, err)
		assert.Contains(t, err.Error(), resolvedEdgeUUID, "a seam-resolved UUID must ride the error")
		assert.Contains(t, err.Error(), "unknown outcome")
	})

	t.Run("predispatch wrap keeps the cause chain and never claims uncertainty", func(t *testing.T) {
		gateTimeout := fmt.Errorf(
			"mutation gate: gave up waiting for chat %d to become free: %w", chat, context.DeadlineExceeded)

		deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{err: gateTimeout}}}
		_, err := newDeleteEpisodeTool(deleter).Call(ctx, episodeInput(canonicalUUID))
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded, "the tool wrap must preserve the cause chain")
		assert.NotErrorIs(t, err, memory.ErrDeleteEpisodeUnknownOutcome, "a definite refusal must never claim an unknown outcome")

		adder := &fakeTripletAdder{err: gateTimeout}
		_, err = newAddTripletTool(adder, testResultCaps()).Call(ctx, validTripletInput())
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded, "the tool wrap must preserve the cause chain")
		assert.NotErrorIs(t, err, memory.ErrAddTripletUnknownOutcome, "a definite refusal must never claim an unknown outcome")
	})
}

// TestNewToolLogOutcomeFields pins the outcome-event vocabulary of the new
// mutation tools to the exact engine outcome strings, with counts on
// success entries and none on uncertainty entries, and the read tool's
// failures-only convention.
func TestNewToolLogOutcomeFields(t *testing.T) {
	const chat = int64(5)
	ctx := mainScopeCtx(t, chat)

	t.Run("delete_episode outcome events use the engine vocabulary", func(t *testing.T) {
		t.Run("completed", func(t *testing.T) {
			logs := captureGraphToolLogs(t)
			deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
				res: graphmemory.ScopedEpisodeRemovalResult{
					EpisodeDeleted: 1, FactsDeleted: 2, FactsUpdated: 1, EntitiesDeleted: 3,
					SummaryRefresh: graphmemory.SummaryRefreshComplete,
				},
			}}}
			_, err := newDeleteEpisodeTool(deleter).Call(ctx, episodeInput(canonicalUUID))
			require.NoError(t, err)

			entries := logs.FilterMessage("episode deletion outcome").All()
			require.Len(t, entries, 1)
			assert.Equal(t, zapcore.InfoLevel, entries[0].Level)
			fields := entries[0].ContextMap()
			assert.Equal(t, "graphtools", fields["component"])
			assert.Equal(t, "delete_episode", fields["tool"])
			assert.Equal(t, chat, fields["chat_id"])
			assert.Equal(t, canonicalUUID, fields["uuid"])
			assert.Equal(t, "completed", fields["outcome"])
			for _, count := range []string{"facts_deleted", "facts_updated", "entities_deleted"} {
				assert.Contains(t, fields, count, "a completed cleanup carries its counts")
			}
		})

		t.Run("completed-with-warning", func(t *testing.T) {
			logs := captureGraphToolLogs(t)
			deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
				res: graphmemory.ScopedEpisodeRemovalResult{
					EpisodeDeleted: 1, FactsDeleted: 2, FactsUpdated: 1, EntitiesDeleted: 3,
					SummaryRefresh: graphmemory.SummaryRefreshIncompleteOrUnknown,
				},
			}}}
			_, err := newDeleteEpisodeTool(deleter).Call(ctx, episodeInput(canonicalUUID))
			require.NoError(t, err)

			entries := logs.FilterMessage("episode deletion outcome").All()
			require.Len(t, entries, 1)
			assert.Equal(t, zapcore.InfoLevel, entries[0].Level)
			fields := entries[0].ContextMap()
			assert.Equal(t, "completed-with-warning", fields["outcome"])
			assert.Equal(t, canonicalUUID, fields["uuid"])
			for _, count := range []string{"facts_deleted", "facts_updated", "entities_deleted"} {
				assert.Contains(t, fields, count, "a warning completion still carries its counts")
			}
		})

		t.Run("partial-or-unknown", func(t *testing.T) {
			logs := captureGraphToolLogs(t)
			deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{
				{err: sentinelWrap(memory.ErrDeleteEpisodeUnknownOutcome, "engine dispatch failed")},
			}}
			_, err := newDeleteEpisodeTool(deleter).Call(ctx, episodeInput(canonicalUUID))
			require.Error(t, err)

			entries := logs.FilterMessage("episode deletion outcome").All()
			require.Len(t, entries, 1)
			assert.Equal(t, zapcore.WarnLevel, entries[0].Level)
			fields := entries[0].ContextMap()
			assert.Equal(t, "graphtools", fields["component"])
			assert.Equal(t, "delete_episode", fields["tool"])
			assert.Equal(t, chat, fields["chat_id"])
			assert.Equal(t, canonicalUUID, fields["uuid"])
			assert.Equal(t, "partial-or-unknown", fields["outcome"])
			for _, count := range []string{"facts_deleted", "facts_updated", "entities_deleted"} {
				assert.NotContains(t, fields, count, "an uncertain outcome must never carry counts")
			}
		})
	})

	t.Run("add_triplet outcome events use the engine vocabulary", func(t *testing.T) {
		const resolvedEdgeUUID = "33333333-3333-3333-3333-333333333333"

		t.Run("completed", func(t *testing.T) {
			logs := captureGraphToolLogs(t)
			adder := &fakeTripletAdder{result: scriptedTripletResult(
				resolvedEdgeUUID,
				"123e4567-e89b-12d3-a456-426614174000",
				"987e6543-21c0-b19a-9c21-654321098765")}
			_, err := newAddTripletTool(adder, testResultCaps()).Call(ctx, validTripletInput())
			require.NoError(t, err)

			entries := logs.FilterMessage("add_triplet outcome").All()
			require.Len(t, entries, 1)
			assert.Equal(t, zapcore.InfoLevel, entries[0].Level)
			fields := entries[0].ContextMap()
			assert.Equal(t, "graphtools", fields["component"])
			assert.Equal(t, "add_triplet", fields["tool"])
			assert.Equal(t, chat, fields["chat_id"])
			assert.Equal(t, resolvedEdgeUUID, fields["edge_uuid"])
			assert.Equal(t, "123e4567-e89b-12d3-a456-426614174000", fields["source_node_uuid"])
			assert.Equal(t, "987e6543-21c0-b19a-9c21-654321098765", fields["target_node_uuid"])
			assert.Equal(t, "completed", fields["outcome"])
			for _, field := range []string{"nodes_saved", "edges_saved", "truncated"} {
				assert.Contains(t, fields, field, "a completed write carries its counts and shape")
			}
		})

		t.Run("partial-or-unknown without a resolved uuid", func(t *testing.T) {
			logs := captureGraphToolLogs(t)
			adder := &fakeTripletAdder{err: sentinelWrap(memory.ErrAddTripletUnknownOutcome, "engine dispatch failed")}
			_, err := newAddTripletTool(adder, testResultCaps()).Call(ctx, validTripletInput())
			require.Error(t, err)

			entries := logs.FilterMessage("add_triplet outcome").All()
			require.Len(t, entries, 1)
			assert.Equal(t, zapcore.WarnLevel, entries[0].Level)
			fields := entries[0].ContextMap()
			assert.Equal(t, "graphtools", fields["component"])
			assert.Equal(t, "add_triplet", fields["tool"])
			assert.Equal(t, chat, fields["chat_id"])
			assert.Equal(t, "partial-or-unknown", fields["outcome"])
			assert.NotContains(t, fields, "edge_uuid", "no UUID field when the seam resolved none")
			for _, field := range []string{"nodes_saved", "edges_saved", "truncated"} {
				assert.NotContains(t, fields, field, "an uncertain outcome must never carry counts")
			}
		})

		t.Run("partial-or-unknown with a resolved uuid", func(t *testing.T) {
			logs := captureGraphToolLogs(t)
			adder := &fakeTripletAdder{
				result: scriptedTripletResult(
					resolvedEdgeUUID,
					"123e4567-e89b-12d3-a456-426614174000",
					"987e6543-21c0-b19a-9c21-654321098765"),
				err: sentinelWrap(memory.ErrAddTripletUnknownOutcome, "engine dispatch failed"),
			}
			_, err := newAddTripletTool(adder, testResultCaps()).Call(ctx, validTripletInput())
			require.Error(t, err)

			entries := logs.FilterMessage("add_triplet outcome").All()
			require.Len(t, entries, 1)
			assert.Equal(t, zapcore.WarnLevel, entries[0].Level)
			fields := entries[0].ContextMap()
			assert.Equal(t, "partial-or-unknown", fields["outcome"])
			assert.Equal(t, resolvedEdgeUUID, fields["edge_uuid"], "a seam-resolved UUID must ride the outcome log")
		})
	})

	t.Run("get_episode_entities logs failures only", func(t *testing.T) {
		t.Run("a successful read emits no outcome event", func(t *testing.T) {
			logs := captureGraphToolLogs(t)
			reader := &fakeEpisodeEntityReader{result: episodeEntitiesContents(1, 0)}
			_, err := newGetEpisodeEntitiesTool(reader, testResultCaps()).Call(ctx, validEpisodeEntitiesInput())
			require.NoError(t, err)
			for _, entry := range logs.All() {
				assert.NotContains(t, entry.ContextMap(), "outcome", "reads never emit an outcome event")
			}
		})

		t.Run("a seam failure emits exactly the shared failure entry with a bounded error", func(t *testing.T) {
			logs := captureGraphToolLogs(t)
			reader := &fakeEpisodeEntityReader{err: errors.New(strings.Repeat("e", 600))}
			_, err := newGetEpisodeEntitiesTool(reader, testResultCaps()).Call(ctx, validEpisodeEntitiesInput())
			require.Error(t, err)

			entries := logs.FilterMessage("graph tool call failed").All()
			require.Len(t, entries, 1)
			fields := entries[0].ContextMap()
			assert.Equal(t, "graphtools", fields["component"])
			assert.Equal(t, "get_episode_entities", fields["tool"])
			assert.Equal(t, chat, fields["chat_id"])
			logged, ok := fields["error"].(string)
			require.True(t, ok, "WithError must emit zap's error field as text")
			assert.LessOrEqual(t, len(logged), memory.MaxLoggedErrorBytes)
		})
	})
}

// TestGraphToolDescriptionsStateRetentionLimits pins the honesty phrases
// every description carries and proves none of the nine descriptions
// promises erasure. The assertions run on the runtime constant values, so
// the banned-phrase literals in this file cannot self-match.
func TestGraphToolDescriptionsStateRetentionLimits(t *testing.T) {
	phrases := []struct {
		name string
		desc string
		has  []string
	}{
		{
			name: "delete_entity_edge",
			desc: deleteEntityEdgeDescription,
			has: []string{
				"already accepted queued write can create a matching edge afterwards",
				"node summaries and stored episode text can retain the fact's content",
			},
		},
		{
			name: "delete_episode",
			desc: deleteEpisodeDescription,
			has: []string{
				"not journaled",
				"does not guarantee complete erasure",
				"saga/community state",
				"retained summary may be stale",
				"may reference the deleted episode",
			},
		},
		{
			name: "add_triplet",
			desc: addTripletDescription,
			has:  []string{"not journaled", "inspected before retry"},
		},
		{
			name: "get_episode_entities",
			desc: getEpisodeEntitiesDescription,
			has:  []string{"may be truncated"},
		},
		{
			name: "delete_entity_node",
			desc: deleteEntityNodeDescription,
			has:  []string{"refused", "any episode", "any fact edge", "membership edges"},
		},
	}
	for _, p := range phrases {
		t.Run(p.name, func(t *testing.T) {
			for _, want := range p.has {
				assert.Contains(t, p.desc, want)
			}
			if p.name == "delete_episode" {
				assert.Contains(t, p.desc, "A retained summary may be stale and may reference the deleted episode.")
			}
		})
	}

	// Stating retention limits is required; overriding them with an
	// erasure promise is forbidden across the whole tool surface.
	banned := []string{"guaranteed to erase", "completely purged", "forgets"}
	all := map[string]string{
		"add_memory":           addMemoryDescription,
		"search_nodes":         searchNodesDescription,
		"search_memory_facts":  searchMemoryFactsDescription,
		"get_episodes":         getEpisodesDescription,
		"delete_entity_edge":   deleteEntityEdgeDescription,
		"delete_episode":       deleteEpisodeDescription,
		"add_triplet":          addTripletDescription,
		"get_episode_entities": getEpisodeEntitiesDescription,
		"delete_entity_node":   deleteEntityNodeDescription,
	}
	for name, desc := range all {
		t.Run(fmt.Sprintf("%s never promises erasure", name), func(t *testing.T) {
			for _, phrase := range banned {
				assert.NotContains(t, desc, phrase)
			}
		})
	}
}
