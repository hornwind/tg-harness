package dreaming_test

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/dreaming"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// This file pins the dreaming composition contracts that are reachable through
// the engine's exported surface: the future-bound clamp the temporal chain
// applies, and the author-in-text add_memory payload the graph agent composes.
// The clamp pin drives the shared normalizer the extraction pipeline calls; the
// payload pins drive the real add_memory tool under the real dreaming scope and
// guard over a fake memory service, so the caps, the allowed argument set, and
// the host-built actor are exercised exactly as a run exercises them. No model
// is dialed and no graph server is contacted.

// The add_memory payload caps, measured in UTF-8 bytes of the decoded value,
// matching the tool limits the harness wires and the graph agent prompt states.
const (
	payloadNameCap   = 256
	payloadTextCap   = 32768
	payloadSourceCap = 2048
)

// newPayloadEnv composes the real dreaming envelope over the nine real graph
// tools registered on a real executor, backed by a fake memory service that
// records every admission. The returned context binds the trusted chat and the
// dreaming scope the tool guard requires.
func newPayloadEnv(t *testing.T) (dreaming.Envelope, *fakeMemory) {
	t.Helper()
	installTestConfig(t)
	seams := newFakeMemory()
	executor := newGraphExecutor(t, seams)
	envelope, err := dreaming.ComposeEnvelope(executor, "dreaming payload composition pin")
	require.NoError(t, err, "the dreaming envelope composes over the registered graph tools")
	return envelope, seams
}

// addMemoryCall builds one model-issued add_memory tool call from raw JSON
// arguments, the shape the graph agent's tool loop delivers to the executor.
func addMemoryCall(args string) llms.ToolCall {
	return llms.ToolCall{
		ID:           "call_add_memory",
		Type:         "function",
		FunctionCall: &llms.FunctionCall{Name: graphtools.ToolNameAddMemory, Arguments: args},
	}
}

// marshalArgs renders one argument object as the JSON string a tool call carries.
func marshalArgs(t *testing.T, args map[string]any) string {
	t.Helper()
	data, err := json.Marshal(args)
	require.NoError(t, err)
	return string(data)
}

// addMemorySchema returns the advertised add_memory function definition from the
// dreaming envelope, failing the test when the allowlist did not advertise it.
func addMemorySchema(t *testing.T, envelope dreaming.Envelope) *llms.FunctionDefinition {
	t.Helper()
	for _, schema := range envelope.Schemas {
		if schema.Function != nil && schema.Function.Name == graphtools.ToolNameAddMemory {
			return schema.Function
		}
	}
	t.Fatal("the dreaming envelope advertises no add_memory schema")
	return nil
}

// TestTemporalFutureValidAtClampedToReference pins the future-bound clamp the
// extraction pipeline applies through the shared normalizer: a fact that reads
// as a future assertion has a valid_at later than the reference time clamped to
// the reference, and gains the reference when it carries no bound. A fact that
// is not a future assertion keeps its own bound, and a nil reference disables
// the adjustment. Both arms are exercised so the clamp cannot pass vacuously.
func TestTemporalFutureValidAtClampedToReference(t *testing.T) {
	reference := new(time.Date(2026, 11, 23, 0, 0, 0, 0, time.UTC))
	future := new(time.Date(2027, 1, 1, 0, 0, 0, 0, time.UTC))
	past := new(time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC))

	cases := []struct {
		name      string
		fact      string
		reference *time.Time
		validAt   *time.Time
		wantValid *time.Time
	}{
		{
			name:      "future cessation clamps to the reference time",
			fact:      "Alice will stop working at Acme on 2027-01-01",
			reference: reference,
			validAt:   future,
			wantValid: reference,
		},
		{
			name:      "a non-future fact keeps its own later bound",
			fact:      "Alice stopped working at Acme on 2027-01-01",
			reference: reference,
			validAt:   future,
			wantValid: future,
		},
		{
			name:      "a future assertion already at or before the reference keeps its bound",
			fact:      "Alice will stop working at Acme on 2026-01-01",
			reference: reference,
			validAt:   past,
			wantValid: past,
		},
		{
			name:      "a future assertion with no bound gains the reference time",
			fact:      "Alice will stop working at Acme",
			reference: reference,
			validAt:   nil,
			wantValid: reference,
		},
		{
			name:      "a nil reference disables the clamp",
			fact:      "Alice will stop working at Acme on 2027-01-01",
			reference: nil,
			validAt:   future,
			wantValid: future,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotValid, _ := utils.NormalizeFutureBounds(tc.fact, tc.reference, tc.validAt, nil)
			if tc.wantValid == nil {
				assert.Nil(t, gotValid, "valid_at must stay unset")
				return
			}
			require.NotNil(t, gotValid, "valid_at must be set")
			assert.True(t, gotValid.Equal(*tc.wantValid),
				"valid_at = %v, want %v", gotValid, tc.wantValid)
		})
	}
}

// TestPayloadAuthorInTextFitsCaps pins the author-in-text payload composition:
// a clean single-fact statement carrying its author, qualifiers, and a parseable
// cessation date in text, provenance in source_description, and an established
// reference_time is accepted by the real tool and carried verbatim into the
// admission within every cap. The cessation date it carries must be one the
// engine's shared parser accepts, tying the payload to the temporal chain. A
// boundary table then proves each cap is enforced rather than merely asserted.
func TestPayloadAuthorInTextFitsCaps(t *testing.T) {
	envelope, seams := newPayloadEnv(t)
	ctx := dreaming.BindContext(t.Context(), runChatID)

	const (
		name         = "Alice leaves Acme"
		cessationDay = "2026-03-14"
		text         = "Alice stopped working at Acme on 2026-03-14. Author: Alice. Qualifiers: only on weekdays."
		source       = "Author: Alice; qualifiers: only on weekdays; time: 2026-03-14; sources: 100-compaction.md"
		reference    = "2026-03-14T00:00:00Z"
	)

	t.Run("composed payload is accepted and carried intact within caps", func(t *testing.T) {
		args := marshalArgs(t, map[string]any{
			"name":               name,
			"text":               text,
			"source_description": source,
			"reference_time":     reference,
		})
		_, err := envelope.Executor.ProcessToolCall(ctx, addMemoryCall(args))
		require.NoError(t, err, "a composed payload within every cap is accepted")

		subs := seams.submissions()
		require.Len(t, subs, 1, "exactly one admission reached the memory service")
		sub := subs[0]
		assert.Equal(t, name, sub.Name, "name carries verbatim")
		assert.Equal(t, text, sub.Content, "text carries the fact, author, and qualifiers verbatim")
		assert.Equal(t, source, sub.SourceDescription, "source_description carries the provenance verbatim")

		assert.LessOrEqual(t, len(sub.Name), payloadNameCap, "name fits the 256-byte cap")
		assert.LessOrEqual(t, len(sub.Content), payloadTextCap, "text fits the 32KiB cap")
		assert.LessOrEqual(t, len(sub.SourceDescription), payloadSourceCap, "source_description fits the 2KiB cap")

		assert.Contains(t, sub.Content, "Alice", "the author lives in text")
		assert.Contains(t, sub.Content, "only on weekdays", "the qualifiers live in text")
		assert.Contains(t, sub.Content, cessationDay, "the cessation date is phrased in text")
		assert.Contains(t, sub.SourceDescription, "Alice", "the author is repeated in provenance")

		// The date the payload phrases must be one the engine can actually parse.
		parsed, parseErr := utils.ParseFlexible(cessationDay)
		require.NoError(t, parseErr, "the cessation date in text is parseable by the engine parser")
		assert.True(t, parsed.Equal(time.Date(2026, 3, 14, 0, 0, 0, 0, time.UTC)))

		require.NotNil(t, sub.ReferenceTime, "an established reference_time is carried")
		assert.True(t, sub.ReferenceTime.Equal(time.Date(2026, 3, 14, 0, 0, 0, 0, time.UTC)),
			"reference_time = %v, want the established instant", sub.ReferenceTime)
	})

	t.Run("each cap is enforced at its boundary", func(t *testing.T) {
		caps := []struct {
			field string
			cap   int
		}{
			{"name", payloadNameCap},
			{"text", payloadTextCap},
			{"source_description", payloadSourceCap},
		}
		for _, c := range caps {
			t.Run(c.field, func(t *testing.T) {
				atCap := strings.Repeat("a", c.cap)
				overCap := strings.Repeat("a", c.cap+1)

				base := map[string]any{"name": "title", "text": "a fact"}
				base[c.field] = atCap
				_, err := envelope.Executor.ProcessToolCall(ctx, addMemoryCall(marshalArgs(t, base)))
				require.NoError(t, err, "%s at exactly %d bytes is accepted", c.field, c.cap)

				base[c.field] = overCap
				_, err = envelope.Executor.ProcessToolCall(ctx, addMemoryCall(marshalArgs(t, base)))
				require.Error(t, err, "%s one byte over %d is rejected", c.field, c.cap)
				assert.Contains(t, err.Error(), fmt.Sprintf("exceeds the %d-byte limit", c.cap))
			})
		}
		// The boundary calls admitted three at-cap payloads; the over-cap calls
		// were refused before any admission, so the count proves the refusals
		// never reached the memory service.
		assert.Len(t, seams.submissions(), 4, "one composed payload plus three at-cap boundary admissions")
	})
}

// TestPayloadNoActorFieldAgentSide pins that the agent sets no actor field: the
// advertised add_memory schema has no actor property and forbids unknown keys, a
// model-supplied actor argument is refused before any admission, and the actor on
// an accepted admission is built host-side from the trusted chat scope, never
// from model arguments.
func TestPayloadNoActorFieldAgentSide(t *testing.T) {
	envelope, seams := newPayloadEnv(t)
	ctx := dreaming.BindContext(t.Context(), runChatID)

	t.Run("schema advertises no actor field", func(t *testing.T) {
		def := addMemorySchema(t, envelope)
		params, ok := def.Parameters.(map[string]any)
		require.True(t, ok, "the schema parameters are an object")
		props, ok := params["properties"].(map[string]any)
		require.True(t, ok, "the schema declares properties")
		_, hasActor := props["actor"]
		assert.False(t, hasActor, "add_memory advertises no actor property")
		_, hasAuthor := props["author"]
		assert.False(t, hasAuthor, "add_memory advertises no author property; the author lives in text")
		assert.Equal(t, false, params["additionalProperties"], "unknown argument keys are forbidden")
		for _, allowed := range []string{"name", "text", "source_description", "reference_time"} {
			assert.Contains(t, props, allowed, "the allowed argument set carries %s", allowed)
		}
	})

	t.Run("a model-supplied actor argument is refused", func(t *testing.T) {
		args := marshalArgs(t, map[string]any{
			"name":  "Alice leaves Acme",
			"text":  "Alice stopped working at Acme on 2026-03-14.",
			"actor": "Alice",
		})
		_, err := envelope.Executor.ProcessToolCall(ctx, addMemoryCall(args))
		require.Error(t, err, "an actor argument is not part of the tool contract")
		assert.Contains(t, err.Error(), "unknown argument")
		assert.Empty(t, seams.submissions(), "a refused actor argument never reaches admission")
	})

	t.Run("the host builds the actor from the trusted chat scope", func(t *testing.T) {
		args := marshalArgs(t, map[string]any{
			"name": "Alice leaves Acme",
			"text": "Alice stopped working at Acme on 2026-03-14. Author: Alice.",
		})
		_, err := envelope.Executor.ProcessToolCall(ctx, addMemoryCall(args))
		require.NoError(t, err, "a valid payload with no actor argument is accepted")

		subs := seams.submissions()
		require.Len(t, subs, 1)
		sub := subs[0]
		assert.Equal(t, runChatID, sub.ChatID, "the admission carries the trusted chat")
		assert.Equal(t, "character", sub.Actor.Kind, "the host actor kind is the authoring character")
		assert.Equal(t, fmt.Sprintf("%d", runChatID), sub.Actor.ID,
			"the host actor ID is the canonical chat group, built host-side not from model arguments")
	})
}
