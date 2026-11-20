package graphtools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
)

// fakeSubmitter records every Submit call and answers with the
// configured outcome.
type fakeSubmitter struct {
	calls   []memory.SubmitRequest
	outcome memory.SubmitOutcome
	err     error
}

func (f *fakeSubmitter) Submit(_ context.Context, req memory.SubmitRequest) memory.SubmitResult {
	f.calls = append(f.calls, req)
	return memory.SubmitResult{Outcome: f.outcome, UUID: req.UUID, Err: f.err}
}

func TestAddMemoryValidationRunsBeforeSubmit(t *testing.T) {
	defaults := testLimits()
	tests := []struct {
		name   string
		input  string
		errIn  string
		limits config.GraphMemoryToolLimitsConfig
	}{
		{
			name:   "raw input over the default cap",
			input:  fmt.Sprintf(`{"name":"n","text":%q}`, strings.Repeat("t", 64*1024)),
			errIn:  "arguments exceed the 65536-byte raw JSON limit",
			limits: defaults,
		},
		{name: "missing name", input: `{"text":"t"}`, errIn: "name is required", limits: defaults},
		{name: "missing text", input: `{"name":"n"}`, errIn: "text is required", limits: defaults},
		{
			name:   "oversized name",
			input:  fmt.Sprintf(`{"name":%q,"text":"t"}`, strings.Repeat("a", 257)),
			errIn:  "name exceeds the 256-byte limit",
			limits: defaults,
		},
		{
			name:   "unknown argument",
			input:  `{"name":"n","text":"t","chat_id":1}`,
			errIn:  `unknown argument "chat_id"`,
			limits: defaults,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			submitter := &fakeSubmitter{outcome: memory.SubmitAccepted}
			tool := NewAddMemoryTool(submitter, tt.limits)
			_, err := tool.Call(mainScopeCtx(t, 42), tt.input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.errIn)
			assert.Empty(t, submitter.calls, "no rejection may reach the submit seam")
		})
	}
}

func TestAddMemoryFreshUUIDPerInvocation(t *testing.T) {
	submitter := &fakeSubmitter{outcome: memory.SubmitAccepted}
	tool := NewAddMemoryTool(submitter, testLimits())
	input := `{"name":"same name","text":"same body","source_description":"same"}`

	first, err := tool.Call(mainScopeCtx(t, 7), input)
	require.NoError(t, err)
	second, err := tool.Call(mainScopeCtx(t, 7), input)
	require.NoError(t, err)

	require.Len(t, submitter.calls, 2)
	assert.NotEqual(t, submitter.calls[0].UUID, submitter.calls[1].UUID, "identical content must record two episodes, never deduplicate")
	assert.NotEqual(t, first, second)

	var docA, docB struct {
		Accepted bool   `json:"accepted"`
		UUID     string `json:"uuid"`
		Note     string `json:"note"`
	}
	require.NoError(t, json.Unmarshal([]byte(first), &docA))
	require.NoError(t, json.Unmarshal([]byte(second), &docB))
	assert.True(t, docA.Accepted)
	assert.True(t, docB.Accepted)
	assert.Equal(t, submitter.calls[0].UUID, docA.UUID, "each reply carries its own UUID")
	assert.Equal(t, submitter.calls[1].UUID, docB.UUID)
	assert.Equal(t, noteAcceptedNoVisibility, docA.Note)

	// The trusted host state, never the arguments, builds the chat scope
	// and the actor record.
	call := submitter.calls[0]
	assert.Equal(t, int64(7), call.ChatID)
	assert.Equal(t, "character", call.Actor.Kind)
	assert.Equal(t, "7", call.Actor.ID)
}

func TestAddMemoryOutcomeMapping(t *testing.T) {
	tests := []struct {
		name     string
		outcome  memory.SubmitOutcome
		err      error
		contains []string
		absent   []string
	}{
		{name: "accepted", outcome: memory.SubmitAccepted},
		{
			name:     "definite rejection",
			outcome:  memory.SubmitNotAccepted,
			err:      errors.New("the chat retention quota is full"),
			contains: []string{phraseNotAccepted, "not recorded", "the chat retention quota is full"},
		},
		{
			name:     "outcome unknown",
			outcome:  memory.SubmitOutcomeUnknown,
			contains: []string{phraseOutcomeUnknown},
			absent:   []string{"rejected", "safe to resubmit"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			submitter := &fakeSubmitter{outcome: tt.outcome, err: tt.err}
			tool := NewAddMemoryTool(submitter, testLimits())

			out, err := tool.Call(mainScopeCtx(t, 5), `{"name":"n","text":"t"}`)
			require.Len(t, submitter.calls, 1)
			episodeUUID := submitter.calls[0].UUID
			require.NotEmpty(t, episodeUUID)

			switch tt.outcome {
			case memory.SubmitAccepted:
				require.NoError(t, err)
				var doc struct {
					Accepted bool   `json:"accepted"`
					UUID     string `json:"uuid"`
					Note     string `json:"note"`
				}
				require.NoError(t, json.Unmarshal([]byte(out), &doc))
				assert.True(t, doc.Accepted)
				assert.Equal(t, episodeUUID, doc.UUID)
				assert.Equal(t, noteAcceptedNoVisibility, doc.Note)
			default:
				require.Error(t, err)
				assert.Empty(t, out)
				for _, want := range tt.contains {
					assert.Contains(t, err.Error(), want)
				}
				for _, banned := range tt.absent {
					assert.NotContains(t, err.Error(), banned)
				}
				if tt.outcome == memory.SubmitOutcomeUnknown {
					assert.Contains(t, err.Error(), episodeUUID, "the unknown branch must carry the UUID")
				}
			}
		})
	}
}

// TestAddMemoryNotAcceptedDetailIsBounded pins the model-facing bound on
// an oversized refusal detail: the operation, outcome, and recovery
// guidance survive while the interpolated storage text is clipped inside
// the error budget.
func TestAddMemoryNotAcceptedDetailIsBounded(t *testing.T) {
	oversized := fmt.Errorf("storage refused: %s", strings.Repeat("x", 5000))
	tool := NewAddMemoryTool(&fakeSubmitter{outcome: memory.SubmitNotAccepted, err: oversized}, testLimits())

	_, err := tool.Call(mainScopeCtx(t, 5), `{"name":"n","text":"t"}`)
	require.Error(t, err)
	msg := err.Error()
	assert.Contains(t, msg, "add_memory")
	assert.Contains(t, msg, phraseNotAccepted)
	assert.Contains(t, msg, "not recorded")
	assert.Contains(t, msg, "...[truncated]")
	assert.Less(t, len(msg), 800, "template plus the 512-byte detail cap keeps the whole error well under the 5000-byte input")
	assert.True(t, utf8.ValidString(msg))
}

// TestAddMemoryScopeGuardBlocksSubmit pins the guard-before-seam order
// end to end: a non-main scope never reaches Submit.
func TestAddMemoryScopeGuardBlocksSubmit(t *testing.T) {
	submitter := &fakeSubmitter{outcome: memory.SubmitAccepted}
	tool := NewAddMemoryTool(submitter, testLimits())

	leafCtx := requeststate.WithToolScope(mainScopeCtx(t, 5), requeststate.ScopeSubagentLeaf)
	_, err := tool.Call(leafCtx, `{"name":"n","text":"t"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "add_memory rejected")
	assert.Empty(t, submitter.calls)
}

// TestAddMemoryReferenceTimeValidation pins the boundary-stage contract:
// every malformed reference_time shape rejects before the submit seam, and
// absent and explicit null are the same not-supplied state.
func TestAddMemoryReferenceTimeValidation(t *testing.T) {
	rejects := []struct {
		name  string
		value string
		errIn string
	}{
		{name: "empty string", value: `""`, errIn: `reference_time "" is not a valid timestamp`},
		{name: "garbage", value: `"garbage"`, errIn: `reference_time "garbage" is not a valid timestamp`},
		{name: "json number", value: `123`, errIn: "must be a JSON string"},
		{name: "json boolean", value: `true`, errIn: "must be a JSON string"},
		{name: "zero-time sentinel", value: `"0001-01-01T00:00:00Z"`, errIn: "reserved zero time"},
		{name: "bare offset", value: `"2026-01-02T03:04:05+05"`, errIn: "not a valid timestamp"},
		{name: "ten fraction digits", value: `"2026-01-02T03:04:05.1234567890"`, errIn: "not a valid timestamp"},
	}
	for _, tt := range rejects {
		t.Run(tt.name, func(t *testing.T) {
			submitter := &fakeSubmitter{outcome: memory.SubmitAccepted}
			tool := NewAddMemoryTool(submitter, testLimits())
			input := fmt.Sprintf(`{"name":"n","text":"t","reference_time":%s}`, tt.value)
			_, err := tool.Call(mainScopeCtx(t, 42), input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "reference_time")
			assert.Contains(t, err.Error(), tt.errIn)
			assert.Empty(t, submitter.calls, "no rejection may reach the submit seam")
		})
	}

	t.Run("absent and explicit null submit with nil reference", func(t *testing.T) {
		for _, input := range []string{
			`{"name":"n","text":"t"}`,
			`{"name":"n","text":"t","reference_time":null}`,
		} {
			submitter := &fakeSubmitter{outcome: memory.SubmitAccepted}
			tool := NewAddMemoryTool(submitter, testLimits())
			_, err := tool.Call(mainScopeCtx(t, 42), input)
			require.NoError(t, err)
			require.Len(t, submitter.calls, 1)
			assert.Nil(t, submitter.calls[0].ReferenceTime, "absent key and explicit null both mean not supplied")
		}
	})
}

// TestAddMemoryReferenceTimeSubmitMapping pins the happy path: a valid
// backdated instant crosses to SubmitRequest.ReferenceTime UTC and
// microsecond-truncated, and the ack JSON keeps its shape.
func TestAddMemoryReferenceTimeSubmitMapping(t *testing.T) {
	submitter := &fakeSubmitter{outcome: memory.SubmitAccepted}
	tool := NewAddMemoryTool(submitter, testLimits())
	input := `{"name":"n","text":"t","reference_time":"2024-05-06 07:08:09.1234567+01:00"}`

	out, err := tool.Call(mainScopeCtx(t, 9), input)
	require.NoError(t, err)

	require.Len(t, submitter.calls, 1)
	call := submitter.calls[0]
	require.NotNil(t, call.ReferenceTime)
	want := time.Date(2024, 5, 6, 6, 8, 9, 123456000, time.UTC)
	assert.True(t, call.ReferenceTime.Equal(want),
		"got %s, want %s", call.ReferenceTime.Format(time.RFC3339Nano), want.Format(time.RFC3339Nano))
	assert.Equal(t, time.UTC, call.ReferenceTime.Location())
	assert.Zero(t, call.ReferenceTime.Nanosecond()%int(time.Microsecond))

	var doc struct {
		Accepted bool   `json:"accepted"`
		UUID     string `json:"uuid"`
		Note     string `json:"note"`
	}
	require.NoError(t, json.Unmarshal([]byte(out), &doc))
	assert.True(t, doc.Accepted)
	assert.Equal(t, call.UUID, doc.UUID, "the ack keeps carrying the fresh UUID")
	assert.Equal(t, noteAcceptedNoVisibility, doc.Note)
}
