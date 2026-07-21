package msghandler

import (
	"encoding/binary"
	"encoding/json"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools/contextcompaction"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
)

// Compile-time check: the rewritten CompactContextWithPinnedMemory must
// still satisfy the ContextCompactor interface consumed by the
// context_compaction tool.
var _ contextcompaction.ContextCompactor = (*MessageHandler)(nil)

func TestFilterToolCallMessages(t *testing.T) {
	partsJSON, _ := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})

	messages := []*models.Message{
		{Role: "user", Text: "hello"},
		{Role: "assistant", Text: "searching...", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
		{Role: "assistant", Text: "results are here"},
		{Role: "user", Text: "thanks"},
	}

	filtered := filterToolCallMessages(messages)
	assert.Len(t, filtered, 3)
	assert.Equal(t, "user", filtered[0].Role)
	assert.Equal(t, "assistant", filtered[1].Role)
	assert.Equal(t, "user", filtered[2].Role)
}

func TestFilterToolCallMessages_AllToolCalls(t *testing.T) {
	partsJSON, _ := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})
	messages := []*models.Message{
		{Role: "assistant", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
	}

	filtered := filterToolCallMessages(messages)
	assert.Empty(t, filtered)
}

func TestFilterToolCallMessages_PreservesTail(t *testing.T) {
	partsJSON, _ := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})

	allMessages := []*models.Message{
		{Role: "user", Text: "question"},
		{Role: "assistant", Text: "using tool", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
		{Role: "assistant", Text: "tool result summary"},
		{Role: "user", Text: "follow-up"},
		{Role: "assistant", Text: "another tool call", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
		{Role: "assistant", Text: "final answer"},
	}

	compactionContext := allMessages[:4]
	contextTail := allMessages[4:]

	filteredHead := filterToolCallMessages(compactionContext)

	assert.Len(t, filteredHead, 2)
	assert.Equal(t, "user", filteredHead[0].Role)
	assert.Equal(t, "assistant", filteredHead[1].Role)
	assert.Empty(t, filteredHead[1].ToolCalls)

	assert.Len(t, contextTail, 4)
	assert.Equal(t, "user", contextTail[0].Role)
	assert.NotEmpty(t, contextTail[1].ToolCalls)
	assert.Equal(t, "tool", contextTail[2].Role)
	assert.Equal(t, "assistant", contextTail[3].Role)
}

func TestTrimLeadingToolResponses(t *testing.T) {
	tests := []struct {
		name     string
		input    []*models.Message
		wantLen  int
		wantRole string // first element's role, empty means expect empty slice
	}{
		{
			name:    "nil input returns empty slice",
			input:   nil,
			wantLen: 0,
		},
		{
			name:    "empty slice returns empty slice",
			input:   []*models.Message{},
			wantLen: 0,
		},
		{
			name: "no tool messages returns full slice",
			input: []*models.Message{
				{Role: "user", Text: "hello"},
				{Role: "assistant", Text: "hi"},
				{Role: "user", Text: "bye"},
			},
			wantLen:  3,
			wantRole: "user",
		},
		{
			name: "all tool messages returns empty slice",
			input: []*models.Message{
				{Role: "tool", Text: "result1"},
				{Role: "tool", Text: "result2"},
				{Role: "tool", Text: "result3"},
			},
			wantLen: 0,
		},
		{
			name: "leading tool messages trimmed",
			input: []*models.Message{
				{Role: "tool", Text: "orphan1"},
				{Role: "tool", Text: "orphan2"},
				{Role: "assistant", Text: "response"},
				{Role: "user", Text: "follow-up"},
			},
			wantLen:  2,
			wantRole: "assistant",
		},
		{
			name: "compaction split scenario",
			input: []*models.Message{
				{Role: "tool", Text: ""},
				{Role: "tool", Text: ""},
				{Role: "assistant", Text: "result"},
				{Role: "user", Text: "follow-up"},
			},
			wantLen:  2,
			wantRole: "assistant",
		},
		{
			name:    "single tool message returns empty slice",
			input:   []*models.Message{{Role: "tool", Text: "result"}},
			wantLen: 0,
		},
		{
			name:     "single non-tool message returns it",
			input:    []*models.Message{{Role: "user", Text: "hello"}},
			wantLen:  1,
			wantRole: "user",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := trimLeadingToolResponses(tt.input)

			assert.Len(t, result, tt.wantLen)
			if tt.wantLen > 0 {
				assert.Equal(t, tt.wantRole, result[0].Role)
			} else {
				assert.Empty(t, result)
				assert.NotNil(t, result)
			}
		})
	}
}

// The percentage guard runs before any storage access, so a zero-value
// MessageHandler is sufficient to exercise it.
func TestContextCompaction_PercentageGuard(t *testing.T) {
	tests := []struct {
		name       string
		percentage int
	}{
		{name: "zero", percentage: 0},
		{name: "negative", percentage: -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mh := &MessageHandler{}
			err := mh.contextCompaction(t.Context(), 1, tt.percentage)
			assert.EqualError(t, err, "percentage cannot be zero or negative")
		})
	}
}

// On empty history the rewritten method must short-circuit before any
// write fires: pinned memory is not set and compaction does not run.
func TestCompactContextWithPinnedMemory_EmptyHistoryShortCircuit(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer repo.Close()

	mh := &MessageHandler{storage: repo}
	chatID := int64(123456)

	err = mh.CompactContextWithPinnedMemory(t.Context(), chatID, "remember this")
	require.NoError(t, err)

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)
	pinned, err := ctxBkt.Get(pinnedMemoryKey)
	require.NoError(t, err)
	assert.Empty(t, pinned)
}

// Seeds a history short enough that PrepareCompaction yields an empty
// Head (len(history)*percentage/100 == 0), so summarizeMessages is never
// reached and no real LLM is invoked. Asserts the deterministic post-state
// written by ctxbuild.CommitCompaction against a real temp bbolt repo.
func TestContextCompaction_EmptyHeadPostState(t *testing.T) {
	origCfg := config.GetConfig()
	defer config.SetConfig(origCfg)
	config.SetConfig(&config.Config{
		CharacterName: "TestBot",
		AgentsDir:     t.TempDir(),
	})

	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer repo.Close()

	chatID := int64(789012)
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)

	require.NoError(t, ctxBkt.StoreMessages("", []models.Message{
		{Role: "user", Text: "hello", Username: "tester"},
	}))

	mh := &MessageHandler{storage: repo}
	err = mh.contextCompaction(t.Context(), chatID, 75)
	require.NoError(t, err)

	lengthBytes, err := ctxBkt.Get(contextLengthKey)
	require.NoError(t, err)
	require.Len(t, lengthBytes, 8)
	assert.Equal(t, uint64(512), binary.BigEndian.Uint64(lengthBytes))

	skillsBytes, err := ctxBkt.Get("loaded_skills")
	require.NoError(t, err)
	assert.Empty(t, skillsBytes)

	compactedBytes, err := ctxBkt.Get(compactedContextKey)
	require.NoError(t, err)
	assert.Empty(t, compactedBytes)

	// Live history must equal plan.Tail: the single seeded user message,
	// preserved through StoreAndSwitchContext's JSON round-trip.
	liveMsgs, err := ctxBkt.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, liveMsgs, 1)
	assert.Equal(t, "user", liveMsgs[0].Role)
	assert.Equal(t, "hello", liveMsgs[0].Text)

	// Rules SHA is written last: hex-encoded SHA-256 of the (here empty)
	// rule set. Assert presence and the fixed hex length, not the value.
	rulesSHABytes, err := ctxBkt.Get(ctxbuild.KeyRulesSHA)
	require.NoError(t, err)
	assert.NotEmpty(t, rulesSHABytes)
	assert.Len(t, rulesSHABytes, 64)
}
