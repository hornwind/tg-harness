package delegatetask_test

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const imageGenerationWiringMarker = "IMAGE_GENERATION_FORK_EXECUTED"

func wiringForkCtx(t *testing.T, backendName string) context.Context {
	t.Helper()
	backend, err := core.GetBackendRegistry().GetBackend(backendName)
	require.NoError(t, err)
	return core.WithToolBackend(wiringLeafCtx(), backend, backend.GetScaledParameters(0))
}

// forkRecordingProvider is the real executor with call recording in front of
// tool execution. image_generation returns a marker instead of starting a
// real billed generation; any other name that reaches it is unexpected.
type forkRecordingProvider struct {
	*tools.ToolExecutor
	mu    sync.Mutex
	calls []string
}

func (p *forkRecordingProvider) ProcessToolCall(_ context.Context, tc llms.ToolCall) (interface{}, error) {
	name := tc.FunctionCall.Name
	p.mu.Lock()
	p.calls = append(p.calls, name)
	p.mu.Unlock()
	if name == "image_generation" {
		return imageGenerationWiringMarker, nil
	}
	return nil, fmt.Errorf("unexpected tool %q reached the recording provider", name)
}

func (p *forkRecordingProvider) observedCalls() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]string(nil), p.calls...)
}

// TestDelegateTaskForkExecutesImageGenerationDirectly drives the production
// Call path with a real fork construction. The full schema array keeps
// image_generation for prompt-prefix parity, the fork guard's effective list
// lets a direct image_generation call reach the wrapped executor, and another
// excluded name is still rejected before execution.
func TestDelegateTaskForkExecutesImageGenerationDirectly(t *testing.T) {
	wiringSetupConfig(t)
	bucket := &catalogBucket{messages: []*models.Message{{Role: "user", Text: "history-marker"}}}
	repo := &catalogRepo{bucket: bucket}
	executor := newCatalogExecutor(t, repo, "image_generation")
	provider := &forkRecordingProvider{ToolExecutor: executor}
	tool := delegatetask.NewDelegateTaskTool(provider)

	const parentName = "fork-image-exposure"
	requests := newWiringLeafServer(t, parentName, 200000,
		fmt.Sprintf(wiringToolCallBody, "call-image", "image_generation", 2000),
		fmt.Sprintf(wiringToolCallBody, "call-send", "send_message", 2000),
		fmt.Sprintf(wiringPlainBody, 2000),
	)
	ctx := wiringForkCtx(t, parentName)
	replacement := newWiringLeafServer(t, parentName, 100000, fmt.Sprintf(wiringPlainBody, 2000))

	out, err := tool.Call(ctx, `{"prompt": "fork image exposure", "fork_context": true}`)
	require.NoError(t, err)
	assert.Equal(t, "leaf done", out)
	assert.Empty(t, replacement(), "the fork must keep the original backend after re-registration")

	bodies := requests()
	require.Len(t, bodies, 3, "the leaf must execute two tool calls and one final answer")

	forkHistory := false
	for _, message := range decodeWire(t, bodies[0]) {
		if strings.Contains(message.Content, "history-marker") {
			forkHistory = true
		}
	}
	assert.True(t, forkHistory, "the run must be a real fork carrying the chat history, not the isolated fallback")
	assert.Contains(t, bodies[0], "image_generation", "fork keeps the full schema array for prefix parity")

	assert.Equal(t, []string{"image_generation"}, provider.observedCalls(),
		"only the authorized tool may reach the wrapped executor")
	assert.Contains(t, bodies[1], imageGenerationWiringMarker,
		"the direct image_generation result must return to the leaf")

	assert.Contains(t, bodies[2], "send_message")
	assert.Contains(t, bodies[2], "not available inside a subagent session",
		"other excluded names must still be rejected by the fork guard")
}
