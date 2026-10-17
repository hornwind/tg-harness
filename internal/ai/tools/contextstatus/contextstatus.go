// Package contextstatus provides the stateless registry adapter for the
// context_status tool. All mutable state lives on the execution-bound
// tracker from pkg/contextstatus, read from the call context.
package contextstatus

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Tool is the stateless registry adapter. It holds no fields: every Call
// resolves the execution-bound tracker and formats that tracker's current
// snapshot.
type Tool struct{}

// New creates the context status tool adapter.
func New() *Tool { return &Tool{} }

// Name returns the tool name shared with every injection seam.
func (t *Tool) Name() string { return contextstatus.ToolName }

// Description returns the tool description for AI understanding.
func (t *Tool) Description() string {
	return "Reports this execution's context utilization (percentage, used tokens, capacity) based on the latest model response. Takes no arguments."
}

// GetOpenAISchema returns the OpenAI function calling schema: a no-argument
// tool whose parameters are an empty object.
func (t *Tool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type":       "object",
				"properties": map[string]interface{}{},
			},
		},
	}
}

// ValidateParameters accepts the empty object and ignores extra keys: the
// tool takes no arguments and no caller-supplied identifiers.
func (t *Tool) ValidateParameters(params map[string]interface{}) error { return nil }

// HasRequestScopedState is false: the adapter is stateless, mirroring the
// registry precedent for shared tools.
func (t *Tool) HasRequestScopedState() bool { return false }

// Call reads the execution-bound tracker once and formats one coherent
// snapshot. Input is ignored: no caller-supplied identifiers or numeric
// overrides are accepted. A usable-percentage result acknowledges its exact
// observation as the last action before returning; unavailable results and
// the unbound case are normal successful results that never acknowledge.
func (t *Tool) Call(ctx context.Context, input string) (string, error) {
	tracker, ok := contextstatus.FromContext(ctx)
	if !ok {
		return "Context usage unavailable: execution context is not bound to this invocation.", nil
	}
	snap := tracker.Snapshot()
	if !snap.UsedValid {
		return "Context usage unavailable: the latest model response did not provide a valid token count.", nil
	}
	if !snap.CapacityValid {
		return fmt.Sprintf("Context usage: %s tokens; percentage unavailable because this execution has no configured context capacity.", groupDigits(snap.UsedTokens)), nil
	}
	text := fmt.Sprintf("Context usage: %.1f%% (%s / %s tokens), based on this execution's latest model response.",
		snap.Utilization*100, groupDigits(snap.UsedTokens), groupDigits(snap.Capacity))
	tracker.Acknowledge(snap)
	return text, nil
}

// groupDigits renders 72400 as "72,400".
func groupDigits(n int64) string {
	digits := strconv.FormatInt(n, 10)
	first := len(digits) % 3
	var b strings.Builder
	if first > 0 {
		b.WriteString(digits[:first])
	}
	for i := first; i < len(digits); i += 3 {
		if b.Len() > 0 {
			b.WriteByte(',')
		}
		b.WriteString(digits[i : i+3])
	}
	return b.String()
}
