package delegatetask

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// Parent describes the actual generation. Its declarations are immutable.
type Parent struct {
	Tools           []llms.Tool
	Backend         *core.Backend
	Sampling        core.ScaledParameters
	ReplayReasoning bool
	Catalog         string
	// Intercept accounts for orchestration dispatches, including descendants.
	// Its presence also marks the execution as isolated-only.
	Intercept func(callID string, args DelegateTaskInput, invoke func() (string, error)) (string, error)
}

type execution struct {
	parent     Parent
	restricted lightweight.ToolExecutor
	excluded   []string
	identity   string
}

type boundExecutor struct {
	*execution
	history     []llms.MessageContent
	composition ctxbuild.Composition
}

func NewExecutionExecutor(parent Parent, restricted lightweight.ToolExecutor) lightweight.ToolExecutor {
	return &execution{parent: parent, restricted: restricted}
}

func BindChatRound(parent Parent, restricted lightweight.ToolExecutor, history []llms.MessageContent, c ctxbuild.Composition) lightweight.ToolExecutor {
	return &boundExecutor{execution: &execution{parent: parent, restricted: restricted}, history: history[:len(history):len(history)], composition: c}
}

func (e *execution) BindToolRound(r lightweight.ToolRound) lightweight.ToolExecutor {
	c := ctxbuild.Composition{ProtectedStatic: r.ProtectedPrefix}
	if r.ProtectedPrefix >= 0 && r.ProtectedPrefix <= len(r.History) {
		c.EligibleInherited = len(r.History) - r.ProtectedPrefix
	}
	b := &boundExecutor{execution: e, history: r.History[:len(r.History):len(r.History)], composition: c}
	if len(e.excluded) > 0 {
		return lightweight.NewSubagentGuard(b, e.excluded, e.identity)
	}
	return b
}

func (e *execution) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	return e.BindToolRound(lightweight.ToolRound{}).ProcessToolCall(ctx, tc)
}

func (p Parent) allows(name string) bool {
	return name != "" && slices.ContainsFunc(p.Tools, func(t llms.Tool) bool {
		return t.Function != nil && t.Function.Name == name && (t.Type == "function" || t.Type == "")
	})
}

func (b *boundExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	if b.restricted == nil || tc.FunctionCall == nil || !b.parent.allows(tc.FunctionCall.Name) {
		return nil, errors.New("tool unavailable in this execution; choose a declared tool or continue locally")
	}
	if tc.FunctionCall.Name != "delegate_task" {
		return b.restricted.ProcessToolCall(ctx, tc)
	}
	t := delegateTaskTool{bound: b, getLoader: agents.GetLoader}
	raw, err := t.call(ctx, tc.ID, tc.FunctionCall.Arguments)
	if err != nil {
		return nil, fmt.Errorf("tool execution failed: %w", err)
	}
	if json.Valid([]byte(raw)) {
		dec := json.NewDecoder(strings.NewReader(raw))
		dec.UseNumber()
		var value any
		if err := dec.Decode(&value); err == nil {
			return value, nil
		}
	}
	return raw, nil
}
