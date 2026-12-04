// Package sendmessage queues ordinary messages for the current interactive chat.
package sendmessage

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

const Name = "send_message"

type Sender func(context.Context, string) error
type senderKey struct{}

func Bind(ctx context.Context, sender Sender) context.Context {
	return context.WithValue(ctx, senderKey{}, sender)
}
func Consume(ctx context.Context) (context.Context, Sender) {
	sender, _ := ctx.Value(senderKey{}).(Sender)
	return Bind(ctx, nil), sender
}

type Tool struct{}

func New() *Tool           { return &Tool{} }
func (*Tool) Name() string { return Name }
func (*Tool) Description() string {
	return "Queue a brief update in the current chat without ending the active task. During multi-step or long-running tool work, proactively share useful progress, findings, changes of approach, or blockers without waiting to be asked. Continue working after the call. Avoid per-call narration. Keep the final answer complete, but do not copy intermediate messages into it. Success means queued, not confirmed delivery. Repeated calls send repeated messages; do not resend merely because delivery is unconfirmed"
}
func (t *Tool) GetOpenAISchema() llms.Tool {
	return llms.Tool{Type: "function", Function: &llms.FunctionDefinition{Name: Name, Description: t.Description(), Strict: true, Parameters: map[string]interface{}{"type": "object", "properties": map[string]interface{}{"text": map[string]interface{}{"type": "string"}}, "required": []string{"text"}, "additionalProperties": false}}}
}
func (*Tool) HasRequestScopedState() bool { return false }
func (*Tool) ValidateParameters(params map[string]interface{}) error {
	text, ok := params["text"].(string)
	if len(params) != 1 || !ok || strings.TrimSpace(text) == "" {
		return fmt.Errorf("send_message requires only a nonblank text string; correct the arguments and try again")
	}
	return nil
}
func (t *Tool) Call(ctx context.Context, input string) (string, error) {
	var params map[string]interface{}
	decoder := json.NewDecoder(strings.NewReader(input))
	if err := decoder.Decode(&params); err != nil {
		return "", fmt.Errorf("send_message arguments must be a JSON object with text; correct the JSON: %w", err)
	}
	var trailing interface{}
	if err := decoder.Decode(&trailing); err != io.EOF {
		return "", fmt.Errorf("send_message accepts one JSON object; remove trailing data and try again")
	}
	if err := t.ValidateParameters(params); err != nil {
		return "", err
	}
	sender, _ := ctx.Value(senderKey{}).(Sender)
	if sender == nil {
		return "", fmt.Errorf("send_message is available only in an interactive main-chat turn; return the message to the parent instead")
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("send_message canceled before queue acceptance; do not retry in this canceled turn: %w", err)
	}
	if err := sender(ctx, params["text"].(string)); err != nil {
		return "", fmt.Errorf("send_message could not queue the message; check the delivery error before retrying: %w", err)
	}
	return `{"status":"queued"}`, nil
}
