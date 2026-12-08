// Package sendsticker queues stickers for the current interactive chat.
package sendsticker

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/stickers"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

const Name = "send_sticker"

type Sender func(context.Context, string) error
type senderKey struct{}

func Bind(ctx context.Context, sender Sender) context.Context {
	return context.WithValue(ctx, senderKey{}, sender)
}
func Consume(ctx context.Context) (context.Context, Sender) {
	sender, _ := ctx.Value(senderKey{}).(Sender)
	return Bind(ctx, nil), sender
}

type Tool struct{ catalog *stickers.Catalog }

func New(catalog *stickers.Catalog) *Tool { return &Tool{catalog: catalog} }
func (*Tool) Name() string                { return Name }
func (*Tool) Description() string {
	return "Send a sticker in the current chat by choosing a contextual emoji, or when the user requests one. Choose from available emoji if a call reports no match. Success means queued, not confirmed delivery. Repeated calls send repeated stickers; do not resend merely because delivery is unconfirmed."
}
func (t *Tool) GetOpenAISchema() llms.Tool {
	return llms.Tool{Type: "function", Function: &llms.FunctionDefinition{Name: Name, Description: t.Description(), Strict: true, Parameters: map[string]interface{}{"type": "object", "properties": map[string]interface{}{"emoji": map[string]interface{}{"type": "string"}}, "required": []string{"emoji"}, "additionalProperties": false}}}
}
func (*Tool) HasRequestScopedState() bool { return false }
func (*Tool) ValidateParameters(params map[string]interface{}) error {
	emoji, ok := params["emoji"].(string)
	if len(params) != 1 || !ok || strings.TrimSpace(emoji) == "" {
		return fmt.Errorf("send_sticker requires only a nonblank emoji string; correct the arguments and try again")
	}
	return nil
}
func (t *Tool) Call(ctx context.Context, input string) (string, error) {
	var params map[string]interface{}
	decoder := json.NewDecoder(strings.NewReader(input))
	if err := decoder.Decode(&params); err != nil {
		return "", fmt.Errorf("send_sticker arguments must be a JSON object with emoji; correct the JSON: %w", err)
	}
	var trailing interface{}
	if err := decoder.Decode(&trailing); err != io.EOF {
		return "", fmt.Errorf("send_sticker accepts one JSON object; remove trailing data and try again")
	}
	if err := t.ValidateParameters(params); err != nil {
		return "", err
	}
	sender, _ := ctx.Value(senderKey{}).(Sender)
	if sender == nil {
		return "", fmt.Errorf("send_sticker is available only in an interactive main-chat turn; return the sticker request to the parent instead")
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("send_sticker canceled before queue acceptance; do not retry in this canceled turn: %w", err)
	}
	fileID, err := t.catalog.Pick(params["emoji"].(string))
	if err != nil {
		return "", err
	}
	if err := sender(ctx, fileID); err != nil {
		return "", fmt.Errorf("send_sticker could not queue the sticker; check the delivery error before retrying: %w", err)
	}
	return `{"status":"queued"}`, nil
}
