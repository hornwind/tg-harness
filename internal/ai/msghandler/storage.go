package msghandler

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// stagedResult is one linked tool outcome row waiting to be encoded.
type stagedResult struct {
	metadata models.Message
	callID   string
	name     string
	output   string
	isError  *bool
}

// stagedGeneration is one accepted assistant generation and its results.
type stagedGeneration struct {
	metadata  models.Message
	native    json.RawMessage
	synthetic []messagestorage.SyntheticCall
	results   []stagedResult
}

// turnStage collects accepted generations and known tool outcomes for one
// main turn. Nothing is written until the complete batch validates.
type turnStage struct {
	composition ctxbuild.Composition
	prefixLen   int
	origin      messagestorage.Origin
	groups      []*stagedGeneration
}

func newTurnStage(origin messagestorage.Origin) *turnStage {
	return &turnStage{origin: origin}
}

func stagedMetadata() models.Message {
	character := ""
	if cfg := config.GetConfig(); cfg != nil {
		character = cfg.CharacterName
	}
	return models.Message{
		Username:  character,
		Timestamp: time.Now().Format(time.RFC1123Z),
	}
}

// acceptChoice validates the provider capture before application changes
// touch the response and stages the generation once.
func (s *turnStage) acceptChoice(choice *llms.ContentChoice) (*stagedGeneration, error) {
	if choice == nil {
		return nil, fmt.Errorf("cannot accept generation: response choice is nil")
	}
	if choice.NativeCaptureError != nil {
		return nil, fmt.Errorf("cannot accept generation: native response capture failed: %v", choice.NativeCaptureError)
	}
	if len(choice.NativeMessage) == 0 || string(choice.NativeMessage) == "null" {
		return nil, fmt.Errorf("cannot accept generation: native response capture is missing")
	}
	native := bytes.Clone(choice.NativeMessage)
	metadata := stagedMetadata()
	record, err := messagestorage.NewGeneration(metadata, s.origin, []json.RawMessage{native}, nil)
	if err != nil {
		return nil, fmt.Errorf("cannot accept generation: native response capture is invalid: %w", err)
	}
	projected, err := messagestorage.Project(record)
	if err != nil {
		return nil, fmt.Errorf("cannot accept generation: native response capture is not representable in Chat: %w", err)
	}
	if err := matchNativeChoice(projected, choice); err != nil {
		return nil, err
	}
	generation := &stagedGeneration{metadata: metadata, native: native}
	s.groups = append(s.groups, generation)
	return generation, nil
}

func matchNativeChoice(projected llms.MessageContent, choice *llms.ContentChoice) error {
	var text strings.Builder
	for _, part := range projected.Parts {
		if value, ok := part.(llms.TextContent); ok {
			text.WriteString(value.Text)
		}
	}
	if text.String() != choice.Content {
		return fmt.Errorf("cannot accept generation: native response capture content does not match the accepted response")
	}
	if projected.ReasoningContent != choice.ReasoningContent {
		return fmt.Errorf("cannot accept generation: native response capture reasoning does not match the accepted response")
	}
	var calls []llms.ToolCall
	for _, part := range projected.Parts {
		if call, ok := part.(llms.ToolCall); ok {
			calls = append(calls, call)
		}
	}
	if len(calls) != len(choice.ToolCalls) {
		return fmt.Errorf("cannot accept generation: native response capture tool calls do not match the accepted response")
	}
	for i := range calls {
		want := choice.ToolCalls[i]
		if want.FunctionCall == nil || calls[i].FunctionCall == nil {
			return fmt.Errorf("cannot accept generation: native response capture tool call %d is incomplete", i)
		}
		if calls[i].ID != want.ID || calls[i].Type != want.Type ||
			calls[i].FunctionCall.Name != want.FunctionCall.Name ||
			calls[i].FunctionCall.Arguments != want.FunctionCall.Arguments {
			return fmt.Errorf("cannot accept generation: native response capture tool call %d does not match the accepted response", i)
		}
	}
	return nil
}

func (g *stagedGeneration) addSynthetic(call llms.ToolCall, source string) error {
	if call.FunctionCall == nil || call.ID == "" || call.FunctionCall.Name == "" {
		return fmt.Errorf("synthetic tool call is incomplete")
	}
	g.synthetic = append(g.synthetic, messagestorage.SyntheticCall{
		CallID:    call.ID,
		Name:      call.FunctionCall.Name,
		Arguments: call.FunctionCall.Arguments,
		Source:    source,
	})
	return nil
}

func (g *stagedGeneration) addResult(callID, name, output string, isError *bool) {
	g.results = append(g.results, stagedResult{
		metadata: stagedMetadata(),
		callID:   callID,
		name:     name,
		output:   output,
		isError:  isError,
	})
}

func (s *turnStage) build() ([]models.Message, error) {
	var out []models.Message
	for gi, generation := range s.groups {
		record, err := messagestorage.NewGeneration(
			generation.metadata,
			s.origin,
			[]json.RawMessage{generation.native},
			generation.synthetic,
		)
		if err != nil {
			return nil, fmt.Errorf("generation %d: %w", gi, err)
		}
		out = append(out, record)
		for ri, result := range generation.results {
			row, err := messagestorage.NewToolResult(
				result.metadata,
				result.callID,
				result.name,
				result.output,
				result.isError,
			)
			if err != nil {
				return nil, fmt.Errorf("generation %d result %d: %w", gi, ri, err)
			}
			out = append(out, row)
		}
	}
	return out, nil
}

// validateMessageBatch rejects incomplete or malformed logical groups before
// any single batch write.
func validateMessageBatch(messages []models.Message) error {
	if len(messages) == 0 {
		return nil
	}
	if _, err := messagestorage.ValidateAndAdjustSplit(messages, len(messages)); err != nil {
		return fmt.Errorf("message batch is not a valid logical history: %w", err)
	}
	return nil
}

// attributedVisibleText builds safe summarizer input from the shared
// projection: attribution, visible text, related text, reply context, calls
// and results, without stored instructions or private reasoning.
func attributedVisibleText(msg *models.Message) (string, error) {
	if msg == nil {
		return "", nil
	}
	var visible string
	if len(msg.StorageRecord) == 0 && len(msg.ToolCalls) == 0 && msg.Role == "tool" {
		// A prepared summarization input row carries already-projected text
		// with a tool role and no stored tool-call linkage.
		visible = msg.Text
	} else {
		var err error
		visible, err = messagestorage.VisibleText(*msg)
		if err != nil {
			return "", err
		}
	}
	var builder strings.Builder
	if msg.Timestamp != "" {
		fmt.Fprintf(&builder, "<timestamp>%s</timestamp>\n", msg.Timestamp)
	}
	if msg.Username != "" {
		fmt.Fprintf(&builder, "<username>%s</username>\n", msg.Username)
	}
	builder.WriteString(visible)
	builder.WriteString("\n---\n")
	return builder.String(), nil
}

func configReplyPrompt() string {
	if cfg := config.GetConfig(); cfg != nil {
		return cfg.ReplyAnswerPrompt
	}
	return ""
}

func configCooldownPrompt() string {
	if cfg := config.GetConfig(); cfg != nil {
		return cfg.CooldownAnswerPrompt
	}
	return ""
}

// splitIncomingInstructions separates the explicit creation instruction from
// an automatic cooldown answering prompt supplied at creation.
func splitIncomingInstructions(carriage *models.Carriage) (durable, requestBase string) {
	if carriage == nil || carriage.Msg == nil {
		return "", ""
	}
	explicit := carriage.Msg.Instructions
	if carriage.MsgType == models.MsgTypeSummary {
		cooldown := configCooldownPrompt()
		if cooldown != "" && explicit == cooldown {
			return "", cooldown
		}
	}
	return explicit, explicit
}

func durableIncomingMessage(carriage *models.Carriage) models.Message {
	out := *carriage.Msg
	explicit, _ := splitIncomingInstructions(carriage)
	out.Instructions = explicit
	return out
}

func incomingRequestInstructions(carriage *models.Carriage) string {
	_, base := splitIncomingInstructions(carriage)
	return fmt.Sprintf("%s\n%s", base, configReplyPrompt())
}

// renderIncomingText matches the established metadata rendering for the
// fresh request copy, and appends reply_context once beside the user text.
func renderIncomingText(msg *models.Message, instructions string) string {
	var builder strings.Builder
	character := ""
	if cfg := config.GetConfig(); cfg != nil {
		character = cfg.CharacterName
	}
	if msg.Role != "assistant" && msg.RelatedMsg != "" {
		fmt.Fprintf(&builder, "<related_message>\n%s\n</related_message>\n", msg.RelatedMsg)
		builder.WriteString("\n---\n")
	}
	if msg.Role != "assistant" && strings.TrimSpace(instructions) != "" {
		fmt.Fprintf(&builder, "<instructions>%s</instructions>\n", instructions)
	}
	if msg.Role != "assistant" && msg.Timestamp != "" {
		fmt.Fprintf(&builder, "<timestamp>%s</timestamp>\n", msg.Timestamp)
	}
	if msg.Role != "assistant" && msg.Username != "" && character != msg.Username {
		fmt.Fprintf(&builder, "<username>%s</username>\n", msg.Username)
	}
	if msg.Text != "" {
		builder.WriteString(msg.Text)
	}
	if msg.Role != "assistant" && strings.TrimSpace(msg.ReplyContext) != "" {
		current := builder.String()
		if builder.Len() > 0 && !strings.HasSuffix(current, "\n") {
			builder.WriteByte('\n')
		}
		fmt.Fprintf(&builder, "<reply_context>\n%s\n</reply_context>", msg.ReplyContext)
	}
	return builder.String()
}

type accumulationTurnKey struct{}

// accumulationTurn carries the private expectation for the final atomic
// history append and acknowledgment stage transition.
type accumulationTurn struct {
	expected  []byte
	committed []byte
}

func withAccumulationTurn(ctx context.Context, turn *accumulationTurn) context.Context {
	return context.WithValue(ctx, accumulationTurnKey{}, turn)
}

func accumulationTurnFrom(ctx context.Context) *accumulationTurn {
	turn, _ := ctx.Value(accumulationTurnKey{}).(*accumulationTurn)
	return turn
}
