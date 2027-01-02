package aletheia

import (
	"context"
	"errors"
	"fmt"

	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

// validateAndCorrectRoleResponse decodes one terminal role answer and applies
// the per-invocation correction sequence for model-correctable validation
// failures. The returned reply carries decision and content only; the caller's
// deferred usage snapshot owns usage.
func (s *Solver) validateAndCorrectRoleResponse(
	ctx context.Context,
	cfg roleConfig,
	history *[]llms.MessageContent,
	collector *lightweight.UsageCollector,
	initialContent string,
) (reply, error) {
	raw := initialContent
	attempts := 0
	var lastValidation *structuredoutput.ValidationError

	for {
		decoded, decodeErr := cfg.decode(raw)
		if decodeErr == nil {
			return decoded, nil
		}
		validationErr, ok := errors.AsType[*structuredoutput.ValidationError](decodeErr)
		if !ok {
			return reply{}, decodeErr
		}
		lastValidation = validationErr

		if attempts >= s.cfg.maxValidationRetries {
			if attempts == 0 {
				return reply{}, decodeErr
			}
			return reply{}, fmt.Errorf(
				"role response validation failed after %d correction attempt(s): %w",
				attempts, lastValidation,
			)
		}

		if err := ctx.Err(); err != nil {
			return reply{}, fmt.Errorf("role response correction canceled: %w", err)
		}
		*history = append(*history, llms.TextParts(
			llms.ChatMessageTypeHuman,
			validationErr.CorrectionMessage(),
		))
		attempts++

		resp, err := s.correctionGeneration(ctx, cfg, *history)
		if err != nil {
			return reply{}, err
		}
		if err := ctx.Err(); err != nil {
			return reply{}, fmt.Errorf("role response correction canceled: %w", err)
		}
		choice, err := terminalChoice(resp)
		if err != nil {
			return reply{}, err
		}
		collector.Observe(choice.GenerationInfo)
		appendRoleAssistantResponse(history, choice.Content, choice.ReasoningContent)
		raw = choice.Content
	}
}

func (s *Solver) correctionGeneration(
	ctx context.Context,
	cfg roleConfig,
	messages []llms.MessageContent,
) (*llms.ContentResponse, error) {
	resp, err := s.deps.Pool.RunSingleGeneration(ctx, agentpool.SingleGenerationRequest{
		Model:    cfg.backend.GetLLM(),
		Messages: messages,
		Options:  baseRoleCallOptions(cfg),
	}, nil)
	if err != nil {
		return nil, fmt.Errorf("role correction generation failed: %w", err)
	}
	return resp, nil
}

func appendRoleAssistantResponse(history *[]llms.MessageContent, content, reasoning string) {
	parts := make([]llms.ContentPart, 0, 1)
	if content != "" {
		parts = append(parts, llms.TextContent{Text: content})
	}
	msg := llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: parts}
	if reasoning != "" {
		msg.ReasoningContent = reasoning
	}
	*history = append(*history, msg)
}
