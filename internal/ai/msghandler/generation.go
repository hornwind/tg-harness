package msghandler

import (
	"context"
	"fmt"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	agent "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

type generationFunc func(context.Context, *core.Backend, []llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error)

func generateOnChatWorker(ctx context.Context, backend *core.Backend, history []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	if backend == nil || backend.GetLLM() == nil {
		return nil, fmt.Errorf("chat backend is not configured")
	}
	model := agent.New(backend.GetLLM(), nil, agent.WithSingleGeneration())
	resp, err := model.Execute(ctx, &history, opts...)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return nil, err
	}
	return resp, nil
}

// generatePooled runs one configured chat model call through the shared
// concrete lightweight agent and agent pool. The handler keeps ownership of
// the turn's tool loop, history mutation, capture and persistence.
func generatePooled(ctx context.Context, backend *core.Backend, history []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	if backend == nil || backend.GetLLM() == nil {
		return nil, fmt.Errorf("chat backend is not configured")
	}
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		return nil, fmt.Errorf("agent pool is not initialized")
	}
	model := agent.New(backend.GetLLM(), nil, agent.WithSingleGeneration())
	taskHistory := history
	result, err := pool.SubmitSync(ctx, &agentpool.AgentTask{
		Agent:      model,
		History:    &taskHistory,
		LLMOptions: opts,
	})
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		return nil, err
	}
	if result == nil || result.Response == nil {
		if result != nil && result.Error != nil {
			return nil, result.Error
		}
		return nil, fmt.Errorf("pooled generation returned no response")
	}
	return result.Response, nil
}

func chatGenerationOptions(backend *core.Backend, params core.ScaledParameters, toolsList []llms.Tool) []llms.CallOption {
	return []llms.CallOption{
		llms.WithTemperature(params.Temperature),
		llms.WithTools(toolsList),
		llms.WithThinkingBudget(16384),
		llms.WithPresencePenalty(params.PresencePenalty),
		llms.WithFrequencyPenalty(params.FrequencyPenalty),
		llms.WithTopP(params.TopP),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(backend.GetThinkingMode()),
		llms.WithInterleaveThinking(true),
	}
}

func initialSummaryOptions(backend *core.Backend, toolsList []llms.Tool) (core.ScaledParameters, []llms.CallOption) {
	// Summary sampling uses the fixed backend settings regardless of context utilization.
	params := core.ScaledParameters{
		Temperature:      float64(backend.GetTemperature()),
		TopP:             float64(backend.GetTopP()),
		FrequencyPenalty: float64(backend.GetFrequencyPenalty()),
		PresencePenalty:  float64(backend.GetPresencePenalty()),
	}
	return params, []llms.CallOption{
		llms.WithTemperature(params.Temperature),
		llms.WithTopP(params.TopP),
		llms.WithFrequencyPenalty(params.FrequencyPenalty),
		llms.WithPresencePenalty(params.PresencePenalty),
		llms.WithTools(toolsList),
		llms.WithThinkingBudget(65536),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(backend.GetThinkingMode()),
	}
}
