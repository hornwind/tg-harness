package ai

import (
	"context"

	"github.com/sashabaranov/go-openai"
)

type AIclient struct {
	contextHeader []openai.ChatCompletionMessage
	model         string
	Client        *openai.Client
}

func NewClient(apiKey, url, model, systemPrompt string) *AIclient {
	config := openai.DefaultConfig(apiKey)
	if url != "" {
		config.BaseURL = url
	}
	client := openai.NewClientWithConfig(config)

	contextHeader := []openai.ChatCompletionMessage{
		{
			Role:    openai.ChatMessageRoleSystem,
			Name:    "agent",
			Content: systemPrompt,
		},
	}

	return &AIclient{
		contextHeader: contextHeader,
		model:         model,
		Client:        client,
	}
}

func (a *AIclient) GetCompletionRequest(ctx context.Context) *openai.ChatCompletionRequest {
	req := openai.ChatCompletionRequest{
		Model: a.model,
		// Temperature:      0.6,
		// TopP:             0.95,
		// FrequencyPenalty: 1.1,
		Messages: a.contextHeader,
	}

	return &req
}
