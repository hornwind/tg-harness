package ai

import (
	"context"
	"sync"

	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/sashabaranov/go-openai"
)

var (
	logger = logging.GetLogger()
)

type AIclient struct {
	contextHeader   []openai.ChatCompletionMessage
	model           string
	mu              sync.Mutex
	Client          *openai.Client
	mainCCR         *openai.ChatCompletionRequest
	cleanupThinking bool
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
		contextHeader:   contextHeader,
		model:           model,
		Client:          client,
		cleanupThinking: true,
	}
}

// Set cleanupThinking
func (a *AIclient) SetCleanupThinking(cleanup bool) {
	a.cleanupThinking = cleanup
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

// set mainCr
func (a *AIclient) SetMainCr(ctx context.Context, setSystemPrompt bool) {
	req := &openai.ChatCompletionRequest{
		Model: a.model,
		// Temperature:      0.6,
		// TopP:             0.95,
		// FrequencyPenalty: 1.1,
	}
	msgs := make([]openai.ChatCompletionMessage, 0, 100)
	if setSystemPrompt {
		logger.Info("Set system prompt")
		msgs = append(msgs, a.contextHeader...)
		req.Messages = msgs
	} else {
		logger.Info("ContextHeader is empty. Set empty messages list")
		req.Messages = make([]openai.ChatCompletionMessage, 0, 100)
	}
	a.mainCCR = req
}

func (a *AIclient) RunLMConnector(ctx context.Context, msgIn chan openai.ChatCompletionMessage, msgOut chan string) error {
	for {
		select {
		case msg := <-msgIn:
			a.cleanupContext()
			a.mu.Lock()
			a.mainCCR.Messages = append(a.mainCCR.Messages, msg)
			resp, err := a.Client.CreateChatCompletion(ctx, *a.mainCCR)
			if err != nil {
				// TODO err chan
				return err
			}

			strResp := resp.Choices[0].Message.Content
			if a.cleanupThinking {
				strResp = utils.CleanupThinking(strResp)
			}
			resToStore := openai.ChatCompletionMessage{
				Role:    openai.ChatMessageRoleAssistant,
				Content: strResp,
			}
			a.mainCCR.Messages = append(a.mainCCR.Messages, resToStore)
			a.mu.Unlock()

			msgOut <- strResp
		case <-ctx.Done():
			return nil
		}
	}
}

func (a *AIclient) cleanupContext() {
	if len(a.mainCCR.Messages) == 0 {
		return
	}
	msgList := make([]openai.ChatCompletionMessage, 0, 100)
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, v := range a.mainCCR.Messages {
		msg := v.Content
		msg = utils.CleanupUsername(msg)
		msg = utils.CleanupInstructions(msg)
		v.Content = msg
		logger.Debug("Cleaned history message:", v.Content)
		if v.Content == "" {
			continue
		}
		msgList = append(msgList, v)
	}

	a.mainCCR.Messages = msgList
}
