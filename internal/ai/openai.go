package ai

import (
	"context"
	"sync"

	"github.com/go-playground/validator/v10"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/sashabaranov/go-openai"
)

var (
	logger   = logging.GetLogger()
	validate = validator.New()
)

type AIclient struct {
	Client *openai.Client `validate:"required"`
}

type Character struct {
	db              models.Repository `validate:"required"`
	Name            string            `validate:"required"`
	SystemPrompt    string            `validate:"required"`
	mu              sync.Mutex
	Client          *openai.Client                `validate:"required"`
	ccr             *openai.ChatCompletionRequest `validate:"required"`
	model           *ModelConfig                  `validate:"required"`
	cleanupThinking bool
}

type CharacterOptions struct {
	DB           models.Repository
	Role         string
	Name         string
	SystemPrompt string
}

type ModelConfig struct {
	Model     string
	MaxTokens int `json:"max_tokens,omitempty"`
	// MaxCompletionTokens An upper bound for the number of tokens that can be generated for a completion,
	// including visible output tokens and reasoning tokens https://platform.openai.com/docs/guides/reasoning
	MaxCompletionTokens int                                  `json:"max_completion_tokens,omitempty"`
	Temperature         float32                              `json:"temperature,omitempty"`
	TopP                float32                              `json:"top_p,omitempty"`
	N                   int                                  `json:"n,omitempty"`
	Stream              bool                                 `json:"stream,omitempty"`
	Stop                []string                             `json:"stop,omitempty"`
	PresencePenalty     float32                              `json:"presence_penalty,omitempty"`
	ResponseFormat      *openai.ChatCompletionResponseFormat `json:"response_format,omitempty"`
	Seed                *int                                 `json:"seed,omitempty"`
	FrequencyPenalty    float32                              `json:"frequency_penalty,omitempty"`
	// LogitBias is must be a token id string (specified by their token ID in the tokenizer), not a word string.
	// incorrect: `"logit_bias":{"You": 6}`, correct: `"logit_bias":{"1639": 6}`
	// refs: https://platform.openai.com/docs/api-reference/chat/create#chat/create-logit_bias
	LogitBias map[string]int `json:"logit_bias,omitempty"`
	// LogProbs indicates whether to return log probabilities of the output tokens or not.
	// If true, returns the log probabilities of each output token returned in the content of message.
	// This option is currently not available on the gpt-4-vision-preview model.
	LogProbs bool `json:"logprobs,omitempty"`
	// TopLogProbs is an integer between 0 and 5 specifying the number of most likely tokens to return at each
	// token position, each with an associated log probability.
	// logprobs must be set to true if this parameter is used.
	TopLogProbs int    `json:"top_logprobs,omitempty"`
	User        string `json:"user,omitempty"`
	// Deprecated: use Tools instead.
	Functions []openai.FunctionDefinition `json:"functions,omitempty"`
	// Deprecated: use ToolChoice instead.
	FunctionCall any           `json:"function_call,omitempty"`
	Tools        []openai.Tool `json:"tools,omitempty"`
	// This can be either a string or an ToolChoice object.
	ToolChoice any `json:"tool_choice,omitempty"`
	// Options for streaming response. Only set this when you set stream: true.
	StreamOptions *openai.StreamOptions `json:"stream_options,omitempty"`
	// Disable the default behavior of parallel tool calls by setting it: false.
	ParallelToolCalls any `json:"parallel_tool_calls,omitempty"`
	// Store can be set to true to store the output of this completion request for use in distillations and evals.
	// https://platform.openai.com/docs/api-reference/chat/create#chat-create-store
	Store bool `json:"store,omitempty"`
	// Controls effort on reasoning for reasoning models. It can be set to "low", "medium", or "high".
	ReasoningEffort string `json:"reasoning_effort,omitempty"`
	// Metadata to store with the completion.
	Metadata map[string]string `json:"metadata,omitempty"`
	// Configuration for a predicted output.
	Prediction *openai.Prediction `json:"prediction,omitempty"`
	// ChatTemplateKwargs provides a way to add non-standard parameters to the request body.
	// Additional kwargs to pass to the template renderer. Will be accessible by the chat template.
	// Such as think mode for qwen3. "chat_template_kwargs": {"enable_thinking": false}
	// https://qwen.readthedocs.io/en/latest/deployment/vllm.html#thinking-non-thinking-modes
	ChatTemplateKwargs map[string]any `json:"chat_template_kwargs,omitempty"`
}

func NewClient(apiKey, url string) *openai.Client {
	config := openai.DefaultConfig(apiKey)
	if url != "" {
		config.BaseURL = url
	}
	client := openai.NewClientWithConfig(config)
	logger.Infoln(config.BaseURL)

	return client
}

func GetSimpleLLM(client *openai.Client) *Character {
	return &Character{
		Client: client,
		ccr: &openai.ChatCompletionRequest{
			Model: "",
			// Temperature: 0.6,
			Messages: make([]openai.ChatCompletionMessage, 0, 100),
		},
	}
}

// create Character
func NewCharacter(client *openai.Client, characterOptions CharacterOptions, model ModelConfig) (*Character, error) {
	switch characterOptions.Role {
	case openai.ChatMessageRoleAssistant:
		characterOptions.Role = openai.ChatMessageRoleAssistant
	case openai.ChatMessageRoleUser:
		characterOptions.Role = openai.ChatMessageRoleUser
	case openai.ChatMessageRoleTool:
		characterOptions.Role = openai.ChatMessageRoleTool
	default:
		logger.Warn("Invalid role, defaulting to assistant")
		characterOptions.Role = openai.ChatMessageRoleAssistant
	}

	systemHeader := []openai.ChatCompletionMessage{
		{
			Role:    openai.ChatMessageRoleSystem,
			Name:    characterOptions.Name,
			Content: characterOptions.SystemPrompt,
		},
	}

	req := &openai.ChatCompletionRequest{
		Model:            model.Model,
		Messages:         make([]openai.ChatCompletionMessage, 0, 100),
		Temperature:      model.Temperature,
		TopP:             model.TopP,
		FrequencyPenalty: model.FrequencyPenalty,
		PresencePenalty:  model.PresencePenalty,
		// N:                model.N,
	}

	if characterOptions.SystemPrompt != "" {
		req.Messages = append(req.Messages, systemHeader...)
	}

	char := &Character{
		Client:          client,
		SystemPrompt:    characterOptions.SystemPrompt,
		Name:            characterOptions.Name,
		model:           &model,
		ccr:             req,
		cleanupThinking: true,
		db:              characterOptions.DB,
	}

	return char, validate.Struct(char)
}

// Set cleanupThinking
func (c *Character) SetCleanupThinking(cleanup bool) {
	c.cleanupThinking = cleanup
}

func (c *Character) RunLMConnector(ctx context.Context, msgIn, msgOut chan models.Message) error {
	for {
		select {
		case msg := <-msgIn:
			// c.cleanupContext()
			// c.mu.Lock()
			// c.ccr.Messages = append(c.ccr.Messages, msg)
			// logger.Debug(fmt.Printf("%#v\n", *c.ccr))
			logger.Debug("Message received from channel:", msg.String())
			req, err := c.BuildContext()
			if err != nil {
				return err
			}
			if msg.Text != "" {
				if err := c.db.StoreMessage(msg); err != nil {
					return err
				}
			}
			lastMsg := openai.ChatCompletionMessage{
				Role:    msg.Role,
				Name:    msg.Username,
				Content: msg.String(),
			}
			req.Messages = append(req.Messages, lastMsg)
			logger.Debug("Context length:", len(req.Messages))

			resp, err := c.Client.CreateChatCompletion(ctx, *req)
			if err != nil {
				// TODO err chan
				return err
			}

			strResp := resp.Choices[0].Message.Content
			if c.cleanupThinking {
				strResp = utils.CleanupThinking(strResp)
			}
			msgFromLLM := models.NewMessage(c.Name, openai.ChatMessageRoleAssistant, strResp, "")
			logger.Debug("Message from LLM:", msgFromLLM.String())
			if err := c.db.StoreMessage(*msgFromLLM); err != nil {
				return err
			}
			// resToStore := openai.ChatCompletionMessage{
			// 	Role:    openai.ChatMessageRoleAssistant,
			// 	Name:    c.Name,
			// 	Content: strResp,
			// }
			// c.ccr.Messages = append(c.ccr.Messages, resToStore)
			// c.mu.Unlock()

			msgOut <- *msgFromLLM
		case <-ctx.Done():
			return nil
		}
	}
}

func (c *Character) cleanupContext() {
	if len(c.ccr.Messages) == 0 {
		return
	}
	msgList := make([]openai.ChatCompletionMessage, 0, 100)
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, v := range c.ccr.Messages {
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

	c.ccr.Messages = msgList
}

func (c *Character) BuildContext() (*openai.ChatCompletionRequest, error) {
	req := &openai.ChatCompletionRequest{
		Model:            c.model.Model,
		Messages:         make([]openai.ChatCompletionMessage, 0, 100),
		Temperature:      c.model.Temperature,
		TopP:             c.model.TopP,
		FrequencyPenalty: c.model.FrequencyPenalty,
		PresencePenalty:  c.model.PresencePenalty,
		// N:                model.N,
	}
	systemHeader := []openai.ChatCompletionMessage{
		{
			Role:    openai.ChatMessageRoleSystem,
			Name:    c.Name,
			Content: c.SystemPrompt,
		},
	}
	if c.SystemPrompt != "" {
		req.Messages = append(req.Messages, systemHeader...)
		// logger.Debug("System prompt:", req.Messages[0].Content)
	}
	contextFromDB, err := c.db.GetCurrentContext()
	if err != nil {
		logger.Error("Error getting context from DB:", err)
		return nil, err
	}
	if len(contextFromDB) == 0 {
		logger.Debug("Context from DB is empty, using system prompt only")
		return req, nil
	}

	for _, v := range contextFromDB {
		if v.Text == "" {
			continue
		}
		msg := openai.ChatCompletionMessage{
			Role:    v.Role,
			Name:    v.Username,
			Content: v.StringWithoutInstructions(),
		}
		req.Messages = append(req.Messages, msg)
	}

	return req, nil
}
