package ai

import (
	"bytes"
	"context"
	"fmt"
	"strconv"
	"time"

	"github.com/alitto/pond"
	"github.com/cenkalti/backoff/v5"
	"github.com/go-playground/validator/v10"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/sashabaranov/go-openai"
)

var (
	logger              = logging.GetLogger()
	validate            = validator.New()
	poolParallelAnswers = 1
	poolCapacityAnswers = 8
	// contextItemsLimit      = 80
	answerCooldown         = 15 * time.Second
	backoffMaxInterval     = 15 * time.Minute
	contextRotateTriggerAt = 75 // percent shrink at
	contextRotationPercent = 75 // percent shrink to
	cooldownAnswerPrompt   = ""
	replyAnswerPrompt      = ""
)

const (
	// 	cooldownAnswerPrompt = `You are the character "agent" the dragoness.

	// Keep in mind these instructions:
	// 1. Review all messages (from users and other participants) that have appeared since your last reply. Choose only one topic.
	// 2. Based on this new context, compose one coherent and short response in Russian.
	// 3. Remain fully in character "agent" do not reveal that you are an AI or break character.
	// 4. Do not include unnecessary greetings or mentions of your own role unless explicitly instructed to do so.
	// 5. Do not include xml tags like <username></username> in your response.
	// 6. Value brevity. Avoid too long replies. And avoid focus on jetpacks and technology.
	// 7. Important! Avoid ending every reply with a question; conclude statements confidently and maintain conversational flow.
	// 8. Avoid repeating yourself.
	// 9. Responses should be 1-3 sentences long, integrating humor and character personality traits.
	// 10. Don't mention Talfiris or Талфирис in every message.

	// Now generate your reply in Russian from the perspective of your character.
	// `
	// 	replyAnswerPrompt = `
	// Keep in mind these instructions:
	// 1. Compose one coherent and short response in Russian.
	// 2. Remain fully in character "agent" do not reveal that you are an AI or break character.
	// 3. Do not include unnecessary greetings or mentions of your own role unless explicitly instructed to do so.
	// 4. Do not include xml tags like <username></username> in your response.
	// 5. Value brevity. Avoid too long replies. And avoid focus on jetpacks and technology.
	// 6. Important! Avoid ending every reply with a question; conclude statements confidently and maintain conversational flow.
	// 7. Avoid repeating yourself.
	// 8. Responses should be 1-3 sentences long, integrating humor and character personality traits.
	// 9. Don't mention Talfiris or Талфирис in every message.

	// Now, read next message and generate your reply in Russian from the perspective of your character.
	// `

	replyPrompt = `Your related message:`
)

type AIclient struct {
	Client *openai.Client `validate:"required"`
}

type Character struct {
	db models.Repository `validate:"required"`
	// ContextBucket   models.ContextBucket `validate:"required"`
	Name            string                        `validate:"required"`
	SystemPrompt    string                        `validate:"required"`
	Client          *openai.Client                `validate:"required"`
	ccr             *openai.ChatCompletionRequest `validate:"required"`
	model           *ModelConfig                  `validate:"required"`
	backoff         *backoff.ExponentialBackOff
	maxTokens       int
	cleanupThinking bool
}

type CharacterOptions struct {
	DB               models.Repository
	ContextBucket    models.ContextBucket
	Role             string
	Name             string
	SystemPrompt     string
	maxContextTokens int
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
	cfg := openai.DefaultConfig(apiKey)
	if url != "" {
		cfg.BaseURL = url
	}
	client := openai.NewClientWithConfig(cfg)
	logger.Infoln(cfg.BaseURL)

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

	cooldownAnswerPrompt = config.GetConfig().CooldownAnswerPrompt
	replyAnswerPrompt = config.GetConfig().ReplyAnswerPrompt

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
		ReasoningEffort:  "high",
		// MaxTokens:        768,
		// MaxCompletionTokens: 768,
		// N:                model.N,
	}

	if characterOptions.SystemPrompt != "" {
		req.Messages = append(req.Messages, systemHeader...)
	}

	backoff := backoff.NewExponentialBackOff()
	backoff.InitialInterval = answerCooldown
	backoff.MaxInterval = backoffMaxInterval

	char := &Character{
		Client:          client,
		SystemPrompt:    characterOptions.SystemPrompt,
		Name:            characterOptions.Name,
		model:           &model,
		backoff:         backoff,
		ccr:             req,
		cleanupThinking: true,
		db:              characterOptions.DB,
	}

	if characterOptions.maxContextTokens == 0 {
		char.maxTokens = (16384 * 100) / contextRotateTriggerAt
	} else {
		char.maxTokens = (characterOptions.maxContextTokens * 100) / contextRotateTriggerAt
	}

	// db, ok := characterOptions.DB.(*bboltstor.Repository)
	// if !ok {
	// 	return nil, fmt.Errorf("invalid db type: %T", characterOptions.DB)
	// }
	// charCtxBkt, err := bboltstor.GetContextBucket(db, "contexts")
	// if err != nil {
	// 	return nil, err
	// }
	// charCtxBkt, err := bboltstor.GetContextBucket(characterOptions.DB, "contexts")
	// if err != nil {
	// 	return nil, err
	// }
	// char.ContextBucket = charCtxBkt

	// ctxBucket, err := char.db.GetCtxBucket("contexts")
	// if err != nil {
	// 	return nil, err
	// }
	// char.ContextBucket = ctxBucket

	return char, validate.Struct(char)
}

// Set cleanupThinking
func (c *Character) SetCleanupThinking(cleanup bool) {
	c.cleanupThinking = cleanup
}

func (c *Character) GetContextBucket(bucketName string) (models.ContextBucket, error) {
	db, ok := c.db.(*bboltstor.Repository)
	if !ok {
		return nil, fmt.Errorf("invalid db type: %T", c.db)
	}
	bucket, err := bboltstor.GetContextBucket(db, bucketName)
	if err != nil {
		return nil, err
	}

	return bucket, nil
}

func (c *Character) RunLMConnector(ctx context.Context, msgIn chan models.Carriage, msgOut chan models.Message) error {
	for {
		select {
		case carriage := <-msgIn:
			msg := *carriage.Msg
			ctxBkt, err := c.GetContextBucket(strconv.FormatInt(carriage.ChatID, 10))
			if err != nil {
				return err
			}
			if msg.Text != "" {
				if err := ctxBkt.StoreMessages([]models.Message{msg}); err != nil {
					return err
				}
			}
			// switch carriage.MsgType {
			// case "private":
			// 	if err := c.ImmediateAnswer(ctx, carriage, msgOut); err != nil {
			// 		return err
			// 	}
			// default:
			// 	if msg.Text != "" {
			// 		if err := ctxBkt.StoreMessage(msg); err != nil {
			// 			return err
			// 		}
			// 	}
			// }
		// case <-time.After(5 * time.Second):
		// 	lastContextMsg, err := c.ContextBucket.GetLastMessage()
		// 	if err != nil {
		// 		logger.Error("Error getting last context message:", err)
		// 		return err
		// 	}
		// 	if lastContextMsg == nil {
		// 		logger.Debug("Last context message is nil")
		// 		continue
		// 	}
		// 	if lastContextMsg.Role == openai.ChatMessageRoleUser {
		// 		if err := c.CooldownAnswer(ctx, msgOut); err != nil {
		// 			return err
		// 		}
		// 	}
		case <-ctx.Done():
			return nil
		}
	}
}
func (c *Character) groupGreet(ctx context.Context, carriage models.Carriage, msgOut chan models.Carriage) error {
	msg := *carriage.Msg
	msgsToStore := make([]models.Message, 0, 1)
	ctxBktName := strconv.FormatInt(carriage.ChatID, 10)
	logger.Debug("Prepare greeting message")
	req, err := c.BuildContext(ctxBktName)
	if err != nil {
		return err
	}
	ctxBkt, err := c.GetContextBucket(ctxBktName)
	if err != nil {
		return err
	}

	lastMsg := &openai.ChatCompletionMessage{
		Role:    msg.Role,
		Name:    msg.Username,
		Content: msg.String(),
	}
	// logger.Debug("Full message:", msg)
	req.Messages = append(req.Messages, *lastMsg)
	// logger.Debug("Context msgs:", len(req.Messages))

	resp, err := c.Client.CreateChatCompletion(ctx, *req)
	if err != nil {
		// TODO err chan
		return err
	}
	logger.Debug("Context tokens:", resp.Usage.TotalTokens)

	strResp := combinedCleanup(resp.Choices[0].Message.Content)

	logger.Debugln("Message from LLM:", strResp)
	msgFromLLM := models.NewMessage(c.Name, openai.ChatMessageRoleAssistant, strResp, "", "")

	msgsToStore = append(msgsToStore, *msgFromLLM)
	if err := ctxBkt.StoreMessages(msgsToStore); err != nil {
		return err
	}

	answerCarriage := models.Carriage{
		ChatID:  carriage.ChatID,
		Msg:     msgFromLLM,
		MsgType: carriage.MsgType,
	}
	msgOut <- answerCarriage

	return nil
}

func (c *Character) ImmediateAnswer(ctx context.Context, carriage models.Carriage, msgOut chan models.Carriage) error {
	msg := *carriage.Msg
	msgsToStore := []models.Message{msg}
	ctxBktName := strconv.FormatInt(carriage.ChatID, 10)
	logger.Debug("Message received:", msg)
	req, err := c.BuildContext(ctxBktName)
	if err != nil {
		return err
	}
	ctxBkt, err := c.GetContextBucket(ctxBktName)
	if err != nil {
		return err
	}

	// logger.Debugln("Instructions before:", msg.Instructions)
	// msg.Instructions = replyPrompt + "\n" + msg.Instructions
	// logger.Debugln("Instructions after:", msg.Instructions)
	msg.Instructions = msg.Instructions + "\n" + replyAnswerPrompt
	lastMsg := &openai.ChatCompletionMessage{
		Role:    msg.Role,
		Name:    msg.Username,
		Content: msg.String(),
	}
	logger.Debug("Full message:", msg)
	req.Messages = append(req.Messages, *lastMsg)
	logger.Debug("Context msgs:", len(req.Messages))

	resp, err := c.Client.CreateChatCompletion(ctx, *req)
	if err != nil {
		// TODO err chan
		return err
	}
	// c.ContextTokens = resp.Usage.TotalTokens
	logger.Debug("Context tokens:", resp.Usage.TotalTokens)

	strResp := combinedCleanup(resp.Choices[0].Message.Content)

	logger.Debugln("Message from LLM:", strResp)
	msgFromLLM := models.NewMessage(c.Name, openai.ChatMessageRoleAssistant, strResp, "", "")
	if msg.Text != "" {
		msgsToStore = append(msgsToStore, *msgFromLLM)
		if err := ctxBkt.StoreMessages(msgsToStore); err != nil {
			return err
		}
	}

	// msgFromLLM.Text = utils.CleanupTag(msgFromLLM.Text, "<instructions>", "</instructions>")
	answerCarriage := models.Carriage{
		ChatID:  carriage.ChatID,
		Msg:     msgFromLLM,
		MsgType: carriage.MsgType,
	}
	msgOut <- answerCarriage

	if resp.Usage.TotalTokens >= c.maxTokens {
		return c.contextRotation(ctxBktName, resp.Usage.TotalTokens)
	}
	return nil
}

func (c *Character) contextRotation(bucketName string, currentTokens int) error {
	if currentTokens <= c.maxTokens {
		return nil
	}

	ctxBkt, err := c.GetContextBucket(bucketName)
	if err != nil {
		return err
	}

	context, err := ctxBkt.GetCurrentContext()
	if err != nil {
		return err
	}
	if context == nil {
		logger.Debug("Context is nil, skipping rotation")
		return nil
	}

	rotateTo := (len(context) * 100) / contextRotationPercent
	if rotateTo <= 10 {
		logger.Debug("Context is too small, skipping rotation")
		return nil
	}

	return ctxBkt.ShrinkTo(rotateTo)
}

func (c *Character) CooldownAnswer(ctx context.Context, bucketName string, msgOut chan models.Carriage) error {
	id, err := strconv.ParseInt(bucketName, 10, 64)
	if err != nil {
		return err
	}
	tempCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	go c.WritingNotifier(tempCtx, id, msgOut)

	ctxBkt, err := c.GetContextBucket(bucketName)
	if err != nil {
		logger.Debugln("Error in CooldownAnswer, getting context bucket:", err)
		return err
	}

	lastMsg, err := ctxBkt.GetLastMessage()
	if err != nil {
		logger.Debugln("Error in CooldownAnswer, getting last context message:", err)
		return err
	}
	if lastMsg == nil || lastMsg.Text == "" || lastMsg.Role != openai.ChatMessageRoleUser {
		logger.Debug("Last message is nil or empty, skipping cooldown answer")
		return nil
	}

	req, err := c.BuildContext(bucketName)
	if err != nil {
		return err
	}
	instruction := fmt.Sprintf("<instructions>\n%s.\n</instructions>", cooldownAnswerPrompt)
	msgToLLM := openai.ChatCompletionMessage{
		Role:    openai.ChatMessageRoleUser,
		Content: instruction,
	}
	req.Messages = append(req.Messages, msgToLLM)
	logger.Debug("Context length:", len(req.Messages))

	resp, err := c.Client.CreateChatCompletion(ctx, *req)
	if err != nil {
		logger.Debugln("Error in CooldownAnswer, creating chat completion:", err)
		return err
	}
	// c.ContextTokens = resp.Usage.TotalTokens
	strResp := combinedCleanup(resp.Choices[0].Message.Content)
	logger.Debugln("Usage total tokens:", resp.Usage.TotalTokens)
	if resp.Usage.PromptTokensDetails != nil {
		logger.Debugln("Cached tokens:", resp.Usage.PromptTokensDetails.CachedTokens)
	}

	msgFromLLM := models.NewMessage(c.Name, openai.ChatMessageRoleAssistant, strResp, "", "")

	logger.Debugln("CooldownAnswer, msg will be stored in bucket", bucketName)
	if err := ctxBkt.StoreMessages([]models.Message{*msgFromLLM}); err != nil {
		return err
	}

	// msgFromLLM.Text = utils.CleanupTag(msgFromLLM.Text, "<instructions>", "</instructions>")
	carriage := models.Carriage{
		ChatID:  id,
		Msg:     msgFromLLM,
		MsgType: "answer",
	}
	logger.Debugln("Message from LLM sent to:", id)
	msgOut <- carriage

	if resp.Usage.TotalTokens >= c.maxTokens {
		return c.contextRotation(bucketName, resp.Usage.TotalTokens)
	}
	return nil
}

func (c *Character) WritingNotifier(ctx context.Context, id int64, msgOut chan models.Carriage) {
	Notification := models.Carriage{
		ChatID:  id,
		Msg:     nil,
		MsgType: "notifier",
	}
	msgOut <- Notification
	// ticker := time.NewTicker(4 * time.Second)
	// defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			logger.Debugf("Finish writing notifier due to %s", ctx.Err().Error())
			return
		case <-time.After(3 * time.Second):
			msgOut <- Notification
			time.Sleep(2 * time.Second)
		}
	}
}

// func (c *Character) cleanupContext() {
// 	if len(c.ccr.Messages) == 0 {
// 		return
// 	}
// 	msgList := make([]openai.ChatCompletionMessage, 0, 100)
// 	c.mu.Lock()
// 	defer c.mu.Unlock()
// 	for _, v := range c.ccr.Messages {
// 		msg := v.Content
// 		msg = utils.CleanupUsername(msg)
// 		msg = utils.CleanupInstructions(msg)
// 		v.Content = msg
// 		logger.Debug("Cleaned history message:", v.Content)
// 		if v.Content == "" {
// 			continue
// 		}
// 		msgList = append(msgList, v)
// 	}

// 	c.ccr.Messages = msgList
// }

func (c *Character) BuildContext(bucket string) (*openai.ChatCompletionRequest, error) {
	req := &openai.ChatCompletionRequest{
		Model:            c.model.Model,
		Messages:         make([]openai.ChatCompletionMessage, 0, 100),
		Temperature:      c.model.Temperature,
		TopP:             c.model.TopP,
		FrequencyPenalty: c.model.FrequencyPenalty,
		PresencePenalty:  c.model.PresencePenalty,
		ReasoningEffort:  "high",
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
	dialodueStarter := config.GetConfig().ExampleDialogue
	if len(dialodueStarter) > 0 {
		for _, v := range dialodueStarter {
			msg := &openai.ChatCompletionMessage{
				Role:    v.Role,
				Name:    v.Username,
				Content: v.String(),
			}
			req.Messages = append(req.Messages, *msg)
		}
	}

	ctxBkt, err := c.db.GetCtxBucket(bucket)
	if err != nil {
		return nil, err
	}
	contextFromDB, err := ctxBkt.GetCurrentContext()
	if err != nil {
		logger.Error("Error getting context from DB:", err)
		return nil, err
	}
	if len(contextFromDB) == 0 {
		logger.Debug("Context from DB is empty, using system prompt only")
		return req, nil
	}
	// if len(contextFromDB) > contextItemsLimit {
	// 	contextFromDB = contextFromDB[len(contextFromDB)-contextItemsLimit:]
	// }
	// TODO: add rotation limit and call rotation

	for _, v := range contextFromDB {
		if v.Text == "" {
			continue
		}
		msg := &openai.ChatCompletionMessage{
			Role:    v.Role,
			Name:    v.Username,
			Content: v.String(),
		}
		req.Messages = append(req.Messages, *msg)
	}
	logger.Debug("Context length:", len(req.Messages))
	return req, nil
}

// LLM connector with pools
func (c *Character) LLMPoolConnector(ctx context.Context, msgIn, msgOut, immediateAnswers chan models.Carriage) error {
	errch := make(chan error)
	defer close(errch)
	// local context
	ctxAnswerPool, cancelAnswerCtx := context.WithCancel(ctx)
	defer cancelAnswerCtx()
	llmAnswersPool := pond.New(poolParallelAnswers, poolCapacityAnswers, pond.Strategy(pond.Lazy()), pond.Context(ctxAnswerPool))

	defer llmAnswersPool.StopAndWait()
	var outputError error

	// ctx watcher
	go func(error *error) {
		for {
			select {
			case <-ctx.Done():
				logger.Debugf("Finish LLM watcher due to %s", ctx.Err().Error())
				return
			case <-ctxAnswerPool.Done():
				logger.Debugf("Finish LLM pool due to %s", ctxAnswerPool.Err().Error())
				return
			case err := <-errch:
				if err != nil {
					logger.Errorf("Error in LLM watcher: %s", err.Error())
					cancelAnswerCtx()
					return
				}
			}
		}
	}(&outputError)

	for {
		select {
		case carriage := <-msgIn:
			switch carriage.MsgType {
			case "reply":
				logger.Debug("Message received:", carriage.Msg)
				if err := c.ImmediateAnswer(ctx, carriage, immediateAnswers); err != nil {
					errch <- err
				}
			case "groupGreet":
				logger.Debug("Message received:", carriage.Msg)
				if err := c.groupGreet(ctx, carriage, immediateAnswers); err != nil {
					errch <- err
				}
			default:
				msg := *carriage.Msg
				ctxBkt, err := c.GetContextBucket(strconv.FormatInt(carriage.ChatID, 10))
				if err != nil {
					errch <- err
				}
				silence, err := ctxBkt.Get("silent")
				if err != nil {
					errch <- err
				}
				if silence != nil && bytes.Equal(silence, []byte("true")) {
					logger.Debugf("Silence on bucket %d", carriage.ChatID)
					continue
				}
				if msg.Text != "" {
					ctxBkt.Set("chatType", []byte(carriage.MsgType))
					if err := ctxBkt.StoreMessages([]models.Message{msg}); err != nil {
						errch <- err
					}
					logger.Debugf("%s message stored in bucket %d", carriage.MsgType, carriage.ChatID)
				}
			}
		case <-time.After(c.backoff.NextBackOff()):
			if llmAnswersPool.WaitingTasks() <= uint64(poolParallelAnswers)/2 {
				// logger.Debugln("Routines in pool:", llmAnswersPool.WaitingTasks())
				err := c.RepoChecker(ctx, llmAnswersPool, msgOut)
				if err != nil {
					errch <- err
				}
			}
		case <-ctx.Done():
			logger.Debugf("Routines in pool: %d", llmAnswersPool.WaitingTasks())
			logger.Debugf("Finish LLM connector due to %s", ctx.Err().Error())
			if outputError != nil {
				return outputError
			}
			return nil
		}
	}
}

func (c *Character) RepoChecker(ctx context.Context, pool *pond.WorkerPool, msgOut chan models.Carriage) error {
	buckets, err := c.db.GetTgBuckets()
	if err != nil {
		c.backoff.Reset()
		return err
	}
	if len(buckets) == 0 {
		c.backoff.Reset()
		return nil
	}
	// logger.Debugf("Checking %d buckets", len(buckets))
	counter := 0
	for _, bkt := range buckets {
		// logger.Debugf("Checking bucket %s", bkt)
		ctxBkt, err := c.db.GetCtxBucket(bkt)
		if err != nil {
			return err
		}
		silence, err := ctxBkt.Get("silent")
		// s := string(silence)
		// logger.Debugln(reflect.TypeOf(silence), s)
		if err != nil {
			return err
		}
		if silence != nil && bytes.Equal(silence, []byte("true")) {
			logger.Debugf("Silence on bucket %d", bkt)
			continue
		}
		lastMsg, err := ctxBkt.GetLastMessage()
		if err != nil {
			return err
		}
		if lastMsg == nil || lastMsg.Text == "" || lastMsg.Role != openai.ChatMessageRoleUser {
			continue
		}

		// logger.Debugf("Checking bucket %s", bkt)
		pool.Submit(func() {
			c.CooldownAnswer(ctx, bkt, msgOut)
		})
		counter++
	}

	if counter == 0 {
		c.backoff.Reset()
	}
	return nil
}

func combinedCleanup(msg string) string {
	msg = utils.CleanupThinking(msg)
	msg = utils.CleanupTag(msg, "<username>", "</username>")
	msg = utils.CleanupTag(msg, "<instructions>", "</instructions>")
	msg = utils.CleanupTag(msg, "<related_message>", "</related_message>")
	return msg
}
