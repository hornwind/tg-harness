package tgrouter

import (
	"context"
	"fmt"
	"log"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/utils"
	openai "github.com/sashabaranov/go-openai"
	"golang.org/x/sync/errgroup"
	tele "gopkg.in/telebot.v4"
)

var (
	logger = logging.GetLogger()

	greetInstruction = ""
	// 	`
	// Тебя добавили в группу. Стоит поприветствовать всех от лица своего перcонажа и представиться.
	// Если поприветствуют в ответ, не стоит представляться дважды, просто поддерживай разговор от лица персонажа.
	// `
	allowUserMap = map[int64]struct{}{}
	allowChatMap = map[int64]struct{}{}
)

// ChatWhitelist is a middleware that restricts access to specific chats
// For group chats, it checks if chat ID is in allowChatList
// For private chats, it checks if user ID is in allowUserList
func ChatWhitelist() tele.MiddlewareFunc {
	return func(next tele.HandlerFunc) tele.HandlerFunc {
		return func(c tele.Context) error {
			chat := c.Chat()
			sender := c.Sender()

			// Check if chat is nil
			if chat == nil {
				return fmt.Errorf("chat is nil")
			}

			// Check if sender is nil
			if sender == nil {
				return fmt.Errorf("sender is nil")
			}

			// For private chats, check if user is in allowUserList
			if chat.Type == tele.ChatPrivate {
				userID := sender.ID
				if _, ok := allowUserMap[userID]; ok {
					return next(c) // User is allowed, proceed
				}

				// User not in allow list, skip processing
				return nil
			}

			// For group chats, check if chat is in allowChatList
			chatID := chat.ID
			if _, ok := allowChatMap[chatID]; ok {
				return next(c) // Chat is allowed, proceed
			}

			// Chat not in allow list, skip processing
			return nil
		}
	}
}

const (
	defaultMessageLimit = 100 // Default maximum number of messages to store
)

type routerOptions struct {
	mu                       sync.RWMutex // Mutex to protect messages slice
	TgToken                  string
	LogLevel                 string
	OpenAIApiKey             string
	MainSystemPromptFilePath string
	DbPath                   string
	DB                       models.Repository
	ContextBucket            models.ContextBucket
	messages                 *[]tele.Message
	messageLimit             int // Maximum number of messages to store
	Bot                      *tele.Bot
	lmConnection             *lmConnection
}

func NewRouterOptions() *routerOptions {
	messages := make([]tele.Message, 0, defaultMessageLimit)

	return &routerOptions{
		messages:     &messages,
		messageLimit: defaultMessageLimit,
	}
}

type lmConnection struct {
	Character        *ai.Character
	msgToLLM         chan models.Carriage
	msgFromLLM       chan models.Carriage
	immediateAnswers chan models.Carriage
}

// SetMessageLimit sets the maximum number of messages to store
func (o *routerOptions) SetMessageLimit(limit int) {
	if limit <= 0 {
		limit = defaultMessageLimit
	}
	o.messageLimit = limit
}

func (o *routerOptions) Run(ctx context.Context) (err error) {
	if err := logger.SetLogLevel(o.LogLevel); err != nil {
		return fmt.Errorf("failed to set log level: %w", err)
	}

	path := fmt.Sprintf("%s/%s", o.DbPath, "data.db") // TODO improve parsing
	o.DB, err = bboltstor.OpenOrCreateRepository(path, "contexts")
	if err != nil {
		log.Fatal(err)
	}
	defer o.DB.Close()

	// o.ContextBucket, err = o.DB.GetContextBucket()
	// if err != nil {
	// 	log.Fatal(err)
	// }
	cfg := config.GetConfig()
	greetInstruction = cfg.GreetPrompt

	allowUserMap = utils.ListToMap(cfg.AllowUsers)
	allowChatMap = utils.ListToMap(cfg.AllowGroups)

	settings := tele.Settings{
		Token:       o.TgToken,
		Synchronous: true,
		Poller: &tele.LongPoller{
			Timeout: 10 * time.Second,
		},
	}

	logger.Info("Bot settings prepared")

	bot, err := tele.NewBot(settings)
	if err != nil {
		return fmt.Errorf("failed to create bot: %w", err)
	}

	o.Bot = bot
	logger.Info("Bot created")

	o.lmConnection = &lmConnection{
		msgToLLM:         make(chan models.Carriage),
		msgFromLLM:       make(chan models.Carriage),
		immediateAnswers: make(chan models.Carriage),
	}

	aiclient := ai.NewClient(cfg.Models[0].ApiKey, cfg.Models[0].Url)
	sysPrompt, err := utils.ReadFile(o.MainSystemPromptFilePath)
	sysPrompt = strings.TrimPrefix(sysPrompt, "\n")
	if err != nil {
		return err
	}
	charOpt := ai.CharacterOptions{
		Role:         "assistant",
		Name:         "agent",
		SystemPrompt: sysPrompt,
		DB:           o.DB,
	}
	// modelCfg := ai.ModelConfig{
	// 	Model:            "unsloth/qwen3/qwen3-32b-ud-q5_k_xl.gguf",
	// 	Temperature:      0.67,
	// 	TopP:             0.95,
	// 	FrequencyPenalty: 1.1,
	// 	PresencePenalty:  1,
	// 	// N:                10,
	// }
	// modelCfg := ai.ModelConfig{
	// 	Model:            "unsloth/gemma/gemma-3-27b-it-qat-q6_k.gguf",
	// 	Temperature:      0.8,
	// 	TopP:             0.95,
	// 	FrequencyPenalty: 1.25,
	// 	PresencePenalty:  1,
	// 	// N:                10,
	// }
	// modelCfg := ai.ModelConfig{
	// 	Model:            "gemma@q4_k_xl", // "gemma@f16",
	// 	Temperature:      0.8,
	// 	TopP:             0.95,
	// 	FrequencyPenalty: 1.25,
	// 	PresencePenalty:  1,
	// }

	modelCfg := ai.ModelConfig{
		Model:            cfg.Models[0].Model,
		Temperature:      cfg.Models[0].Temperature,
		TopP:             cfg.Models[0].TopP,
		FrequencyPenalty: cfg.Models[0].FrequencyPenalty,
		PresencePenalty:  cfg.Models[0].PresencePenalty,
	}

	o.lmConnection.Character, err = ai.NewCharacter(aiclient, charOpt, modelCfg)
	if err != nil {
		return err
	}
	// o.lmConnection.character = ai.GetSimpleLLM(aiclient)
	o.lmConnection.Character.SetCleanupThinking(true)

	if o.lmConnection.Character.Name != "" {
		o.Bot.SetMyName(o.lmConnection.Character.Name, "en")
	}

	eg, egCtx := errgroup.WithContext(ctx)

	eg.Go(func() error {
		return o.lmConnection.Character.LLMPoolConnector(egCtx, o.lmConnection.msgToLLM, o.lmConnection.msgFromLLM, o.lmConnection.immediateAnswers)
	})

	// go o.lmConnection.Character.RunLMConnector(ctx, o.lmConnection.msgIn, o.lmConnection.msgOut)

	// o.mainCr.ChatTemplateKwargs = map[string]any{"enable_thinking": false}

	// o.botKeeper(ctx)
	eg.Go(func() error {
		return o.botKeeper(egCtx)
	})

	return eg.Wait()
}

func (o *routerOptions) botKeeper(ctx context.Context) error {
	if o.Bot == nil {
		return fmt.Errorf("bot is nil")
	}
	// chBotAlive := make(chan struct{}, 1)
	// security check allowed chats
	// -4954912271 group
	// 818959511   user
	// o.Bot.Use(middleware.Whitelist(-4954912271))

	logger.Debug("Adding ping handler")
	o.Bot.Handle("/ping", func(c tele.Context) error {
		return c.Reply("pong")
	})

	logger.Debug("Adding handler for text messages")
	o.Bot.Handle(tele.OnText, o.aiStoreHandler, ChatWhitelist())

	logger.Debug("Adding handler for added to group")
	o.Bot.Handle(tele.OnAddedToGroup, o.aiNewGroupHandler, ChatWhitelist())

	logger.Debug("Adding handler for reply messages")
	o.Bot.Handle(tele.OnReply, o.aiReplyHandler, ChatWhitelist())

	logger.Debug("Adding message receiver goroutine")
	go func() {
		for {
			select {
			case <-ctx.Done():
				return
			case carriage := <-o.lmConnection.msgFromLLM:
				if carriage.Msg == nil && carriage.MsgType == "notifier" {
					teleCtx := o.Bot.NewContext(tele.Update{
						Message: &tele.Message{
							Chat: &tele.Chat{
								ID: carriage.ChatID,
							},
							Sender: &tele.User{
								Username: o.Bot.Me.Username,
							},
						},
					})
					teleCtx.Notify(tele.Typing)
					continue
				}
				text := carriage.Msg.Text
				if text == "" {
					continue
				}
				if carriage.MsgType == "answer" {
					logger.Debugln("Sending message to", carriage.ChatID)
					teleCtx := o.Bot.NewContext(tele.Update{
						Message: &tele.Message{
							Chat: &tele.Chat{
								ID: carriage.ChatID,
							},
							Sender: &tele.User{
								Username: o.Bot.Me.Username,
							},
							Text: text,
						},
					})
					if err := teleCtx.Send(text); err != nil {
						logger.Errorln("Error sending message:", err)
					}
				}
			}
		}
	}()

	logger.Debug("Starting bot")
	o.Bot.Start()

	<-ctx.Done()
	logger.Debug("Stopping bot")
	o.Bot.Stop()
	return nil
}

// GetLastMessages returns the last n messages from the stored messages
func (o *routerOptions) GetLastMessages(n int) []tele.Message {
	o.mu.RLock()
	defer o.mu.RUnlock()

	if n <= 0 || len(*o.messages) == 0 {
		return nil
	}

	if n > len(*o.messages) {
		n = len(*o.messages)
	}

	// Return the last n messages
	return (*o.messages)[len(*o.messages)-n:]
}

func (o *routerOptions) GetModelClient() (*openai.Client, error) {
	openaiClient := openai.NewClient(o.OpenAIApiKey)

	return openaiClient, nil
}

// ai handler
func (o *routerOptions) aiNewGroupHandler(c tele.Context) error {
	logger.Debug("Invited to new group")
	msg := c.Message()
	if msg == nil {
		return nil
	}

	c.Notify(tele.Typing)
	instruction := greetInstruction

	chat := c.Chat().Type
	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	logger.Debugf("Invited to new group, chat id %d, chat type %s", chatID, chat)
	msgToLLM := models.NewMessage("ALL", openai.ChatMessageRoleUser, "", instruction, "")
	o.lmConnection.msgToLLM <- models.Carriage{
		MsgType:   "groupGreet",
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}

	//TODO add timeout
	for {
		select {
		case msg := <-o.lmConnection.immediateAnswers:
			return c.Send(msg.Msg.Text)
		case <-time.After(3 * time.Second):
			c.Notify(tele.Typing)
		}
	}
}

func (o *routerOptions) aiStoreHandler(c tele.Context) error {
	tgMsg := c.Message()
	if tgMsg == nil {
		return nil
	}

	if c.Message().ReplyTo != nil {
		logger.Debugln("Check replyTo sender:", c.Message().ReplyTo.Sender.Username, "bot username:", o.Bot.Me.Username)
		if c.Message().ReplyTo.Sender.Username == o.Bot.Me.Username {
			logger.Debug("Skip bot message")
			return nil
		}
	}
	logger.Debug("triggered aiStoreHandler")

	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	chatType := c.Chat().Type
	repliedMsg := c.Message().ReplyTo
	repliedText := ""
	if repliedMsg != nil && repliedMsg.Text != "" {
		logger.Debugf("Received message from sender %s, chat id %d, chatUsername %s, replied message: %s", tgMsg.Sender.Username, chatID, c.Chat().Username, repliedMsg.Text)
		repliedText = repliedMsg.Text
	}
	//  Received entities:  [{mention 28 9  <nil>  }]
	entities := c.Message().Entities
	if len(entities) > 0 {
		if o.myMention(tgMsg.Text, entities) {
			// logger.Debugf(
			// 	"Received message from sender %s, chat id %d, chatUsername %s, my mention %s, replied message: %s",
			// 	tgMsg.Sender.Username,
			// 	chatID, c.Chat().Username,
			// 	utils.GetMention(tgMsg.Text, entities[0].Offset, entities[0].Length),
			// 	repliedMsg.Text,
			// )
			o.Bot.Trigger(o.aiAnswerByMention(c), c)
			return nil
		}
		// o.Bot.Trigger(o.aiAnswerByMention(c), c)
		// return nil
	}

	// logger.Debugf("Received message from sender %s, chat id %d, chatUsername %s", tgMsg.Sender.Username, chatID, c.Chat().Username)
	msg := models.NewMessage(tgMsg.Sender.Username, openai.ChatMessageRoleUser, tgMsg.Text, "", repliedText)
	carriage := models.Carriage{
		Recipient: recipient,
		ChatID:    chatID,
		MsgType:   fmt.Sprint(chatType),
		Msg:       msg,
	}
	o.lmConnection.msgToLLM <- carriage
	c.Accept()
	return nil
}

func (o *routerOptions) myMention(msg string, entities tele.Entities) bool {
	if entities == nil {
		return false
	}
	if len(entities) <= 0 {
		return false
	}

	for _, e := range entities {
		if e.Type == "mention" {
			mentionText := utils.GetMention(msg, e.Offset, e.Length)
			if mentionText == "@"+o.Bot.Me.Username {
				return true
			}
		}
	}

	return false
}

func (o *routerOptions) aiAnswerByMention(c tele.Context) error {
	msg := c.Message()
	if msg == nil {
		return nil
	}
	c.Notify(tele.Typing)

	if c.Chat().Type == tele.ChatSuperGroup {
		logger.Debug("Reset supergroup thread id")
		c.Message().ThreadID = 0
	}

	chat := c.Chat().Type
	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	repliedMsg := ""
	if c.Message().ReplyTo != nil {
		repliedMsg = c.Message().ReplyTo.Text
	}
	logger.Debugf("Received message from recipient %s, chat id %d, chat type %s", recipient, chatID, chat)
	msgToLLM := models.NewMessage(msg.Sender.Username, openai.ChatMessageRoleUser, msg.Text, "", repliedMsg)
	o.lmConnection.msgToLLM <- models.Carriage{
		MsgType:   "reply",
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}

	if c.Chat().Type == tele.ChatSuperGroup {
		logger.Debug("Reset supergroup thread id")
		c.Message().ThreadID = 0
	}
	for {
		select {
		case msg := <-o.lmConnection.immediateAnswers:
			return c.Reply(msg.Msg.Text)
		case <-time.After(3 * time.Second):
			c.Notify(tele.Typing)
		}
	}
}

func (o *routerOptions) aiReplyHandler(c tele.Context) error {
	logger.Debug("triggered aiReplyHandler")
	msg := c.Message()
	if msg == nil {
		return nil
	}
	if c.Message().ReplyTo.Sender.Username != o.Bot.Me.Username {
		logger.Debug("Skip reply message")
		return nil
	}

	// logger.Infof("Stored message from %s", msg.Sender.Username)
	// u := msg.Sender.Usernames
	// logger.Debug("Test Usernames:", u)

	c.Notify(tele.Typing)

	// msgToLLM := fmt.Sprintf("<username>%s</username>\n%s", msg.Sender.Username, msg.Text)
	// logger.Debug(msgToLLM)

	// ccm := openai.ChatCompletionMessage{
	// 	Role:    openai.ChatMessageRoleUser,
	// 	Name:    msg.Sender.Username,
	// 	Content: msgToLLM,
	// }

	chat := c.Chat().Type
	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	repliedMsg := ""
	if c.Message().ReplyTo != nil {
		repliedMsg = c.Message().ReplyTo.Text
	}
	logger.Debugf("Received message from recipient %s, chat id %d, chat type %s", recipient, chatID, chat)
	msgToLLM := models.NewMessage(msg.Sender.Username, openai.ChatMessageRoleUser, msg.Text, "", repliedMsg)
	o.lmConnection.msgToLLM <- models.Carriage{
		MsgType:   "reply",
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}

	if c.Chat().Type == tele.ChatSuperGroup {
		logger.Debug("Reset supergroup thread id")
		c.Message().ThreadID = 0
	}
	for {
		select {
		case msg := <-o.lmConnection.immediateAnswers:
			return c.Reply(msg.Msg.Text)
		case <-time.After(3 * time.Second):
			c.Notify(tele.Typing)
		}
	}
}
