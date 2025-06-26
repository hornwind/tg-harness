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
	"github.com/hornwind/tg-harness/internal/utils"
	"github.com/hornwind/tg-harness/pkg/logging"
	openai "github.com/sashabaranov/go-openai"
	tele "gopkg.in/telebot.v4"
)

var (
	logger = logging.GetLogger()

	greetInstruction = `
Тебя добавили в группу. Стоит поприветствовать всех от лица своего перcонажа и представиться.
Если поприветствуют в ответ, не стоит представляться дважды, просто поддерживай разговор от лица персонажа.
`
)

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
	Character *ai.Character
	msgIn     chan models.Carriage
	msgOut    chan models.Message
	LLMSend   chan models.Carriage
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
		msgIn:   make(chan models.Carriage),
		msgOut:  make(chan models.Message),
		LLMSend: make(chan models.Carriage),
	}

	aiclient := ai.NewClient(o.OpenAIApiKey, "http://192.168.66.148:16800/v1")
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
	modelCfg := ai.ModelConfig{
		Model:            "unsloth/qwen3/qwen3-32b-ud-q5_k_xl.gguf",
		Temperature:      0.7,
		TopP:             0.95,
		FrequencyPenalty: 1.1,
		PresencePenalty:  1,
		// N:                10,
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
	go o.lmConnection.Character.RunLMConnector(ctx, o.lmConnection.msgIn, o.lmConnection.msgOut)

	// o.mainCr.ChatTemplateKwargs = map[string]any{"enable_thinking": false}

	o.botKeeper(ctx)

	<-ctx.Done()
	return nil
}

func (o *routerOptions) botKeeper(ctx context.Context) error {
	if o.Bot == nil {
		return fmt.Errorf("bot is nil")
	}
	chBotAlive := make(chan struct{}, 1)

	// Handle all messages
	// o.Bot.Handle(tele.OnText, func(c tele.Context) error {
	// 	msg := c.Message()
	// 	if msg == nil {
	// 		return nil
	// 	}

	// 	// Store the message
	// 	o.mu.Lock()
	// 	(*o.messages) = append((*o.messages), *msg)
	// 	// Trim messages if we exceed the limit
	// 	if len(*o.messages) > o.messageLimit {
	// 		(*o.messages) = (*o.messages)[len(*o.messages)-o.messageLimit:]
	// 	}
	// 	o.mu.Unlock()

	// 	logger.Infof("Stored message from %s: %s", msg.Sender.Username, msg.Text)
	// 	return nil
	// })

	o.Bot.Handle(tele.OnText, o.aiReplyHandler)

	// Handle /getlast
	// o.Bot.Handle("/getlast", func(c tele.Context) error {
	// 	lastMessages := o.GetLastMessages(3)
	// 	for _, msg := range lastMessages {
	// 		c.Send(msg.Text)
	// 	}
	// 	return nil
	// })

	o.Bot.Handle(tele.OnAddedToGroup, func(c tele.Context) error {
		// c.Send("Added to group, Hello!")
		c.Notify(tele.Typing)
		instruction := greetInstruction

		// msgToLLM := fmt.Sprintf("<username>ALL</username>\n<instructions>%s</instructions>", instruction)
		// logger.Debug(msgToLLM)

		instMsg := models.NewMessage("ALL", openai.ChatMessageRoleDeveloper, "", instruction)
		o.lmConnection.msgIn <- models.Carriage{
			MsgType:   "needReply",
			Recipient: c.Chat().Recipient(),
			ChatID:    c.Chat().ID,
			Msg:       instMsg,
		}

		//TODO add timeout
		for {
			select {
			case msg := <-o.lmConnection.msgOut:
				return c.Send(msg.Text)
			case <-time.After(4 * time.Second):
				c.Notify(tele.Typing)
			}
		}
	})

	o.Bot.Handle(tele.OnReply, o.aiReplyHandler)

	o.Bot.Handle("/ping", func(c tele.Context) error {
		return c.Send("pong")
	})

	// TODO TRIGGER
	// teleCtx := o.Bot.NewContext(tele.Update{
	// 	Message: &tele.Message{
	// 		Chat: &tele.Chat{
	// 			ID:   -4954912271,
	// 			Type: tele.ChatGroup,
	// 		},
	// 		Sender: &tele.User{
	// 			Username: o.Bot.Me.Username,
	// 		},
	// 		// Text: "instructions for new message",
	// 	},
	// })
	// o.Bot.Trigger(tele.OnText, teleCtx)

	go func() {
		for {
			select {
			case <-ctx.Done():
				return
			case carriage := <-o.lmConnection.LLMSend:
				text := carriage.Msg.Text
				if text == "" {
					continue
				}
				logger.Debugln("Sending message", text)
				// if err := teleCtx.Send(text); err != nil {
				// 	logger.Error(err)
				// }
			}
		}
	}()

	chBotAlive <- struct{}{}
	for {
		select {
		case <-ctx.Done():
			logger.Debug("Stopping bot")
			close(chBotAlive)
			o.Bot.Stop()
			return nil
		case <-chBotAlive:
			go func() {
				defer func() {
					logger.Warn("Recovering bot")
					chBotAlive <- struct{}{}
				}()
				o.Bot.Start()
			}()
		}
	}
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
func (o *routerOptions) aiHandler(c tele.Context) error {
	msg := c.Message()
	if msg == nil {
		return nil
	}
	// Store the message
	// o.mu.Lock()
	// (*o.messages) = append((*o.messages), *msg)
	// Trim messages if we exceed the limit
	// if len(*o.messages) > o.messageLimit {
	// 	(*o.messages) = (*o.messages)[len(*o.messages)-o.messageLimit:]
	// }
	// o.mu.Unlock()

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

	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	logger.Debugf("Received message from recipient %s, chat id %d", recipient, chatID)

	msgToLLM := models.NewMessage(msg.Sender.Username, openai.ChatMessageRoleUser, msg.Text, "")
	logger.Debug("Sended message to LLM:", msgToLLM.String())
	o.lmConnection.msgIn <- models.Carriage{
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}

	//TODO add timeout
	for {
		select {
		case msg := <-o.lmConnection.msgOut:
			return c.Send(msg.Text)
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
	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	logger.Debugf("Received message from recipient %s, chat id %d", recipient, chatID)
	msg := models.NewMessage(tgMsg.Sender.Username, openai.ChatMessageRoleUser, tgMsg.Text, "")
	carriage := models.Carriage{
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msg,
	}
	o.lmConnection.msgIn <- carriage
	return nil
}

func (o *routerOptions) aiReplyHandler(c tele.Context) error {
	msg := c.Message()
	if msg == nil {
		return nil
	}

	// Store the message
	// o.mu.Lock()
	// (*o.messages) = append((*o.messages), *msg)
	// // Trim messages if we exceed the limit
	// if len(*o.messages) > o.messageLimit {
	// 	(*o.messages) = (*o.messages)[len(*o.messages)-o.messageLimit:]
	// }
	// o.mu.Unlock()

	logger.Infof("Stored message from %s", msg.Sender.Username)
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
	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	logger.Debugf("Received message from recipient %s, chat id %d", recipient, chatID)
	msgToLLM := models.NewMessage(msg.Sender.Username, openai.ChatMessageRoleUser, msg.Text, "")
	o.lmConnection.msgIn <- models.Carriage{
		MsgType:   "needReply",
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}

	//TODO add timeout
	for {
		select {
		case msg := <-o.lmConnection.msgOut:
			return c.Reply(msg.Text)
		case <-time.After(3 * time.Second):
			c.Notify(tele.Typing)
		}
	}
}
