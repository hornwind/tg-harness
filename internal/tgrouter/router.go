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
	"golang.org/x/sync/errgroup"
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
	// modelCfg := ai.ModelConfig{
	// 	Model:            "unsloth/qwen3/qwen3-32b-ud-q5_k_xl.gguf",
	// 	Temperature:      0.67,
	// 	TopP:             0.95,
	// 	FrequencyPenalty: 1.1,
	// 	PresencePenalty:  1,
	// 	// N:                10,
	// }
	modelCfg := ai.ModelConfig{
		Model:            "gemma@q8_k_xl",
		Temperature:      1,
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
	o.Bot.Handle(tele.OnText, o.aiStoreHandler)

	// Handle /getlast
	// o.Bot.Handle("/getlast", func(c tele.Context) error {
	// 	lastMessages := o.GetLastMessages(3)
	// 	for _, msg := range lastMessages {
	// 		c.Send(msg.Text)
	// 	}
	// 	return nil
	// })

	// TODO add specific answer
	logger.Debug("Adding handler for added to group")
	o.Bot.Handle(tele.OnAddedToGroup, func(c tele.Context) error {
		// c.Send("Added to group, Hello!")
		c.Notify(tele.Typing)
		instruction := greetInstruction

		// msgToLLM := fmt.Sprintf("<username>ALL</username>\n<instructions>%s</instructions>", instruction)
		// logger.Debug(msgToLLM)

		instMsg := models.NewMessage("ALL", openai.ChatMessageRoleDeveloper, "", instruction)
		o.lmConnection.msgToLLM <- models.Carriage{
			MsgType:   "needReply",
			Recipient: c.Chat().Recipient(),
			ChatID:    c.Chat().ID,
			Msg:       instMsg,
		}

		//TODO add timeout
		for {
			select {
			case msg := <-o.lmConnection.msgFromLLM:
				return c.Send(msg.Msg.Text)
			case <-time.After(4 * time.Second):
				c.Notify(tele.Typing)
			}
		}
	})

	o.Bot.Handle(tele.OnReply, o.aiReplyHandler)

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
					teleCtx.Send(text)
				}
			}
		}
	}()

	// chBotAlive <- struct{}{}
	// for {
	// 	select {
	// 	case <-ctx.Done():
	// 		logger.Debug("Stopping bot")
	// 		close(chBotAlive)
	// 		o.Bot.Stop()
	// 		return nil
	// 	case <-chBotAlive:
	// 		go func() {
	// 			defer func() {
	// 				logger.Warn("Recovering bot")
	// 				chBotAlive <- struct{}{}
	// 			}()
	// 			o.Bot.Start()
	// 		}()
	// 	}
	// }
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
	o.lmConnection.msgToLLM <- models.Carriage{
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}

	//TODO add timeout
	for {
		select {
		case msg := <-o.lmConnection.msgFromLLM:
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

	logger.Debugf("Received message from sender %s, chat id %d, chatUsername %s", tgMsg.Sender.Username, chatID, c.Chat().Username)
	msg := models.NewMessage(tgMsg.Sender.Username, openai.ChatMessageRoleUser, tgMsg.Text, "")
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

	chat := c.Chat().Type
	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	repliedMsg := c.Message().ReplyTo
	logger.Debugf("Received message from recipient %s, chat id %d, chat type %s", recipient, chatID, chat)
	msgToLLM := models.NewMessage(msg.Sender.Username, openai.ChatMessageRoleUser, msg.Text, repliedMsg.Text)
	o.lmConnection.msgToLLM <- models.Carriage{
		MsgType:   "reply",
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}

	//TODO add timeout
	for {
		select {
		case msg := <-o.lmConnection.immediateAnswers:
			return c.Reply(msg.Msg.Text)
		case <-time.After(3 * time.Second):
			c.Notify(tele.Typing)
		}
	}
}
