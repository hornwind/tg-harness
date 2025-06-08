package tgrouter

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/logging"
	openai "github.com/sashabaranov/go-openai"
	tele "gopkg.in/telebot.v4"
)

var logger = logging.GetLogger()

const (
	defaultMessageLimit = 1000 // Default maximum number of messages to store
)

type routerOptions struct {
	messages     []tele.Message
	mu           sync.RWMutex // Mutex to protect messages slice
	messageLimit int          // Maximum number of messages to store
	TgToken      string
	LogLevel     string
	OpenAIApiKey string
	Bot          *tele.Bot
}

func NewRouterOptions() *routerOptions {
	return &routerOptions{
		messages:     make([]tele.Message, 0),
		messageLimit: defaultMessageLimit,
	}
}

// SetMessageLimit sets the maximum number of messages to store
func (o *routerOptions) SetMessageLimit(limit int) {
	if limit <= 0 {
		limit = defaultMessageLimit
	}
	o.messageLimit = limit
}

func (o *routerOptions) Run(ctx context.Context) error {
	if err := logger.SetLogLevel(o.LogLevel); err != nil {
		return fmt.Errorf("failed to set log level: %w", err)
	}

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

	// Handle all messages
	o.Bot.Handle(tele.OnText, func(c tele.Context) error {
		msg := c.Message()
		if msg == nil {
			return nil
		}

		// Store the message
		o.mu.Lock()
		o.messages = append(o.messages, *msg)
		// Trim messages if we exceed the limit
		if len(o.messages) > o.messageLimit {
			o.messages = o.messages[len(o.messages)-o.messageLimit:]
		}
		o.mu.Unlock()

		logger.Infof("Stored message from %s: %s", msg.Sender.Username, msg.Text)
		return nil
	})

	o.Bot.Handle(tele.OnAddedToGroup, func(c tele.Context) error {
		c.Send("Added to group, Hello!")
		return nil
	})

	// Handle all other types of messages (photos, documents, etc.)
	// o.Bot.Handle(tele.OnMedia, func(c tele.Context) error {
	// 	msg := c.Message()
	// 	if msg == nil {
	// 		return nil
	// 	}

	// 	// Store the message
	// 	o.mu.Lock()
	// 	o.messages = append(o.messages, *msg)
	// 	// Trim messages if we exceed the limit
	// 	if len(o.messages) > o.messageLimit {
	// 		o.messages = o.messages[len(o.messages)-o.messageLimit:]
	// 	}
	// 	o.mu.Unlock()

	// 	logger.Infof("Stored media message from %s", msg.Sender.Username)
	// 	return nil
	// })

	o.Bot.Handle("/ping", func(c tele.Context) error {
		return c.Send("pong")
	})

	bot.Start()
	return nil
}

// GetLastMessages returns the last n messages from the stored messages
func (o *routerOptions) GetLastMessages(n int) []tele.Message {
	o.mu.RLock()
	defer o.mu.RUnlock()

	if n <= 0 || len(o.messages) == 0 {
		return nil
	}

	if n > len(o.messages) {
		n = len(o.messages)
	}

	// Return the last n messages
	return o.messages[len(o.messages)-n:]
}

func (o *routerOptions) GetModelClient() (*openai.Client, error) {
	openaiClient := openai.NewClient(o.OpenAIApiKey)

	return openaiClient, nil
}
