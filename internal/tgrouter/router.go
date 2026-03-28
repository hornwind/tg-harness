package tgrouter

import (
	"bytes"
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/msghandler"
	"github.com/hornwind/tg-harness/internal/ai/notifier"
	"github.com/hornwind/tg-harness/internal/ai/worker"
	"github.com/hornwind/tg-harness/internal/cron"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	tgmd "github.com/hornwind/tg-harness/pkg/goldmark-tgmd"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/utils"
	goopenai "github.com/sashabaranov/go-openai"
	"github.com/tmc/langchaingo/textsplitter"
	"golang.org/x/sync/errgroup"
	tele "gopkg.in/telebot.v4"
)

var (
	logger = logging.GetLogger()
)

// ChatWhitelist is a middleware that restricts access to specific chats
// For group chats, it checks if chat ID is in allowChatList
// For private chats, it checks if user ID is in allowUserList
func (o *routerOptions) ChatWhitelist() tele.MiddlewareFunc {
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

			o.mu.RLock()
			// For private chats, check if user is in allowUserList
			if chat.Type == tele.ChatPrivate {
				userID := sender.ID
				if _, ok := o.allowUserMap[userID]; ok {
					o.mu.RUnlock()
					return next(c) // User is allowed, proceed
				}

				// User not in allow list, skip processing
				o.mu.RUnlock()
				return c.Accept()
			}

			// For group chats, check if chat is in allowChatList
			chatID := chat.ID
			if _, ok := o.allowChatMap[chatID]; ok {
				o.mu.RUnlock()
				return next(c) // Chat is allowed, proceed
			}

			// Chat not in allow list, skip processing
			o.mu.RUnlock()
			return c.Accept()
		}
	}
}

type routerOptions struct {
	mu                       sync.RWMutex // Mutex to protect messages slice
	TgToken                  string
	LogLevel                 string
	OpenAIApiKey             string
	MainSystemPromptFilePath string
	DbPath                   string
	DB                       models.Repository
	Bot                      *tele.Bot
	greetInstruction         string
	allowUserMap             map[int64]struct{}
	allowChatMap             map[int64]struct{}
	// New fields for QueuePool integration
	queueIntegration *QueueIntegration
	// Cron system components (nil if disabled)
	cronScheduler  *cron.Scheduler
	cronController *cron.Controller
}

func NewRouterOptions() *routerOptions {
	return &routerOptions{}
}

func getTelegramParseMode() tele.ParseMode {
	parseMode := config.GetConfig().ParseMode
	switch parseMode {
	case "MarkdownV2":
		return tele.ModeMarkdownV2
	case "Markdown":
		return tele.ModeMarkdown
	case "HTML":
		return tele.ModeHTML
	default:
		return tele.ModeDefault
	}
}

func (o *routerOptions) Run(ctx context.Context) (err error) {
	if err := logger.SetLogLevel(o.LogLevel); err != nil {
		return fmt.Errorf("failed to set log level: %w", err)
	}

	path := filepath.Join(o.DbPath, "data.db")
	o.DB, err = bboltstor.OpenOrCreateRepository(path, "contexts")
	if err != nil {
		return err
	}
	defer o.DB.Close()

	cfg := config.GetConfig()
	if len(cfg.Models) == 0 {
		return fmt.Errorf("no models configured in config")
	}
	o.greetInstruction = cfg.GreetPrompt

	o.mu.Lock()
	o.allowUserMap = utils.ListToMap(cfg.AllowUsers)
	o.allowChatMap = utils.ListToMap(cfg.AllowGroups)
	o.mu.Unlock()

	settings := tele.Settings{
		Token:       o.TgToken,
		Synchronous: true,
		Poller: &tele.LongPoller{
			Timeout: 10 * time.Second,
		},
		ParseMode: getTelegramParseMode(),
		// ParseMode: tele.ModeMarkdownV2,
	}

	logger.Info("Bot settings prepared")

	bot, err := tele.NewBot(settings)
	if err != nil {
		return fmt.Errorf("failed to create bot: %w", err)
	}

	o.Bot = bot
	logger.Info("Bot created")

	// Initialize queue integration
	o.queueIntegration = NewQueueIntegration()
	eg, egCtx := errgroup.WithContext(ctx)

	// Register backends from configuration using new package structure
	core.FillRegistry(cfg)

	// Initialize message handler
	// Tool factories are registered internally in MessageHandler constructor,
	// eliminating the need for manual deferred registration.
	msghandler.NewMessageHandler(o.DB)
	logger.Info("Message handler initialized with tool factories")

	// Initialize cron system if enabled
	cronCfg := cfg.GetCronTasksConfig()
	if cronCfg.Enabled {
		if err := o.initCronSystem(egCtx, cronCfg); err != nil {
			logger.WithError(err).Error("Failed to initialize cron system - cron features disabled")
			// Continue without cron - graceful degradation
		}
	} else if len(cronCfg.Jobs) > 0 {
		logger.Warn("Cron jobs defined but cron_tasks.enabled is false")
	}

	// Initialize and start AI receiver with supervisor using new worker package
	supervisor := worker.NewSupervisor(egCtx, 10, 100)
	supervisor.Start(0) // Start with 0 generic workers, dedicated workers will be spawned as needed

	// Configure consumer system using new worker package
	consumerConfig := &worker.ConsumerConfig{
		Repository:       o.DB,
		ResponseInterval: 30 * time.Second, // Generate interval responses every 30 seconds
	}
	worker.SetConsumerConfig(consumerConfig)

	// Start response monitoring from queue
	eg.Go(func() error {
		return o.queueIntegration.StartResponseMonitoring(egCtx, o.handleQueueResponse)
	})

	eg.Go(func() error {
		return o.botKeeper(egCtx, supervisor)
	})

	return eg.Wait()
}

func (o *routerOptions) botKeeper(ctx context.Context, supervisor *worker.Supervisor) error {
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
	o.Bot.Handle(tele.OnText, func(c tele.Context) error {
		return o.aiStoreHandler(ctx, c)
	}, o.ChatWhitelist())

	logger.Debug("Adding handler for added to group")
	o.Bot.Handle(tele.OnAddedToGroup, func(c tele.Context) error {
		return o.aiNewGroupHandler(ctx, c)
	}, o.ChatWhitelist())

	logger.Debug("Adding handler for reply messages")
	o.Bot.Handle(tele.OnReply, func(c tele.Context) error {
		return o.aiReplyHandler(ctx, c)
	}, o.ChatWhitelist())

	// o.Bot.Handle("/compactContextPercentage", func(c tele.Context) error {
	// 	args := c.Args()
	// 	percentStr := args[0]
	// 	percentage, err := strconv.ParseUint(percentStr, 10, 64)
	// 	if err != nil {
	// 		return err
	// 	}
	// 	// TODO: implement context compaction trigger
	// 	return nil
	// }, o.ChatWhitelist())

	logger.Debug("Starting bot")
	o.Bot.Start()

	<-ctx.Done()
	logger.Debug("Stopping bot")
	o.Bot.Stop()

	logger.Debug("Stopping supervisor")
	supervisor.Stop()

	// Stop cron system (scheduler first, then controller)
	if o.cronScheduler != nil {
		logger.Debug("Stopping cron scheduler")
		o.cronScheduler.Stop()
	}
	if o.cronController != nil {
		logger.Debug("Stopping cron controller")
		o.cronController.Stop()
	}

	// Close ToolExecutor and MCP connections
	logger.Debug("Closing tool executor")
	if err := msghandler.CloseToolExecutor(); err != nil {
		logger.WithError(err).Error("Failed to close tool executor")
	}

	// Stop the health checker if it's running
	hc := core.GetHealthChecker()
	if hc.IsRunning() {
		logger.Info("Stopping health checker")
		if err := hc.Stop(); err != nil {
			logger.WithError(err).Warn("health checker stopped with error")
		} else {
			logger.Info("health checker stopped successfully")
		}
	}

	return nil
}

// initCronSystem initializes the cron scheduler and controller.
// On failure, returns error but does not block bot startup (graceful degradation).
func (o *routerOptions) initCronSystem(ctx context.Context, cfg *config.CronTasksConfig) error {
	// Create shared trigger channel
	triggerCh := make(chan struct{}, 1)

	// Set global trigger channel for schedule_reminder tool
	cron.SetTriggerChan(triggerCh)

	// Build controller config
	controllerInterval, _ := cfg.GetControllerInterval()
	archiveInterval, _ := cfg.GetArchiveInterval()
	archiveAfter, _ := cfg.GetArchiveAfter()

	controllerCfg := cron.ControllerConfig{
		ControllerInterval: controllerInterval,
		ArchiveInterval:    archiveInterval,
		ArchiveAfter:       archiveAfter,
		ArchiveDir:         cfg.ArchiveDir,
	}

	// Get dependencies from existing singletons
	backendRegistry := core.GetBackendRegistry()
	toolExecutor := msghandler.GetMessageHandler().GetToolExecutor()

	// Create adapters for controller (controller uses models.Repository directly now)
	backendRegistryAdapter := newCronBackendRegistryAdapter(backendRegistry)
	toolExecutorAdapter := newCronToolExecutorAdapter(toolExecutor)
	agentExecutor := newCronAgentExecutorAdapter()
	responseSender := newCronResponseSenderAdapter(o.queueIntegration)
	promptSubmitter := newCronPromptSubmitterAdapter(o.queueIntegration)

	// Create controller (must start before scheduler)
	controller, err := cron.NewController(
		controllerCfg,
		o.DB, // models.Repository directly - controller uses GetRunBucket()
		triggerCh,
		backendRegistryAdapter,
		toolExecutorAdapter,
		responseSender,
		promptSubmitter,
		agentExecutor,
	)
	if err != nil {
		return fmt.Errorf("failed to create cron controller: %w", err)
	}
	o.cronController = controller

	// Create scheduler with repo adapter
	schedulerRepo := newCronSchedulerRepoAdapter(o.DB)
	scheduler, err := cron.NewScheduler(cfg, schedulerRepo, triggerCh)
	if err != nil {
		return fmt.Errorf("failed to create cron scheduler: %w", err)
	}
	o.cronScheduler = scheduler

	// Start controller first (processes runs as soon as they're created)
	if err := controller.Start(ctx); err != nil {
		return fmt.Errorf("failed to start cron controller: %w", err)
	}
	logger.Info("Cron controller started")

	// Start scheduler
	scheduler.Start()
	logger.WithInt("jobs", len(cfg.Jobs)).Info("Cron scheduler started")

	// Log any registration errors
	for _, regErr := range scheduler.GetRegistrationErrors() {
		logger.WithError(regErr).Warn("Cron job registration error")
	}

	return nil
}

// ai handler
func (o *routerOptions) aiNewGroupHandler(ctx context.Context, c tele.Context) error {
	logger.Debug("Invited to new group")
	msg := c.Message()
	if msg == nil {
		return nil
	}

	//nolint:errcheck // Notify error is not critical for typing indicator
	c.Notify(tele.Typing)
	instruction := o.greetInstruction

	chat := c.Chat().Type
	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	logger.Debugf("Invited to new group, chat id %d, chat type %s", chatID, chat)
	msgToLLM := models.NewMessage(true, c.Message().ID, "ALL", goopenai.ChatMessageRoleUser, "", instruction, "")
	// Send to queue instead of lmConnection
	carriage := models.Carriage{
		MsgType:   "mention",
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}
	if err := o.queueIntegration.SendMessageToQueue(ctx, &carriage); err != nil {
		logger.Errorf("Failed to send message to queue: %v", err)
		return err
	}

	return c.Accept()
}

func (o *routerOptions) aiStoreHandler(ctx context.Context, c tele.Context) error {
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
			return o.Bot.Trigger(o.aiAnswerByMention(ctx, c), c)
		}
		// o.Bot.Trigger(o.aiAnswerByMention(c), c)
		// return nil
	}

	logger.Debugf("Received message from sender %s, chat id %d, chatUsername %s", tgMsg.Sender.Username, chatID, c.Chat().Username)
	msg := models.NewMessage(true, c.Message().ID, tgMsg.Sender.Username, goopenai.ChatMessageRoleUser, tgMsg.Text, "", repliedText)
	carriage := models.Carriage{
		Recipient: recipient,
		ChatID:    chatID,
		MsgType:   fmt.Sprint(chatType),
		Msg:       msg,
	}
	// Send to queue instead of lmConnection
	if err := o.queueIntegration.SendMessageToQueue(ctx, &carriage); err != nil {
		logger.Errorf("Failed to send message to queue: %v", err)
		return err
	}
	//nolint:errcheck // Accept error is not critical for message processing
	return c.Accept()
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

func (o *routerOptions) aiAnswerByMention(ctx context.Context, c tele.Context) error {
	msg := c.Message()
	if msg == nil {
		return nil
	}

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

	if c.Chat().Type == tele.ChatSuperGroup {
		logger.Debug("Reset supergroup thread id")
		c.Message().ThreadID = 0
	}
	logger.Debugf("Received message from recipient %s, chat id %d, chat type %s", recipient, chatID, chat)

	msgText := strings.ReplaceAll(msg.Text, "@"+o.Bot.Me.Username, o.Bot.Me.FirstName)
	logger.Debugf("Mention %s replaced to \"%s\"", "@"+o.Bot.Me.Username, o.Bot.Me.FirstName)
	msgToLLM := models.NewMessage(true, c.Message().ID, msg.Sender.Username, goopenai.ChatMessageRoleUser, msgText, "", repliedMsg)
	// Send to queue instead of lmConnection
	carriage := models.Carriage{
		MsgType:   "mention",
		ReplyTo:   c.Message().ID,
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}
	if err := o.queueIntegration.SendMessageToQueue(ctx, &carriage); err != nil {
		logger.Errorf("Failed to send message to queue: %v", err)
		return err
	}

	return c.Accept()
}

func (o *routerOptions) aiReplyHandler(ctx context.Context, c tele.Context) error {
	logger.Debug("triggered aiReplyHandler")
	msg := c.Message()
	if msg == nil {
		return nil
	}

	// Check if ReplyTo is nil to prevent panic
	if c.Message().ReplyTo == nil {
		logger.Debug("Skip reply message - no ReplyTo found")
		return nil
	}

	if c.Message().ReplyTo.Sender.Username != o.Bot.Me.Username {
		logger.Debug("Skip reply message")
		return nil
	}

	chat := c.Chat().Type
	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	repliedMsg := ""
	if c.Message().ReplyTo != nil {
		repliedMsg = c.Message().ReplyTo.Text
	}

	if c.Chat().Type == tele.ChatSuperGroup {
		logger.Debug("Reset supergroup thread id")
		c.Message().ThreadID = 0
	}
	logger.Debugf("Received message from recipient %s, chat id %d, chat type %s", recipient, chatID, chat)
	msgToLLM := models.NewMessage(true, c.Message().ID, msg.Sender.Username, goopenai.ChatMessageRoleUser, msg.Text, "", repliedMsg)
	// Send to queue instead of lmConnection
	carriage := models.Carriage{
		ReplyTo:   c.Message().ID,
		MsgType:   "reply",
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}
	if err := o.queueIntegration.SendMessageToQueue(ctx, &carriage); err != nil {
		logger.Errorf("Failed to send message to queue: %v", err)
		return err
	}

	return c.Accept()
}

// handleQueueResponse handles responses from the queue and sends them to Telegram
func (o *routerOptions) handleQueueResponse(carriage *models.Carriage) {
	if carriage == nil || (carriage.Msg == nil && carriage.MsgType != "image") {
		logger.Debug("Skipping empty message send")
		return
	}
	var text string

	if carriage.Msg != nil {
		text = utils.CleanupMessage(carriage.Msg.Text)
	}
	notifier := notifier.GetNotifier()
	if tgParseMode := getTelegramParseMode(); tgParseMode != tele.ModeDefault && tgParseMode != tele.ModeHTML {
		var buf bytes.Buffer
		md := tgmd.TGMD()
		err := md.Convert([]byte(text), &buf)
		if err != nil {
			logger.Error(err)
		}
		text = buf.String()
	}

	splitter := textsplitter.NewMarkdownTextSplitter(
		textsplitter.WithChunkSize(3800),
		// textsplitter.WithChunkOverlap(0),
		textsplitter.WithKeepSeparator(true),
		textsplitter.WithCodeBlocks(true),
	)

	chunks, err := splitter.SplitText(text)
	if err != nil {
		logger.Error(err)
	}

	// Send message based on message type
	switch carriage.MsgType {
	case "response", "reply_response":
		for _, chunk := range chunks {
			if chunk == "" {
				logger.Debug("Skipping empty message send")
				return
			}
			logger.Debugf("Sending %s message to chat %d", carriage.MsgType, carriage.ChatID)
			teleCtx := o.Bot.NewContext(tele.Update{
				Message: &tele.Message{
					Chat: &tele.Chat{
						ID: carriage.ChatID,
					},
					Sender: &tele.User{
						Username: o.Bot.Me.Username,
					},
					Text: chunk,
				},
			})
			notifier.NotifyStop(carriage.ChatID)
			logger.Debugf("Sending reply message to msg %d", carriage.ReplyTo)
			if carriage.ReplyTo != 0 {
				replyCtx := o.Bot.NewContext(tele.Update{
					Message: &tele.Message{
						ID: carriage.ReplyTo,
						Chat: &tele.Chat{
							ID: carriage.ChatID,
						},
						Sender: &tele.User{
							Username: o.Bot.Me.Username,
						},
						Text: chunk,
					},
				})
				// sendOpts := telebot.SendOptions{
				// 	ReplyTo: &tele.Message{
				// 		ID: carriage.ReplyTo,
				// 		Chat: &tele.Chat{
				// 			ID: carriage.ChatID,
				// 		},
				// 	},
				// }
				// if _, err := o.Bot.Reply(&tele.Message{ID: carriage.ReplyTo, Chat: &tele.Chat{ID: carriage.ChatID}}, text); err != nil {
				// 	logger.Errorf("Error sending reply: %v", err)
				// }
				// if _, err := o.Bot.Reply(&tele.Chat{ID: carriage.ChatID}, text, sendOpts); err != nil {
				// 	logger.Errorf("Error sending reply: %v", err)
				// }
				if err := replyCtx.Reply(chunk); err != nil {
					logger.Errorf("Error sending message: %v", err)
				}
				// } else {
				// 	if err := teleCtx.Send(text); err != nil {
				// 		logger.Errorf("Error sending message: %v", err)
				// 	}
			} else {
				if err := teleCtx.Send(chunk); err != nil {
					logger.Errorf("Error sending message: %v", err)
				}
			}
			time.Sleep(100 * time.Millisecond)
		}
	case "interval_response":
		for _, chunk := range chunks {
			// text := utils.CleanupMessage(carriage.Msg.Text)
			if chunk == "" {
				logger.Debug("Skipping empty message send")
				return
			}
			logger.Debugf("Sending %s message to chat %d", carriage.MsgType, carriage.ChatID)
			teleCtx := o.Bot.NewContext(tele.Update{
				Message: &tele.Message{
					Chat: &tele.Chat{
						ID: carriage.ChatID,
					},
					Sender: &tele.User{
						Username: o.Bot.Me.Username,
					},
					Text: chunk,
				},
			})
			notifier.NotifyStop(carriage.ChatID)
			if err := teleCtx.Send(chunk); err != nil {
				logger.Errorf("Error sending message: %v", err)
			}
			time.Sleep(100 * time.Millisecond)
		}
	case "image":
		text := "generated image"
		// if carriage.Msg != nil {
		// 	text = utils.CleanupMessage(carriage.Msg.Text)
		// }
		file := tele.FromDisk(carriage.Images[0])

		logger.WithString("FilePath", file.FileLocal).
			Debugf("Sending %s message to chat %d", carriage.MsgType, carriage.ChatID)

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
		p := &tele.Photo{File: file}
		album := tele.Album{p}
		album.SetCaption(chunks[0])
		notifier.NotifyStop(carriage.ChatID)
		if err := teleCtx.SendAlbum(album); err != nil {
			logger.Errorf("Error sending message: %v", err)
		}

	case "notifier":
		// Handle typing notification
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
		//nolint:errcheck // Notify error is not critical for typing indicator
		teleCtx.Notify(tele.Typing)
	default:
		logger.Warnf("Unknown message type: %s", carriage.MsgType)
	}
}
