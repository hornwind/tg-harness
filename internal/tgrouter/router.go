package tgrouter

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/dreaming"
	"github.com/hornwind/tg-harness/internal/ai/msghandler"
	"github.com/hornwind/tg-harness/internal/ai/notifier"
	"github.com/hornwind/tg-harness/internal/ai/stickers"
	"github.com/hornwind/tg-harness/internal/ai/worker"
	"github.com/hornwind/tg-harness/internal/commands"
	"github.com/hornwind/tg-harness/internal/cron"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	tgmd "github.com/hornwind/tg-harness/pkg/goldmark-tgmd"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/utils"
	goopenai "github.com/sashabaranov/go-openai"
	"golang.org/x/sync/errgroup"
	tele "gopkg.in/telebot.v4"
)

var (
	logger = logging.GetLogger()
)

// imagesDir is the local folder for downloaded Telegram images.
// It is a package var (not const) so intake tests can override it with a
// temp directory (spec Decision 7). It MUST stay in sync with the vision
// tool's imagesDir in internal/ai/tools/vision/ (both use the literal
// "./images"); downloaded paths are only analyzable while they agree.
var imagesDir = "./images"

// imageDownloader decouples the intake handler from *tele.Bot so the handler
// is unit-testable without a real Telegram token. Production wires the bot via
// teleBotDownloader; tests inject a fake.
type imageDownloader interface {
	FileByID(fileID string) (tele.File, error)
	Download(file *tele.File, localPath string) error
}

// teleBotDownloader adapts *tele.Bot to imageDownloader.
type teleBotDownloader struct {
	bot *tele.Bot
}

func (d *teleBotDownloader) FileByID(fileID string) (tele.File, error) {
	return d.bot.FileByID(fileID)
}

func (d *teleBotDownloader) Download(file *tele.File, localPath string) error {
	return d.bot.Download(file, localPath)
}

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
				return nil
			}

			// For group chats, check if chat is in allowChatList
			chatID := chat.ID
			if _, ok := o.allowChatMap[chatID]; ok {
				o.mu.RUnlock()
				return next(c) // Chat is allowed, proceed
			}

			// Chat not in allow list, skip processing
			o.mu.RUnlock()
			return nil
		}
	}
}

// AdminOnly returns a middleware that admits only senders in the admin
// user set. A denial drops the update silently after an audit record; it
// never replies. The preceding ChatWhitelist has already rejected nil
// senders, so the sender is dereferenced without a nil check here.
func (o *routerOptions) AdminOnly(command string) tele.MiddlewareFunc {
	return func(next tele.HandlerFunc) tele.HandlerFunc {
		return func(c tele.Context) error {
			sender := c.Sender()
			o.mu.RLock()
			_, ok := o.adminUserMap[sender.ID]
			o.mu.RUnlock()
			if ok {
				return next(c)
			}
			logger.WithString("component", "tgrouter").
				WithInt64("chatID", c.Chat().ID).
				WithInt64("senderID", sender.ID).
				WithString("command", command).
				Warn("admin command denied")
			return nil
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
	// adminUserMap holds the configured admin senders; admin command
	// endpoints consult it (read lock only) at dispatch time. adminIDs is
	// the deduplicated, sorted view of the configured admin users the
	// startup menu pass iterates; adminGroupIDs is the deduplicated,
	// sorted view of the allow-groups configuration (every group, not an
	// admin subset); botUserID is the bot's own user ID the menu
	// inventory is keyed by.
	adminUserMap  map[int64]struct{}
	adminIDs      []int64
	adminGroupIDs []int64
	botUserID     int64
	// New fields for QueuePool integration
	queueIntegration *QueueIntegration
	// downloader abstracts Telegram file download for testability (TASK-006).
	// nil defaults to a teleBotDownloader wrapping o.Bot at Run time.
	downloader      imageDownloader
	stickerCaptions stickers.Store
	// albumBuffer batches Telegram media-group photos into one carriage
	// (TASK-008, FR-7). nil until initialized in Run; intake tests that do not
	// exercise albums leave it nil.
	albumBuffer *albumBuffer
	// Cron system components (nil if disabled)
	cronScheduler  *cron.Scheduler
	cronController *cron.Controller
	// graphMemory is the router-owned memory service handle: non-nil only
	// when graphmemory is enabled and the wiring succeeded; nil when the
	// feature is disabled or startup degraded. The shutdown path closes it
	// before the bbolt repository.
	graphMemory graphMemoryHandle
	// dreamingBuffer is the single dreaming buffer instance: the capture
	// closure wired during Run and the later coordinator construction must
	// share one buffer so captures and runs observe the same files. nil
	// only before Run wires it.
	dreamingBuffer *dreaming.Buffer
	// notifyStop ends a chat's typing indicator. nil resolves to the real
	// notifier singleton inside stopTyping, so every constructor of
	// routerOptions gets working behavior without explicit wiring; tests
	// inject a counter to observe stop calls.
	notifyStop func(int64)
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

// dedupSortedIDs returns ids deduplicated and sorted ascending; nil stays nil.
func dedupSortedIDs(ids []int64) []int64 {
	out := slices.Clone(ids)
	slices.Sort(out)
	return slices.Compact(out)
}

func (o *routerOptions) Run(ctx context.Context) (err error) {
	// Queue depth metrics register unconditionally, before any early
	// return and before the metrics server gate, so series availability
	// never depends on the server being enabled or on Run failing later.
	metrics.RegisterQueueMetrics(queueDepthSnapshot)
	if err := logger.SetLogLevel(o.LogLevel); err != nil {
		return fmt.Errorf("failed to set log level: %w", err)
	}

	path := filepath.Join(o.DbPath, "data.db")
	repo, err := bboltstor.OpenOrCreateRepository(path, "contexts")
	if err != nil {
		return err
	}
	o.DB = repo
	o.stickerCaptions = bboltstor.NewStickerCaptionStore(repo)
	defer o.DB.Close()

	cfg := config.GetConfig()
	if len(cfg.Models) == 0 {
		return fmt.Errorf("no models configured in config")
	}
	o.greetInstruction = cfg.GreetPrompt

	o.mu.Lock()
	o.allowUserMap = utils.ListToMap(cfg.AllowUsers)
	o.allowChatMap = utils.ListToMap(cfg.AllowGroups)
	o.adminUserMap = utils.ListToMap(cfg.AdminUsers)
	o.adminIDs = dedupSortedIDs(cfg.AdminUsers)
	o.adminGroupIDs = dedupSortedIDs(cfg.AllowGroups)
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

	// The bot identity needs the created bot, so it cannot join the allow
	// map snapshot earlier in Run; it takes the same mutex as that
	// snapshot. bot.Me is populated by the bot constructor's getMe.
	o.mu.Lock()
	o.botUserID = bot.Me.ID
	o.mu.Unlock()

	// Publish the bot identity before the message handler constructs the tool
	// executor; tool initialization reads the provider during construction.
	registerBotIdentity(bot.Me.ID)

	// Initialize queue integration
	o.queueIntegration = NewQueueIntegration()
	// Default downloader wraps the bot; tests inject a fake before calling
	// the handler directly.
	if o.downloader == nil {
		o.downloader = &teleBotDownloader{bot: bot}
	}
	// Album buffer flushes carriages through queueIntegration, so it must be
	// constructed after queueIntegration is wired (TASK-008, FR-7).
	if o.albumBuffer == nil {
		o.albumBuffer = newAlbumBuffer(o)
	}
	eg, egCtx := errgroup.WithContext(ctx)

	// Register backends from configuration using new package structure
	if err := core.FillRegistry(cfg); err != nil {
		return fmt.Errorf("failed to register backends: %w", err)
	}

	// Initialize message handler
	// Tool factories are registered internally in MessageHandler constructor,
	// eliminating the need for manual deferred registration.
	msghandler.NewMessageHandler(o.DB)
	logger.Info("Message handler initialized with tool factories")
	if executor := msghandler.GetMessageHandler().GetToolExecutor(); executor != nil {
		initializeStickerTool(cfg.StickerSet, bot.StickerSet, executor.RegisterTool)
	}

	// Graph-memory wiring sits between handler construction and the first
	// registry consumer: the handler's tool executor and its current tools
	// exist by now, and cron, consumers, and tool-catalog snapshots read
	// the registry only after this point. Disabled config leaves this a
	// no-op with zero footprint.
	o.graphMemory, err = o.wireGraphMemory(egCtx, msghandler.GetMessageHandler().GetToolExecutor(), repo)
	// A wiring failure degrades: the decision logs the mandated Error line
	// and returns nil so startup continues without graph memory; a
	// non-nil return is the abort path.
	if abortErr := graphMemoryStartupDecision(err); abortErr != nil {
		return abortErr
	}

	// Registered after the repository-open defer above, so deferred calls
	// run in reverse order and the service close (drain plus the owned
	// engine close) executes BEFORE the bbolt repository close on every
	// exit path from here on, including the worker-config and supervisor
	// failures further down. Borrowed resources are never closed here.
	defer o.closeGraphMemory()

	// Dreaming capture seam: one closure over one buffer instance reaches
	// both manager construction paths that commit compactions. The
	// MessageHandler setter feeds newCtxManager (the tool, pinned-memory,
	// and on-demand compaction paths); the package-level ctxwiring setter
	// feeds NewManager (the static-context path). Enablement is decided
	// inside the closure at capture time from the dreaming config, so a
	// chat without a dreaming job captures nothing and a chat enabled
	// later starts from its next compaction with no backfill.
	o.dreamingBuffer = dreaming.NewBuffer(cfg.GetDreamingConfig().BufferDir)
	dreamingCapture := o.dreamingBuffer.CaptureFunc()
	msghandler.GetMessageHandler().SetDreamingCaptureFunc(dreamingCapture)
	ctxwiring.SetCaptureFunc(dreamingCapture)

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

	// Configure the consumer system before any worker can start: consumers
	// read this configuration at spawn time, and Start refuses to run with
	// it missing.
	consumerConfig := &worker.ConsumerConfig{
		Repository:      o.DB,
		Handler:         msghandler.GetMessageHandler(),
		PrepareStickers: stickers.NewService(o.stickerCaptions).Enrich,
		RecoverAccumulationAck: func(ctx context.Context, chatID int64) error {
			return msghandler.RecoverAccumulationAck(ctx, o.DB, chatID)
		},
	}
	worker.SetConsumerConfig(consumerConfig)

	// Initialize and start AI receiver with supervisor using new worker
	// package; the worker tunables come from the validated configuration.
	workerCfg := config.GetConfig().GetWorkerConfig()
	idleRetire, err := workerCfg.GetIdleRetireTimeout()
	if err != nil {
		return fmt.Errorf("invalid worker config: %w", err)
	}
	suspendCooldown, err := workerCfg.GetSuspendCooldown()
	if err != nil {
		return fmt.Errorf("invalid worker config: %w", err)
	}
	supervisor := worker.NewSupervisor(egCtx, worker.SupervisorOptions{
		PoolMaxWorkers:    workerCfg.PoolMaxWorkers,
		PoolQueueSize:     workerCfg.PoolQueueSize,
		IdleRetireTimeout: idleRetire,
		SuspendCooldown:   suspendCooldown,
	})
	if err := supervisor.Start(0); err != nil { // 0 generic workers; dedicated workers spawn as needed
		return fmt.Errorf("failed to start worker supervisor: %w", err)
	}

	// Metrics endpoint is gated on config: when disabled, no listener starts
	// and no goroutine is spawned. When enabled, the server runs in a single
	// non-fatal goroutine -- a bind failure is logged but never cancels the
	// errgroup, so telemetry outages never affect chat availability.
	if cfg.Metrics.Enabled {
		ms := metrics.NewMetricsServer(cfg.Metrics.Addr, cfg.Metrics.Path)
		eg.Go(func() error {
			return runMetricsServer(egCtx, ms)
		})
		logging.GetLogger().
			WithString("component", "metrics").
			WithString("addr", cfg.Metrics.Addr).
			WithString("path", ms.Path()).
			Info("metrics endpoint enabled")
	} else {
		logging.GetLogger().
			WithString("component", "metrics").
			Info("metrics endpoint disabled (metrics.enabled=false)")
	}

	// Start response monitoring from queue
	eg.Go(func() error {
		return o.queueIntegration.StartResponseMonitoring(egCtx, o.handleQueueResponse)
	})

	eg.Go(func() error {
		return o.botKeeper(egCtx, supervisor)
	})

	return eg.Wait()
}

// runMetricsServer runs the Prometheus scrape endpoint in a single goroutine
// that is non-fatal to the errgroup. Any serve or bind error is logged and the
// goroutine returns nil, so a telemetry failure never tears down the bot. On
// errgroup cancellation the server is shut down with a fresh timeout context
// (egCtx is already canceled by then) so in-flight scrapes can finish.
func runMetricsServer(egCtx context.Context, ms *metrics.MetricsServer) error {
	// Buffered one-slot channel: ListenAndServe sends its error here. Cap 1
	// guarantees the inner goroutine never blocks if egCtx fires first.
	errCh := make(chan error, 1)

	// The single goroutine running ListenAndServe (via Serve).
	go func() {
		errCh <- ms.Serve()
	}()

	select {
	case <-egCtx.Done():
		// Errgroup teardown (another eg.Go returned an error, or a test
		// injected a cancellation). Use a fresh context: egCtx is already
		// canceled, and passing it would abort in-flight scrapes at once.
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := ms.Shutdown(shutdownCtx); err != nil {
			logging.GetLogger().
				WithString("component", "metrics").
				WithError(err).
				Warn("metrics server shutdown returned error")
		}
		// Wait for Serve to return after Shutdown so the goroutine exits.
		// ErrServerClosed is expected here; a different error still gets
		// logged rather than silently dropped.
		if serveErr := <-errCh; serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			logging.GetLogger().
				WithString("component", "metrics").
				WithError(serveErr).
				Warn("metrics server returned error on shutdown")
		}
		return nil
	case err := <-errCh:
		// Serve returned on its own (bind failure, etc.). ErrServerClosed is
		// the expected graceful-shutdown value; anything else is logged and
		// swallowed so the bot keeps running without a metrics endpoint.
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			logging.GetLogger().
				WithString("component", "metrics").
				WithError(err).
				Error("metrics server failed; bot continues without metrics endpoint")
		}
		return nil
	}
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

	o.registerHandlers(ctx)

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
	startDone := make(chan struct{})
	go func() {
		defer close(startDone)
		o.Bot.Start()
	}()

	<-ctx.Done()
	// Exactly one Stop for the whole lifetime: telebot's Stop blocks on an
	// unbuffered channel until Start's loop picks it up, and a second Stop
	// deadlocks. Never call Stop anywhere else.
	o.Bot.Stop()
	<-startDone // join: poller confirmed stopped before teardown begins
	logger.Debug("Bot stopped")

	// Stop the album buffer FIRST, before the supervisor/queue tear down: its
	// per-album AfterFunc timers call SendMessageToQueue, so they must be
	// disarmed while the queue is still intact. Abandons pending batches
	// (documented v1 behavior: never enqueue on shutdown).
	if o.albumBuffer != nil {
		logger.Debug("Stopping album buffer")
		o.albumBuffer.Stop()
	}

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

	// Close ToolExecutor and MCP connections. Guarded on the handler being
	// initialized: only Run constructs it, and a caller driving botKeeper
	// without Run must not crash teardown (CloseToolExecutor dereferences
	// the package singleton unconditionally).
	logger.Debug("Closing tool executor")
	if msghandler.GetMessageHandler() != nil {
		if err := msghandler.CloseToolExecutor(); err != nil {
			logger.WithError(err).Error("Failed to close tool executor")
		}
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

// registerHandlers wires every Telegram endpoint the bot serves. It must run
// before Bot.Start so the poller sees the handlers; native-dispatch tests
// call it directly against a bot whose poller never starts.
func (o *routerOptions) registerHandlers(ctx context.Context) {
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

	logger.Debug("Adding handler for photos")
	o.Bot.Handle(tele.OnPhoto, func(c tele.Context) error {
		return o.imageIntakeHandler(ctx, c, false)
	}, o.ChatWhitelist())

	logger.Debug("Adding handler for documents")
	o.Bot.Handle(tele.OnDocument, func(c tele.Context) error {
		return o.imageIntakeHandler(ctx, c, true)
	}, o.ChatWhitelist())
	o.Bot.Handle(tele.OnSticker, func(c tele.Context) error {
		return o.stickerIntakeHandler(ctx, c)
	}, o.ChatWhitelist())

	logger.Debug("Registering slash command endpoints")
	o.registerCommandEndpoints(ctx)
	o.runStartupMenuPass(ctx)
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
		ControllerInterval:       controllerInterval,
		ArchiveInterval:          archiveInterval,
		ArchiveAfter:             archiveAfter,
		ArchiveDir:               cfg.ArchiveDir,
		MainSystemPromptFilePath: config.GetConfig().MainSystemPromptFilePath,
		WikiDir:                  config.GetConfig().ChatWiki.WikiDir,
		WikiIndexPrompt:          config.GetConfig().ChatWiki.IndexPrompt,
	}

	// Get dependencies from existing singletons
	backendRegistry := core.GetBackendRegistry()
	toolExecutor := msghandler.GetMessageHandler().GetToolExecutor()

	// Create adapters for controller (controller uses models.Repository directly now)
	backendRegistryAdapter := newCronBackendRegistryAdapter(backendRegistry)
	toolExecutorAdapter := newCronToolExecutorAdapter(toolExecutor)
	agentExecutor := newCronAgentExecutorAdapter()
	agentResolver := newCronAgentResolverAdapter(agents.GetLoader())
	responseSender := newCronResponseSenderAdapter(o.queueIntegration)
	promptSubmitter := newCronPromptSubmitterAdapter(o.queueIntegration)
	// Dreaming coordinator, constructed here post-startup so tool
	// registration is already finalized when it captures the executor. It
	// borrows the shared agent pool for the process lifetime and never
	// stops it; the mutation gate rides the wired graph-memory service,
	// and without graph memory the coordinator refuses runs truthfully.
	dreamingGate, _ := o.graphMemory.(dreaming.MutationGate)
	poolTaskTimeout, timeoutErr := config.GetConfig().GetAgentPoolConfig().GetTaskTimeout()
	if timeoutErr != nil || poolTaskTimeout <= 0 {
		logger.WithError(timeoutErr).
			Warn("agent pool task timeout is unparsable; dreaming per-task timeouts fall back to the 60m default")
		poolTaskTimeout = 60 * time.Minute
	}
	dreamingCoordinator := dreaming.NewCoordinator(dreaming.CoordinatorDeps{
		Config:          config.GetConfig().GetDreamingConfig(),
		Buffer:          o.dreamingBuffer,
		Pool:            agentpool.GetManager().Pool(),
		Gate:            dreamingGate,
		Registry:        backendRegistry,
		Repo:            o.DB,
		Executor:        toolExecutor,
		Lifecycle:       ctx,
		PoolTaskTimeout: poolTaskTimeout,
	})
	dreamingHandler := newCronDreamingHandlerAdapter(dreamingCoordinator)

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
		agentResolver,
	)
	if err != nil {
		return fmt.Errorf("failed to create cron controller: %w", err)
	}
	o.cronController = controller

	// Injected before Start so no dreaming run can be processed unwired.
	controller.SetDreamingHandler(dreamingHandler)

	// Create scheduler with repo adapter
	schedulerRepo := newCronSchedulerRepoAdapter(o.DB)
	scheduler, err := cron.NewScheduler(cfg, schedulerRepo, triggerCh)
	if err != nil {
		return fmt.Errorf("failed to create cron scheduler: %w", err)
	}
	o.cronScheduler = scheduler

	// Dreaming rides the same scheduler and the same cron_tasks.enabled
	// gate that brought us here: non-empty jobs means registration, with
	// malformed jobs already rejected at config load. Registered before
	// Start so the first occurrence is scheduled from startup.
	if dreamingCfg := config.GetConfig().GetDreamingConfig(); len(dreamingCfg.Jobs) > 0 {
		if err := scheduler.RegisterDreamingJobs(dreamingCfg.Jobs); err != nil {
			return fmt.Errorf("failed to register dreaming jobs: %w", err)
		}
	}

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
		MsgType:   models.MsgTypeMention,
		Recipient: recipient,
		ChatID:    chatID,
		Msg:       msgToLLM,
	}
	if err := o.queueIntegration.SendMessageToQueue(ctx, &carriage); err != nil {
		logger.Errorf("Failed to send message to queue: %v", err)
		return err
	}

	return nil
}

func (o *routerOptions) aiStoreHandler(ctx context.Context, c tele.Context) error {
	tgMsg := c.Message()
	if tgMsg == nil {
		return nil
	}

	if o.isReplyToBot(tgMsg) {
		// telebot dispatches OnReply before OnText for a text reply; the
		// reply is already enqueued by aiReplyHandler. Enqueueing here too
		// would process the same user turn twice.
		return nil
	}
	logger.Debug("triggered aiStoreHandler")

	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	chatType := models.MsgTypePrivate
	switch c.Chat().Type {
	case tele.ChatGroup:
		chatType = models.MsgTypeGroup
	case tele.ChatSuperGroup:
		chatType = models.MsgTypeSupergroup
	case tele.ChatChannel:
		chatType = models.MsgTypeChannel
	}
	repliedMsg := c.Message().ReplyTo
	repliedText := buildRelatedMessage(chatID, repliedMsg)
	if repliedMsg != nil && repliedMsg.Text != "" {
		logger.Debugf("Received message from sender %s, chat id %d, chatUsername %s, replied message: %s", tgMsg.Sender.Username, chatID, c.Chat().Username, repliedMsg.Text)
	}
	//  Received entities:  [{mention 28 9  <nil>  }]
	entities := c.Message().Entities
	if len(entities) > 0 {
		if o.myMention(tgMsg.Text, entities) {
			return o.aiAnswerByMention(ctx, c)
		}
	}

	logger.Debugf("Received message from sender %s, chat id %d, chatUsername %s", tgMsg.Sender.Username, chatID, c.Chat().Username)
	msg := models.NewMessage(true, c.Message().ID, tgMsg.Sender.Username, goopenai.ChatMessageRoleUser, forwardedTag(tgMsg).wrap(tgMsg.Text), "", repliedText)
	carriage := models.Carriage{
		Recipient:      recipient,
		ChatID:         chatID,
		MsgType:        chatType,
		Msg:            msg,
		RelatedSticker: stickerMetadata(tgMsg.ReplyTo),
	}
	// Send to queue instead of lmConnection
	if err := o.queueIntegration.SendMessageToQueue(ctx, &carriage); err != nil {
		logger.Errorf("Failed to send message to queue: %v", err)
		return err
	}
	return nil
}

// imageIntakeHandler downloads an inbound image to imagesDir/tg_<chatID>_<msgID>,
// builds a carriage carrying the image path, and enqueues it. For documents,
// only image/* MIME types are processed; non-image documents are ignored.
//
// Implements Algorithm A (spec FR-2): intake, download, carriage construction,
// enqueue. The <list_of_images> block rendering (Algorithm B) is TASK-007;
// album batching (Algorithm E) is TASK-008.
func (o *routerOptions) imageIntakeHandler(ctx context.Context, c tele.Context, isDocument bool) error {
	tgMsg := c.Message()
	if tgMsg == nil {
		return nil
	}
	log := logging.GetLogger().WithString("component", "vision-intake")

	// Step 1: (Document only) gate to image/* MIME; (Photo) always an image.
	if isDocument {
		if tgMsg.Document == nil {
			return nil
		}
		if !strings.HasPrefix(tgMsg.Document.MIME, "image/") {
			log.WithString("mime", tgMsg.Document.MIME).Debug("non-image document ignored")
			return nil
		}
	} else {
		if tgMsg.Photo == nil {
			return nil
		}
	}

	chatID := c.Chat().ID
	msgID := tgMsg.ID

	// Step 2: obtain the file identifier.
	var fileID string
	if isDocument && tgMsg.Document != nil {
		fileID = tgMsg.Document.FileID
	} else if tgMsg.Photo != nil {
		fileID = tgMsg.Photo.FileID
	} else {
		return nil
	}

	// Step 3: use the same local path when downloading and quoting an image.
	localPath := localImagePath(chatID, tgMsg)

	// Step 4: ensure imagesDir exists, check context, then download.
	if err := os.MkdirAll(imagesDir, 0o755); err != nil {
		log.WithError(err).WithString("dir", imagesDir).Error("failed to create images directory")
		o.notifyIntakeFailure(c)
		return nil
	}

	// Context check BEFORE the download (telebot Download is not context-aware).
	if err := ctx.Err(); err != nil {
		log.WithError(err).Warn("intake canceled before download")
		return nil
	}

	// Resolve and download. Telegram's getFile limits downloads to ~20MB;
	// larger files fail (Decision Q11: let it fail with an actionable error).
	file, err := o.downloader.FileByID(fileID)
	if err != nil {
		log.WithError(err).WithString("fileID", fileID).Error("failed to resolve Telegram file")
		o.notifyIntakeFailure(c)
		return nil
	}
	if err := o.downloader.Download(&file, localPath); err != nil {
		log.WithError(err).WithString("path", localPath).Error("failed to download image")
		// A failed download can leave a truncated file behind; remove it so
		// the vision tool never analyzes a half-written image.
		if rmErr := os.Remove(localPath); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) {
			log.WithError(rmErr).WithString("path", localPath).Debug("failed to remove partial image")
		}
		o.notifyIntakeFailure(c)
		return nil
	}
	log.WithString("path", localPath).WithInt("msgID", msgID).Info("image downloaded")

	// Album branch (TASK-008, FR-7): if this photo belongs to a Telegram media
	// group (tgMsg.AlbumID != ""), do NOT enqueue here. Hand the downloaded
	// path off to the album buffer, which collects the whole group and
	// debounce-flushes it as a single carriage (all paths + album note). The
	// download already succeeded, so buffering here is safe even if the update
	// handler returns immediately after.
	if tgMsg.AlbumID != "" {
		return o.albumBuffer.add(c, localPath, tgMsg.Caption)
	}

	// Step 5: classify the turn (reply/mention/default) the same way text
	// messages are dispatched in aiStoreHandler/aiReplyHandler/
	// aiAnswerByMention. Photos only ever fire OnPhoto, so the image intake
	// must do this dispatch itself. replyToBot mirrors the nil-guarded check
	// in album.go; relatedMsg mirrors aiReplyHandler.
	replyToBot := o.isReplyToBot(tgMsg)
	relatedMsg := buildRelatedMessage(chatID, tgMsg.ReplyTo)

	chatTypeDefault := selectMsgType(c.Chat().Type)
	msgType, caption := o.classifyImageTurn(replyToBot, tgMsg.Caption, tgMsg.CaptionEntities, chatTypeDefault)
	imagePaths := []string{localPath}
	userText := forwardedTag(tgMsg).wrap(buildImageText(caption, imagePaths))

	// Step 6: build the Message and Carriage mirroring aiStoreHandler (same
	// MsgType routing so image carriages route identically to text carriages).
	// Sender may be nil for channel posts and some forwards; read the username
	// defensively (empty string is the documented fallback). NOTE: the
	// pre-existing aiStoreHandler (~router.go:498) is intentionally NOT touched
	// per task scope; only the new vision-intake code guards here.
	recipient := c.Chat().Recipient()
	sender := ""
	if tgMsg.Sender != nil {
		sender = tgMsg.Sender.Username
	}
	replyToID := 0
	if msgType == models.MsgTypeReply || msgType == models.MsgTypeMention {
		replyToID = msgID
	}
	msg := models.NewMessage(true, msgID, sender, goopenai.ChatMessageRoleUser, userText, "", relatedMsg)
	carriage := models.Carriage{
		Recipient:      recipient,
		ChatID:         chatID,
		MsgType:        msgType,
		ReplyTo:        replyToID,
		Msg:            msg,
		Images:         imagePaths,
		RelatedSticker: stickerMetadata(tgMsg.ReplyTo),
	}

	// Step 7: enqueue.
	if err := o.queueIntegration.SendMessageToQueue(ctx, &carriage); err != nil {
		log.WithError(err).Error("failed to send image carriage to queue")
		return err
	}
	return nil
}

// intakeFailureNotice is the plain-text notice sent to the user when an
// addressed image request cannot be downloaded. Deliberately static: telebot
// download errors embed the file URL, which carries the bot token, so the
// failure cause must never be interpolated into user-visible text (it stays
// in the error logs at the call sites).
const intakeFailureNotice = "Could not download the image you sent. It was not analyzed; please resend it, or send your question as plain text."

// notifyIntakeFailure tells the user their image could not be fetched, but
// only when the message actually addressed the bot: a reply to the bot, a
// caption, or a private chat. Uncaptioned group photos address nobody, and a
// notice per photo would flood the chat, so those failures stay log-only.
// The notice is forced to plain text (ModeDefault) so a configured markup
// parse mode can never make Telegram reject it; send failures are logged,
// never propagated.
func (o *routerOptions) notifyIntakeFailure(c tele.Context) {
	tgMsg := c.Message()
	chat := c.Chat()
	if tgMsg == nil || chat == nil {
		return
	}
	if !o.isReplyToBot(tgMsg) && tgMsg.Caption == "" && chat.Type != tele.ChatPrivate {
		return
	}
	if err := c.Reply(intakeFailureNotice, &tele.SendOptions{ParseMode: tele.ModeDefault}); err != nil {
		logging.GetLogger().
			WithString("component", "vision-intake").
			WithError(err).
			Warn("failed to send image intake failure notice")
	}
}

// classifyImageTurn decides how an inbound image (photo or image document)
// should route, mirroring the reply/mention dispatch that text messages get in
// aiStoreHandler/aiReplyHandler/aiAnswerByMention. Photos only ever fire
// OnPhoto, so the image intake must do this dispatch itself. replyToBot
// indicates the image is a Telegram reply to the bot; caption/entities are the
// media caption and its CaptionEntities (NOT Text/Entities - photos have none).
// defaultType is the chat-type-derived MsgType used when the image is neither
// reply nor mention. Returns the effective MsgType and the caption to render
// (@bot replaced by the bot first name on the mention path, matching
// aiAnswerByMention router.go:698).
func (o *routerOptions) classifyImageTurn(replyToBot bool, caption string, entities tele.Entities, defaultType models.MsgType) (models.MsgType, string) {
	if replyToBot {
		return models.MsgTypeReply, caption
	}
	if o.myMention(caption, entities) {
		return models.MsgTypeMention, strings.ReplaceAll(caption, fmt.Sprintf("@%s", o.Bot.Me.Username), o.Bot.Me.FirstName)
	}
	return defaultType, caption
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
	repliedMsg := buildRelatedMessage(chatID, msg.ReplyTo)

	if c.Chat().Type == tele.ChatSuperGroup {
		logger.Debug("Reset supergroup thread id")
		c.Message().ThreadID = 0
	}
	logger.Debugf("Received message from recipient %s, chat id %d, chat type %s", recipient, chatID, chat)

	msgText := strings.ReplaceAll(msg.Text, "@"+o.Bot.Me.Username, o.Bot.Me.FirstName)
	logger.Debugf("Mention %s replaced to \"%s\"", "@"+o.Bot.Me.Username, o.Bot.Me.FirstName)
	msgToLLM := models.NewMessage(true, c.Message().ID, msg.Sender.Username, goopenai.ChatMessageRoleUser, forwardedTag(msg).wrap(msgText), "", repliedMsg)
	// Send to queue instead of lmConnection
	carriage := models.Carriage{
		MsgType:        models.MsgTypeMention,
		ReplyTo:        c.Message().ID,
		Recipient:      recipient,
		ChatID:         chatID,
		Msg:            msgToLLM,
		RelatedSticker: stickerMetadata(msg.ReplyTo),
	}
	if err := o.queueIntegration.SendMessageToQueue(ctx, &carriage); err != nil {
		logger.Errorf("Failed to send message to queue: %v", err)
		return err
	}

	return nil
}

// isReplyToBot reports whether msg replies to one of this bot's own
// messages. Nil-safe: a missing ReplyTo or missing Sender (e.g. a
// channel-origin quoted message) is not a bot reply. Compares immutable
// user IDs, not usernames.
func (o *routerOptions) isReplyToBot(msg *tele.Message) bool {
	if msg == nil || msg.ReplyTo == nil || msg.ReplyTo.Sender == nil ||
		o.Bot == nil || o.Bot.Me == nil {
		return false
	}
	return msg.ReplyTo.Sender.ID == o.Bot.Me.ID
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

	if !o.isReplyToBot(msg) {
		logger.Debug("Skip reply message")
		return nil
	}

	chat := c.Chat().Type
	recipient := c.Chat().Recipient()
	chatID := c.Chat().ID
	repliedMsg := buildRelatedMessage(chatID, msg.ReplyTo)

	if c.Chat().Type == tele.ChatSuperGroup {
		logger.Debug("Reset supergroup thread id")
		c.Message().ThreadID = 0
	}
	logger.Debugf("Received message from recipient %s, chat id %d, chat type %s", recipient, chatID, chat)
	msgToLLM := models.NewMessage(true, c.Message().ID, msg.Sender.Username, goopenai.ChatMessageRoleUser, forwardedTag(msg).wrap(msg.Text), "", repliedMsg)
	// Send to queue instead of lmConnection
	carriage := models.Carriage{
		ReplyTo:        c.Message().ID,
		MsgType:        models.MsgTypeReply,
		Recipient:      recipient,
		ChatID:         chatID,
		Msg:            msgToLLM,
		RelatedSticker: stickerMetadata(msg.ReplyTo),
	}
	if err := o.queueIntegration.SendMessageToQueue(ctx, &carriage); err != nil {
		logger.Errorf("Failed to send message to queue: %v", err)
		return err
	}

	return nil
}

// registerCommandEndpoints wires every registry command as a telebot
// endpoint wrapped in the chat whitelist; admin-flagged commands
// additionally carry the AdminOnly privilege gate behind the whitelist
// (first-registered middleware runs outermost, so the chat gate precedes
// the privilege gate). Registry names are stored slash-less; the endpoint
// literal is built here. Must be called before Bot.Start so the poller
// sees the handlers.
func (o *routerOptions) registerCommandEndpoints(ctx context.Context) {
	for _, cmd := range commands.List() {
		name := cmd.Name()
		endpoint := fmt.Sprintf("/%s", name)
		mws := []tele.MiddlewareFunc{o.ChatWhitelist()}
		if commands.IsAdmin(name) {
			mws = append(mws, o.AdminOnly(name))
		}
		o.Bot.Handle(endpoint, func(c tele.Context) error {
			return o.commandIntakeHandler(ctx, c, name)
		}, mws...)
	}
}

// commandIntakeHandler wraps an incoming slash command into a command
// carriage and enqueues it to the sender's chat queue, serializing it with
// that chat's normal message processing. Runs inline in the poller
// goroutine: carriage build plus enqueue only, never any command work.
// Payload text after the command token is carried in Instructions and
// ignored by v1 commands.
func (o *routerOptions) commandIntakeHandler(ctx context.Context, c tele.Context, name string) error {
	tgMsg := c.Message()
	if tgMsg == nil {
		return nil
	}
	msg := models.NewMessage(true, tgMsg.ID, tgMsg.Sender.Username, goopenai.ChatMessageRoleUser, name, tgMsg.Payload, "")
	carriage := &models.Carriage{
		ChatID:    c.Chat().ID,
		MsgType:   models.MsgTypeCommand,
		Recipient: c.Chat().Recipient(),
		Msg:       msg,
	}
	if err := o.queueIntegration.SendMessageToQueue(ctx, carriage); err != nil {
		logger.WithError(err).
			WithInt64("chatID", carriage.ChatID).
			WithString("command", name).
			Error("failed to enqueue command carriage")
		return err
	}
	return nil
}

// runStartupMenuPass builds the pass parameters from the router state Run
// snapshotted and reconciles the command menus before Bot.Start. Failures
// inside the pass warn and continue; they never block startup.
func (o *routerOptions) runStartupMenuPass(ctx context.Context) {
	o.mu.RLock()
	adminIDs := o.adminIDs
	groupIDs := o.adminGroupIDs
	botID := o.botUserID
	o.mu.RUnlock()
	runMenuPass(ctx, menuPassParams{
		AdminIDs: adminIDs,
		GroupIDs: groupIDs,
		BotID:    botID,
		Uploader: newTeleMenuUploader(o.Bot),
		Path:     menuInventoryPath,
	})
}

// renderForMode converts text to the markup the configured parse mode
// requires: the Markdown modes go through the in-repo TGMD renderer (its
// escaping makes the output valid for Telegram), default and HTML modes
// pass the text through unchanged.
func (o *routerOptions) renderForMode(text string) string {
	if tgParseMode := getTelegramParseMode(); tgParseMode != tele.ModeDefault && tgParseMode != tele.ModeHTML {
		var buf bytes.Buffer
		md := tgmd.TGMD()
		err := md.Convert([]byte(text), &buf)
		if err != nil {
			logger.Error(err)
		}
		return buf.String()
	}
	return text
}

// isTerminalResponse reports whether handling a carriage of this type
// completes the chat's response delivery: every exit path of
// handleQueueResponse for these types ends the typing indicator exactly
// once. MsgTypeNotifier is deliberately excluded - stopping it would cancel
// the typing loop it drives.
func isTerminalResponse(msgType models.MsgType) bool {
	switch msgType {
	case models.MsgTypeReply, models.MsgTypeReplyResponse,
		models.MsgTypeIntervalResponse, models.MsgTypeOutputImages:
		return true
	default:
		return false
	}
}

// stopTyping ends the chat's typing indicator. A nil seam resolves to the
// notifier singleton, so bare routerOptions (tests, non-Run constructors)
// keep the production behavior without wiring.
func (o *routerOptions) stopTyping(chatID int64) {
	if o.notifyStop == nil {
		notifier.GetNotifier().NotifyStop(chatID)
		return
	}
	o.notifyStop(chatID)
}

// handleQueueResponse handles responses from the queue and sends them to Telegram.
// ctx comes from the response monitor and makes the whole delivery
// shutdown-aware: send retries abort their waits and the pacing between
// parts stops early, so a tearing-down bot never parks in a flood backoff.
//
// Typing-indicator lifecycle: terminal response types stop the chat's
// indicator exactly once via the deferred stopTyping, which covers every
// exit path below - early returns on empty or nil messages, attachment-only
// deliveries, image sends, and full multi-chunk text. MsgTypeNotifier is
// excluded (isTerminalResponse) because stopping it would cancel the typing
// loop it drives.
func (o *routerOptions) handleQueueResponse(ctx context.Context, carriage *models.Carriage) {
	if carriage == nil {
		logger.Debug("Skipping empty message send")
		return
	}
	if isTerminalResponse(carriage.MsgType) {
		defer o.stopTyping(carriage.ChatID)
	}
	if carriage.Msg == nil && carriage.MsgType != models.MsgTypeOutputImages && carriage.MsgType != models.MsgTypeOutputSticker {
		logger.Debug("Skipping empty message send")
		return
	}
	var text string

	if carriage.Msg != nil {
		text = utils.CleanupMessage(carriage.Msg.Text)
	}
	text = o.renderForMode(text)

	chunks, err := splitForTransport(text, getTelegramParseMode(), transportChunkLimit)
	if err != nil {
		logger.WithError(err).Warn("transport splitter failed; falling back to plain splitting")
		chunks = splitPlain(text, transportChunkLimit)
	}

	commonTeleUpdate := tele.Update{
		Message: &tele.Message{
			Chat: &tele.Chat{
				ID: carriage.ChatID,
			},
			Sender: &tele.User{
				Username: o.Bot.Me.Username,
			},
		},
	}

	// Send message based on message type
	switch carriage.MsgType {
	case models.MsgTypeOutputSticker:
		if carriage.StickerFileID == "" {
			logger.Warn("Skipping outgoing sticker without file ID")
			return
		}
		if err := sendWithRetry(ctx, "sticker", func() error {
			return o.Bot.NewContext(commonTeleUpdate).Send(&tele.Sticker{File: tele.File{FileID: carriage.StickerFileID}})
		}); err != nil {
			logger.WithError(err).Error("Failed to send sticker")
		}
	case models.MsgTypeReply, models.MsgTypeReplyResponse:
		plan := planAttachments(carriage)
		hasAttachments := plan.mode != attachmentNone
		deliveryLog := logging.GetLogger().
			WithString("component", "tgrouter").
			WithInt64("chatID", carriage.ChatID)
		sentChunks, failedParts := 0, 0
		for i, chunk := range chunks {
			if chunk.Text == "" {
				logger.Debug("Skipping empty message send")
				if !hasAttachments {
					return // historical behavior when nothing follows the text
				}
				break // skip only the remaining text; attachments still send
			}
			logger.Debugf("Sending %s message to chat %d", carriage.MsgType, carriage.ChatID)
			// Set message text
			commonTeleUpdate.Message.Text = chunk.Text
			part := fmt.Sprintf("text chunk %d of %d", i+1, len(chunks))
			logger.Debugf("Sending reply message to msg %d", carriage.ReplyTo)
			var sendErr error
			if carriage.ReplyTo != 0 {
				// Add reply message ID
				commonTeleUpdate.Message.ID = carriage.ReplyTo

				replyCtx := o.Bot.NewContext(commonTeleUpdate)

				sendErr = sendWithRetry(ctx, part, func() error {
					return replyCtx.Reply(chunk.Text, &tele.SendOptions{ParseMode: chunk.Mode})
				})
			} else {
				teleCtx := o.Bot.NewContext(commonTeleUpdate)
				sendErr = sendWithRetry(ctx, part, func() error {
					return teleCtx.Send(chunk.Text, &tele.SendOptions{ParseMode: chunk.Mode})
				})
			}
			if sendErr != nil {
				failedParts++
				deliveryLog.WithError(sendErr).
					WithString("part", part).
					WithInt("sentChunks", sentChunks).
					WithInt("totalChunks", len(chunks)).
					Error("failed to deliver response part; continuing with the remaining parts")
				if ctx.Err() != nil {
					// Shutdown: the remaining parts would fail the context
					// check without reaching Telegram; the summary below
					// records the sequence gap.
					break
				}
				continue
			}
			sentChunks++
			if i < len(chunks)-1 {
				if paceOrAbort(ctx, deliveryLog, sentChunks, len(chunks), part) {
					return
				}
			}
		}
		if failedParts > 0 {
			deliveryLog.WithInt("sentChunks", sentChunks).
				WithInt("totalChunks", len(chunks)).
				WithInt("failedParts", failedParts).
				Warn("response delivery incomplete")
		}
		if hasAttachments {
			switch plan.mode {
			case attachmentDocuments:
				o.sendDocuments(ctx, carriage, plan.documents)
			case attachmentPhotoAlbum:
				o.sendPhotos(ctx, carriage, plan.photos, transportChunk{})
			}
		}
	case models.MsgTypeIntervalResponse:
		plan := planAttachments(carriage)
		hasAttachments := plan.mode != attachmentNone
		deliveryLog := logging.GetLogger().
			WithString("component", "tgrouter").
			WithInt64("chatID", carriage.ChatID)
		sentChunks, failedParts := 0, 0
		for i, chunk := range chunks {
			if chunk.Text == "" {
				logger.Debug("Skipping empty message send")
				if !hasAttachments {
					return // historical behavior when nothing follows the text
				}
				break // skip only the remaining text; attachments still send
			}
			logger.Debugf("Sending %s message to chat %d", carriage.MsgType, carriage.ChatID)

			// Set message text
			commonTeleUpdate.Message.Text = chunk.Text
			teleCtx := o.Bot.NewContext(commonTeleUpdate)
			part := fmt.Sprintf("text chunk %d of %d", i+1, len(chunks))

			sendErr := sendWithRetry(ctx, part, func() error {
				return teleCtx.Send(chunk.Text, &tele.SendOptions{ParseMode: chunk.Mode})
			})
			if sendErr != nil {
				failedParts++
				deliveryLog.WithError(sendErr).
					WithString("part", part).
					WithInt("sentChunks", sentChunks).
					WithInt("totalChunks", len(chunks)).
					Error("failed to deliver response part; continuing with the remaining parts")
				if ctx.Err() != nil {
					// Shutdown: the remaining parts would fail the context
					// check without reaching Telegram; the summary below
					// records the sequence gap.
					break
				}
				continue
			}
			sentChunks++
			if i < len(chunks)-1 {
				if paceOrAbort(ctx, deliveryLog, sentChunks, len(chunks), part) {
					return
				}
			}
		}
		if failedParts > 0 {
			deliveryLog.WithInt("sentChunks", sentChunks).
				WithInt("totalChunks", len(chunks)).
				WithInt("failedParts", failedParts).
				Warn("response delivery incomplete")
		}
		if hasAttachments {
			switch plan.mode {
			case attachmentDocuments:
				o.sendDocuments(ctx, carriage, plan.documents)
			case attachmentPhotoAlbum:
				o.sendPhotos(ctx, carriage, plan.photos, transportChunk{})
			}
		}
	case models.MsgTypeOutputImages:
		// An images carriage without images has nothing to deliver; the
		// deferred typing stop still fires, and the branch must not index
		// into an empty list.
		if len(carriage.Images) == 0 {
			logger.WithString("component", "tgrouter").
				WithInt64("chatID", carriage.ChatID).
				Error("Output images carriage has no images; nothing to send")
			return
		}

		// Telegram caps captions at 1024 characters, far below the text
		// limit the splitter targets: the first bound chunk of the already
		// rendered text rides on the photo, the rest is delivered as
		// follow-up text so no content is lost. Each chunk carries its own
		// parse mode, so a degraded caption or overflow piece still goes out
		// plain instead of being rejected.
		var caption transportChunk
		var captionOverflow []transportChunk
		if text != "" {
			captionChunks, err := splitForTransport(text, getTelegramParseMode(), telegramCaptionLimit)
			if err != nil {
				logger.WithError(err).Warn("caption splitter failed; falling back to plain splitting")
				captionChunks = splitPlain(text, telegramCaptionLimit)
			}
			if len(captionChunks) > 0 {
				caption = captionChunks[0]
				captionOverflow = captionChunks[1:]
			}
		}

		o.sendPhotos(ctx, carriage, carriage.Images, caption)

		for i, chunk := range captionOverflow {
			log := logging.GetLogger().
				WithString("component", "tgrouter").
				WithString("msgType", string(carriage.MsgType)).
				WithInt64("chatID", carriage.ChatID)
			log.Debug("Sending caption overflow as text message")
			commonTeleUpdate.Message.Text = chunk.Text
			teleCtx := o.Bot.NewContext(commonTeleUpdate)
			part := fmt.Sprintf("caption overflow %d of %d", i+1, len(captionOverflow))
			if err := sendWithRetry(ctx, part, func() error {
				return teleCtx.Send(chunk.Text, &tele.SendOptions{ParseMode: chunk.Mode})
			}); err != nil {
				log.WithError(err).
					WithString("part", part).
					Error("Failed to send caption overflow message")
				continue
			}
			if i < len(captionOverflow)-1 {
				if paceOrAbort(ctx, log, i+1, len(captionOverflow), part) {
					return
				}
			}
		}

	case models.MsgTypeNotifier:
		// Handle typing notification
		teleCtx := o.Bot.NewContext(commonTeleUpdate)
		//nolint:errcheck // Notify error is not critical for typing indicator
		teleCtx.Notify(tele.Typing)
	default:
		logger.Warnf("Unknown message type: %s", carriage.MsgType)
	}
}
