package notifier

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Configuration constants
const (
	defaultNotificationTimeout  = 2 * time.Minute
	defaultNotificationInterval = 3 * time.Second
)

// Initialize logger for this package
var log = logging.GetLogger()

// ActiveGoroutine holds the context and cancel function for a running notification goroutine
type ActiveGoroutine struct {
	ctx    context.Context
	cancel context.CancelFunc
	done   chan struct{} // Closed when goroutine actually exits
}

// Notifier manages per-chat notification goroutines with singleton pattern
type Notifier struct {
	mu               sync.RWMutex
	wg               sync.WaitGroup // Track all active goroutines
	activeGoroutines map[int64]*ActiveGoroutine
}

var (
	defaultNotifier *Notifier
	once            sync.Once
)

// GetNotifier returns the singleton Notifier instance
func GetNotifier() *Notifier {
	once.Do(func() {
		defaultNotifier = &Notifier{
			activeGoroutines: make(map[int64]*ActiveGoroutine),
		}
		log.Info("initialized notifier singleton")
	})
	return defaultNotifier
}

// Notify starts a notification goroutine for the specified chatID.
// If a goroutine is already running for this chatID, it will be cancelled
// before starting the new one (replacement semantics).
func (n *Notifier) Notify(chatID int64) {
	// chatID CAN be negative or positive!!
	activeCount := n.GetActiveNotifications()
	log.WithInt64("chatID", chatID).
		WithString("action", "notify").
		WithInt("activeNotifications", activeCount).
		Info("Starting notification goroutine")

	// Stop existing goroutine first and wait for completion
	n.stopExistingGoroutine(chatID)

	// Create new context with timeout and done channel
	ctx, cancel := context.WithTimeout(context.Background(), defaultNotificationTimeout)
	done := make(chan struct{})

	// Store new goroutine info atomically
	n.mu.Lock()
	n.activeGoroutines[chatID] = &ActiveGoroutine{
		ctx:    ctx,
		cancel: cancel,
		done:   done,
	}
	n.mu.Unlock()

	// Start new goroutine with WaitGroup tracking
	n.wg.Add(1)
	go n.writingNotifier(ctx, chatID, done)
}

// NotifyStop stops the notification goroutine for the specified chatID
func (n *Notifier) NotifyStop(chatID int64) {
	log.WithInt64("chatID", chatID).
		WithString("action", "notify_stop").
		Info("Stopping notification goroutine")

	n.stopExistingGoroutine(chatID)
}

// stopExistingGoroutine cancels and removes any existing goroutine for the chatID
func (n *Notifier) stopExistingGoroutine(chatID int64) {
	n.mu.Lock()
	existing, exists := n.activeGoroutines[chatID]
	if !exists {
		n.mu.Unlock()
		log.WithInt64("chatID", chatID).
			Info("No existing notification goroutine to stop")
		return
	}

	// Remove from map before cancelling to prevent new goroutines
	delete(n.activeGoroutines, chatID)
	n.mu.Unlock()

	log.WithInt64("chatID", chatID).
		Info("Cancelling existing notification goroutine")

	// Cancel the context
	existing.cancel()

	// Wait for goroutine to actually exit with timeout
	select {
	case <-existing.done:
		log.WithInt64("chatID", chatID).Info("Goroutine stopped successfully")
	case <-time.After(5 * time.Second):
		log.WithInt64("chatID", chatID).Warn("Goroutine didn't stop within timeout")
	}
}

// writingNotifier runs in a goroutine and sends notifications every 3 seconds
func (n *Notifier) writingNotifier(ctx context.Context, chatID int64, done chan struct{}) {
	defer close(done) // Signal completion
	defer n.wg.Done() // Signal WaitGroup

	log.WithInt64("chatID", chatID).
		Info("Started notification goroutine")

	defer func() {
		// Clean up only if still in map and matches our done channel
		n.mu.Lock()
		if active, exists := n.activeGoroutines[chatID]; exists && active.done == done {
			delete(n.activeGoroutines, chatID)
		}
		n.mu.Unlock()
		log.WithInt64("chatID", chatID).
			Info("Stopped notification goroutine")
	}()

	ticker := time.NewTicker(defaultNotificationInterval)
	defer ticker.Stop()

	// Send first notification
	if err := n.sendNotification(chatID); err != nil {
		log.WithError(err).
			WithInt64("chatID", chatID).
			Error("Failed to send notification")
	}

	for {
		select {
		case <-ctx.Done():
			// Context cancelled (timeout or manual stop)
			log.WithInt64("chatID", chatID).
				WithString("reason", ctx.Err().Error()).
				Debug("Notification goroutine context cancelled")
			return
		case <-ticker.C:
			// Send notification
			if err := n.sendNotification(chatID); err != nil {
				log.WithError(err).
					WithInt64("chatID", chatID).
					Error("Failed to send notification")

				// Check if context was cancelled during send
				if ctx.Err() != nil {
					return
				}
			}
		}
	}
}

// sendNotification creates and sends a notification carriage to the chat's input queue
func (n *Notifier) sendNotification(chatID int64) error {
	// Get queue pool instance
	qp := queuepool.GetQueuePool()
	chatQueue := qp.GetChatQueue(chatID)

	// Create notification message with meaningful content
	msg := &models.Message{
		Username: "notifier",
		Role:     "system",
		Text:     fmt.Sprintf("Periodic notification for chat %d", chatID),
	}

	// Create carriage with MsgType "notifier"
	carriage := &models.Carriage{
		MsgType:   models.MsgTypeNotifier,
		Recipient: "chat",
		ChatID:    chatID,
		Msg:       msg,
	}

	// Send to queue directly
	return chatQueue.Outputs.Offer(carriage)
}

// GetActiveNotifications returns the count of currently active notification goroutines
func (n *Notifier) GetActiveNotifications() int {
	n.mu.RLock()
	defer n.mu.RUnlock()
	return len(n.activeGoroutines)
}

// Shutdown gracefully stops all active notification goroutines
func (n *Notifier) Shutdown() {
	log.Info("Shutting down notifier - stopping all active notification goroutines")

	// Cancel all goroutines first
	n.mu.Lock()
	actives := make([]*ActiveGoroutine, 0, len(n.activeGoroutines))
	for _, active := range n.activeGoroutines {
		actives = append(actives, active)
		active.cancel()
	}

	activeCount := len(n.activeGoroutines)
	n.mu.Unlock()

	if activeCount == 0 {
		log.Info("No active notification goroutines to stop")
		return
	}

	log.WithInt("activeNotifications", activeCount).Info("Cancelling active notification goroutines")

	// Wait for all goroutines to finish
	done := make(chan struct{})
	go func() {
		n.wg.Wait()
		close(done)
	}()

	select {
	case <-done:
		log.Info("All notification goroutines stopped successfully")
	case <-time.After(10 * time.Second):
		log.Warn("Timeout waiting for notification goroutines to stop")
	}

	// Clear the map
	n.mu.Lock()
	n.activeGoroutines = make(map[int64]*ActiveGoroutine)
	n.mu.Unlock()

	log.Info("Successfully shutdown notifier")
}
