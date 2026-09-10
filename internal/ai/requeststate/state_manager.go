package requeststate

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/logging"
)

var (
	log = logging.GetLogger()
)

// contextKey type for proper metadata usage in context
type contextKey string

const (
	// RequestIDKey is the context key for storing request IDs
	RequestIDKey contextKey = "ai_request_id"

	// ActorKey is the context key for the acting agent identity used for
	// attribution in tool logs. Empty string means "no actor set".
	ActorKey contextKey = "ai_actor"
)

// RequestStateManager manages tool state per request with isolation guarantees
type RequestStateManager interface {
	// GetState retrieves state for a specific request and tool
	GetState(requestID, toolName string) (interface{}, bool)

	// SetState stores state for a specific request and tool
	SetState(requestID, toolName string, state interface{}) error

	// CleanupRequest removes all state for a specific request
	CleanupRequest(requestID string) error

	// GetActiveRequestCount returns the number of active requests
	GetActiveRequestCount() int
}

// DefaultRequestStateManager provides thread-safe implementation of RequestStateManager
type DefaultRequestStateManager struct {
	mu     sync.RWMutex
	states map[string]map[string]interface{} // requestID -> toolName -> state
}

// NewDefaultRequestStateManager creates a new DefaultRequestStateManager instance
func NewDefaultRequestStateManager() *DefaultRequestStateManager {
	return &DefaultRequestStateManager{
		states: make(map[string]map[string]interface{}),
	}
}

// sharedManager is the process-wide request state manager. Tools write
// request-scoped state through it and msghandler drains the same entries,
// so both sides must resolve the identical instance.
var (
	sharedOnce    sync.Once
	sharedManager *DefaultRequestStateManager
)

// GetSharedManager returns the process-wide request state manager, created
// on first use. The tool side (writer) and the msghandler side (drainer)
// both resolve state through this single instance.
func GetSharedManager() *DefaultRequestStateManager {
	sharedOnce.Do(func() {
		sharedManager = NewDefaultRequestStateManager()
	})
	return sharedManager
}

// GetState retrieves state for a specific request and tool
func (rsm *DefaultRequestStateManager) GetState(requestID, toolName string) (interface{}, bool) {
	rsm.mu.RLock()
	defer rsm.mu.RUnlock()

	toolStates, exists := rsm.states[requestID]
	if !exists {
		return nil, false
	}

	state, exists := toolStates[toolName]
	return state, exists
}

// SetState stores state for a specific request and tool
func (rsm *DefaultRequestStateManager) SetState(requestID, toolName string, state interface{}) error {
	rsm.mu.Lock()
	defer rsm.mu.Unlock()

	if rsm.states[requestID] == nil {
		rsm.states[requestID] = make(map[string]interface{})
	}

	rsm.states[requestID][toolName] = state

	log.WithString("requestID", requestID).
		WithString("toolName", toolName).
		Debug("State set for request")

	return nil
}

// CleanupRequest removes all state for a specific request
func (rsm *DefaultRequestStateManager) CleanupRequest(requestID string) error {
	rsm.mu.Lock()
	defer rsm.mu.Unlock()

	// Call cleanup on all tool states that support it
	if toolStates, exists := rsm.states[requestID]; exists {
		for _, state := range toolStates {
			if cleanupState, ok := state.(interface{ Cleanup() }); ok {
				cleanupState.Cleanup() // Ignore return value as it may not return error
			}
		}
	}

	delete(rsm.states, requestID)

	log.WithString("requestID", requestID).
		Debug("Request state cleaned up")

	return nil
}

// GetActiveRequestCount returns the number of active requests
func (rsm *DefaultRequestStateManager) GetActiveRequestCount() int {
	rsm.mu.RLock()
	defer rsm.mu.RUnlock()
	return len(rsm.states)
}

// GenerateRequestID creates a unique request ID for tracking
func GenerateRequestID(chatID int64) string {
	return fmt.Sprintf("req_%d_%d", chatID, time.Now().UnixNano())
}

// GetRequestIDFromContext extracts the request ID from context
func GetRequestIDFromContext(ctx context.Context) (string, bool) {
	requestID, exists := ctx.Value(RequestIDKey).(string)
	return requestID, exists
}

// SetRequestIDInContext sets the request ID in context
func SetRequestIDInContext(ctx context.Context, requestID string) context.Context {
	return context.WithValue(ctx, RequestIDKey, requestID)
}

// WithActor returns a context carrying the acting agent identity. Setting
// always overwrites any previous actor, so a nested spawn reports the
// innermost agent.
func WithActor(ctx context.Context, actor string) context.Context {
	return context.WithValue(ctx, ActorKey, actor)
}

// ActorFromContext extracts the acting agent identity; an empty string
// means no actor is set. An explicitly empty value is indistinguishable
// from an absent one by design.
func ActorFromContext(ctx context.Context) string {
	if v, ok := ctx.Value(ActorKey).(string); ok {
		return v
	}
	return ""
}

// GetChatIDFromRequestID extracts the chat ID from a request ID string.
// The request ID format is "req_<chatID>_<timestamp>".
// Returns 0 and false if the request ID is malformed.
func GetChatIDFromRequestID(requestID string) (int64, bool) {
	// RequestID format: "req_<chatID>_<timestamp>"
	// Example: "req_1234567890_1706918400000000000"

	// Check prefix
	if !strings.HasPrefix(requestID, "req_") {
		return 0, false
	}

	// Strip "req_" prefix
	withoutPrefix := requestID[4:]

	// Find the underscore that separates chatID from timestamp
	underscoreIdx := strings.Index(withoutPrefix, "_")
	if underscoreIdx == -1 {
		return 0, false
	}

	// Extract chatID part
	chatIDStr := withoutPrefix[:underscoreIdx]

	// Parse chatID
	chatID, err := strconv.ParseInt(chatIDStr, 10, 64)
	if err != nil {
		return 0, false
	}

	return chatID, true
}

// GetChatIDFromContext extracts the chat ID from the request ID in the context.
// This is a convenience function that combines GetRequestIDFromContext + GetChatIDFromRequestID.
// Returns 0 and false if requestID is not found or is malformed.
func GetChatIDFromContext(ctx context.Context) (int64, bool) {
	requestID, exists := GetRequestIDFromContext(ctx)
	if !exists {
		return 0, false
	}
	return GetChatIDFromRequestID(requestID)
}
