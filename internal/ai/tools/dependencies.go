// Package tools provides dependency injection interfaces for breaking import cycles.
//
// This package defines minimal, focused interfaces that allow tools to depend on
// abstractions rather than concrete implementations. This follows the Dependency
// Inversion Principle and Interface Segregation Principle to create a flexible,
// testable architecture.
//
// # Design Principles
//
// ## Dependency Inversion Principle (DIP)
//
// High-level modules (tools) should not depend on low-level modules (MessageHandler,
// Repository). Both should depend on abstractions (interfaces defined in this package).
//
// ## Interface Segregation Principle (ISP)
//
// Clients should not be forced to depend on interfaces they don't use. Each interface
// in this package is minimal and focused on a single responsibility.
//
// # Architecture Benefits
//
// These interfaces enable:
//   - Breaking import cycles between packages
//   - Easy testing with mock implementations
//   - Runtime flexibility through dependency injection
//   - Reduced coupling between components
//   - Clear contracts for tool dependencies
//
// # Usage Example
//
//	// Tool depends on AccumulationClearer interface
//	type MyTool struct {
//		clearer tools.AccumulationClearer
//	}
//
//	func NewMyTool(clearer tools.AccumulationClearer) *MyTool {
//		return &MyTool{clearer: clearer}
//	}
//
//	func (t *MyTool) Execute(ctx context.Context, args map[string]any) (string, error) {
//		chatID := args["chatID"].(int64)
//		err := t.clearer.CleanupAccumulation(ctx, chatID)
//		if err != nil {
//			return "", fmt.Errorf("failed to clear accumulation: %w", err)
//		}
//		return "Accumulation cleared", nil
//	}
//
// # Implementation Pattern
//
// Tools should receive dependencies via constructor injection:
//
//	// MessageHandler implements AccumulationClearer
//	func (mh *MessageHandler) CleanupAccumulation(ctx context.Context, chatID int64) error {
//		// Implementation...
//	}
//
//	// Tool executor injects MessageHandler into tools
//	tool := NewMyTool(handler)
package tools

import (
	"context"

	"github.com/hornwind/tg-harness/internal/models"
)

// AccumulationClearer defines the interface for clearing message accumulation in conversations.
//
// This interface breaks the import cycle between the tools package and the msghandler package
// by allowing tools to depend on an abstraction rather than the concrete MessageHandler type.
// This follows the Dependency Inversion Principle and enables easy testing with mock implementations.
//
// # Purpose
//
// Tools that need to clear accumulated messages (e.g., after processing a batch of messages)
// can use this interface to trigger cleanup without knowing the implementation details.
// The cleanup operation typically involves removing temporary message storage used during
// accumulation-based processing workflows.
//
// # Method Contract
//
// CleanupAccumulation should:
//   - Use the provided context for cancellation awareness
//   - Handle the case where no accumulation exists gracefully
//   - Return an error if the cleanup fails but should not fail if accumulation is empty
//   - Be idempotent (multiple calls with same chatID should be safe)
//   - Use int64 for chatID to match Telegram API convention
//
// # Context Awareness
//
// Implementations must check ctx.Done() and return early if context is canceled:
//
//	select {
//	case <-ctx.Done():
//		return ctx.Err()
//	default:
//		// Proceed with cleanup
//	}
//
// # Usage Example
//
//	// Tool that needs to clear accumulation
//	type ContextTool struct {
//		clearer AccumulationClearer
//	}
//
//	func (t *ContextTool) Execute(ctx context.Context, args map[string]any) (string, error) {
//		chatID := int64(args["chat_id"].(float64))
//
//		// Process messages...
//
//		// Clear accumulation after processing
//		if err := t.clearer.CleanupAccumulation(ctx, chatID); err != nil {
//			return "", fmt.Errorf("failed to clear accumulation: %w", err)
//		}
//
//		return "Processing complete", nil
//	}
//
// # Implementation Example
//
//	// MessageHandler implements AccumulationClearer
//	func (mh *MessageHandler) CleanupAccumulation(ctx context.Context, chatID int64) error {
//		if ctx.Err() != nil {
//			return ctx.Err()
//		}
//
//		bucketName := strconv.FormatInt(chatID, 10)
//		ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
//		if err != nil {
//			return fmt.Errorf("failed to get context bucket: %w", err)
//		}
//
//		// Clear accumulation messages...
//		return nil
//	}
type AccumulationClearer interface {
	// CleanupAccumulation clears the message accumulation for the specified chat.
	//
	// Parameters:
	//   - ctx: Context for cancellation, timeouts, and request-scoped values
	//   - chatID: The Telegram chat ID (int64 to match Telegram API convention)
	//
	// Returns:
	//   - error: Error if cleanup fails, nil if successful or no accumulation exists
	//
	// # Context Cancellation
	//
	// Implementations must respect context cancellation:
	//
	//	select {
	//	case <-ctx.Done():
	//		return ctx.Err()
	//	default:
	//		// Proceed with cleanup
	//	}
	//
	// # Idempotency
	//
	// The operation should be idempotent - calling it multiple times with the same
	// chatID should be safe and not cause errors.
	//
	// # Graceful Handling
	//
	// If no accumulation exists for the chat, this method should return nil
	// rather than an error.
	CleanupAccumulation(ctx context.Context, chatID int64) error
}

// RepositoryProvider defines the interface for providing access to the data repository.
//
// This interface allows tools to access the repository without directly depending on
// concrete implementations. This follows the Dependency Inversion Principle and enables
// tools to be tested with mock repository implementations.
//
// # Purpose
//
// Tools that need direct access to the data layer (e.g., for reading/writing
// conversation history, storing tool-specific data) can use this interface to obtain
// the repository instance. This enables tools to perform data operations without
// knowing the storage implementation details.
//
// # Method Contract
//
// GetRepository should:
//   - Return the same repository instance for repeated calls (if applicable)
//   - Never return nil for a properly initialized provider
//   - Be thread-safe if called concurrently
//   - Allow tools to access repository methods defined in models.Repository
//
// # Usage Example
//
//	// Tool that needs repository access
//	type StorageTool struct {
//		provider RepositoryProvider
//	}
//
//	func (t *StorageTool) Execute(ctx context.Context, args map[string]any) (string, error) {
//		repo := t.provider.GetRepository()
//
//		// Access repository methods
//		buckets, err := repo.GetBuckets()
//		if err != nil {
//			return "", fmt.Errorf("failed to get buckets: %w", err)
//		}
//
//		return fmt.Sprintf("Found %d buckets", len(buckets)), nil
//	}
//
// # Implementation Example
//
//	// MessageHandler implements RepositoryProvider
//	func (mh *MessageHandler) GetRepository() models.Repository {
//		return mh.storage
//	}
//
//	// Tool executor can inject MessageHandler
//	tool := NewStorageTool(handler)
//
// # Thread Safety
//
// If the provider is called concurrently, the returned repository must be safe for
// concurrent access or callers must coordinate access appropriately.
type RepositoryProvider interface {
	// GetRepository returns the data repository instance.
	//
	// Returns:
	//   - models.Repository: The repository interface for data operations
	//
	// # Never Returns Nil
	//
	// Implementations should never return nil. If the repository is not
	// available, the initialization should have failed earlier in the lifecycle.
	//
	// # Thread Safety
	//
	// This method may be called concurrently. The returned repository must
	// be safe for concurrent use or callers must coordinate access.
	//
	// # Usage Example
	//
	//	repo := provider.GetRepository()
	//	bucket, err := repo.GetCtxBucket("chat_123")
	//	if err != nil {
	//		return fmt.Errorf("failed to get bucket: %w", err)
	//	}
	GetRepository() models.Repository
}
