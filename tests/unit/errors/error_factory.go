package errors

import (
	"context"
	"errors"
	"fmt"
	"net"
	"time"
)

// ErrorFactory provides contract for creating test errors
// Implements ErrorFactory interface from contracts/test-interfaces.md
type ErrorFactory struct{}

// NewErrorFactory creates a new error factory
func NewErrorFactory() *ErrorFactory {
	return &ErrorFactory{}
}

// Network errors

// CreateTimeoutError creates a timeout error
func (e *ErrorFactory) CreateTimeoutError() error {
	return &TimeoutError{
		Operation: "api_call",
		Timeout:   30 * time.Second,
		Err:       context.DeadlineExceeded,
	}
}

// CreateTimeoutErrorWithDuration creates a timeout error with specific duration
func (e *ErrorFactory) CreateTimeoutErrorWithDuration(operation string, timeout time.Duration) error {
	return &TimeoutError{
		Operation: operation,
		Timeout:   timeout,
		Err:       context.DeadlineExceeded,
	}
}

// CreateConnectionError creates a connection error
func (e *ErrorFactory) CreateConnectionError() error {
	return &ConnectionError{
		Host:    "api.openai.com",
		Port:    443,
		Message: "Connection refused",
		Err:     fmt.Errorf("connection refused"),
	}
}

// CreateConnectionErrorWithHost creates a connection error for specific host
func (e *ErrorFactory) CreateConnectionErrorWithHost(host string, port int) error {
	return &ConnectionError{
		Host:    host,
		Port:    port,
		Message: fmt.Sprintf("Failed to connect to %s:%d", host, port),
		Err:     fmt.Errorf("connection refused"),
	}
}

// CreateRateLimitError creates a rate limit error
func (e *ErrorFactory) CreateRateLimitError() error {
	return &RateLimitError{
		RetryAfter: 60 * time.Second,
		Limit:      100,
		Remaining:  0,
		Message:    "Rate limit exceeded",
	}
}

// CreateRateLimitErrorWithRetry creates a rate limit error with specific retry time
func (e *ErrorFactory) CreateRateLimitErrorWithRetry(retryAfter time.Duration, limit int) error {
	return &RateLimitError{
		RetryAfter: retryAfter,
		Limit:      limit,
		Remaining:  0,
		Message:    fmt.Sprintf("Rate limit exceeded, retry after %v", retryAfter),
	}
}

// API errors

// CreateOpenAIError creates an OpenAI API error
func (e *ErrorFactory) CreateOpenAIError(errorType string) error {
	switch errorType {
	case "invalid_request":
		return &OpenAIError{
			Type:    "invalid_request_error",
			Message: "Invalid request format",
			Code:    "invalid_request",
		}
	case "insufficient_quota":
		return &OpenAIError{
			Type:    "insufficient_quota",
			Message: "Insufficient quota",
			Code:    "insufficient_quota",
		}
	case "model_not_found":
		return &OpenAIError{
			Type:    "invalid_request_error",
			Message: "Model not found",
			Code:    "model_not_found",
		}
	case "server_error":
		return &OpenAIError{
			Type:    "server_error",
			Message: "Internal server error",
			Code:    "internal_server_error",
		}
	default:
		return &OpenAIError{
			Type:    "api_error",
			Message: "Unknown API error",
			Code:    "unknown",
		}
	}
}

// CreateOpenAIErrorWithMessage creates an OpenAI error with custom message
func (e *ErrorFactory) CreateOpenAIErrorWithMessage(errorType, message, code string) error {
	return &OpenAIError{
		Type:    errorType,
		Message: message,
		Code:    code,
	}
}

// CreateTelegramError creates a Telegram API error
func (e *ErrorFactory) CreateTelegramError(errorCode int) error {
	switch errorCode {
	case 400:
		return &TelegramError{
			Code:    400,
			Message: "Bad Request: message to edit not found",
			Type:    "bad_request",
		}
	case 401:
		return &TelegramError{
			Code:    401,
			Message: "Unauthorized",
			Type:    "unauthorized",
		}
	case 403:
		return &TelegramError{
			Code:    403,
			Message: "Forbidden: bot was blocked by the user",
			Type:    "forbidden",
		}
	case 404:
		return &TelegramError{
			Code:    404,
			Message: "Not Found",
			Type:    "not_found",
		}
	case 429:
		return &TelegramError{
			Code:    429,
			Message: "Too Many Requests: retry after 10 seconds",
			Type:    "too_many_requests",
		}
	case 500:
		return &TelegramError{
			Code:    500,
			Message: "Internal Server Error",
			Type:    "server_error",
		}
	default:
		return &TelegramError{
			Code:    errorCode,
			Message: "Unknown Telegram error",
			Type:    "unknown",
		}
	}
}

// CreateTelegramErrorWithMessage creates a Telegram error with custom message
func (e *ErrorFactory) CreateTelegramErrorWithMessage(errorCode int, message, errorType string) error {
	return &TelegramError{
		Code:    errorCode,
		Message: message,
		Type:    errorType,
	}
}

// System errors

// CreateDatabaseError creates a database error
func (e *ErrorFactory) CreateDatabaseError() error {
	return &DatabaseError{
		Operation: "write",
		Table:     "messages",
		Message:   "Database connection lost",
		Err:       fmt.Errorf("connection lost"),
	}
}

// CreateDatabaseErrorWithOperation creates a database error for specific operation
func (e *ErrorFactory) CreateDatabaseErrorWithOperation(operation, table string) error {
	return &DatabaseError{
		Operation: operation,
		Table:     table,
		Message:   fmt.Sprintf("Database error during %s on %s", operation, table),
		Err:       fmt.Errorf("database error"),
	}
}

// CreateQueueFullError creates a queue full error
func (e *ErrorFactory) CreateQueueFullError() error {
	return &QueueError{
		Type:     "queue_full",
		QueueID:  "default",
		Capacity: 100,
		Size:     100,
		Message:  "Queue is at full capacity",
	}
}

// CreateQueueFullErrorWithDetails creates a queue full error with specific details
func (e *ErrorFactory) CreateQueueFullErrorWithDetails(queueID string, capacity, size int) error {
	return &QueueError{
		Type:     "queue_full",
		QueueID:  queueID,
		Capacity: capacity,
		Size:     size,
		Message:  fmt.Sprintf("Queue %s is full (%d/%d)", queueID, size, capacity),
	}
}

// CreateValidationError creates a validation error
func (e *ErrorFactory) CreateValidationError(message string) error {
	return &ValidationError{
		Field:   "unknown",
		Value:   nil,
		Message: message,
	}
}

// CreateValidationErrorWithField creates a validation error for specific field
func (e *ErrorFactory) CreateValidationErrorWithField(field string, value interface{}, message string) error {
	return &ValidationError{
		Field:   field,
		Value:   value,
		Message: message,
	}
}

// Custom errors

// CreateErrorWithRetry creates an error that should be retried
func (e *ErrorFactory) CreateErrorWithRetry(attempts int) error {
	return &RetryableError{
		OriginalErr:  errors.New("temporary failure"),
		MaxRetries:   attempts,
		CurrentRetry: 0,
		Retryable:    true,
	}
}

// CreateCascadingError creates a cascading error from multiple errors
func (e *ErrorFactory) CreateCascadingError(primary error) error {
	secondary := &ValidationError{
		Field:   "cascading",
		Value:   nil,
		Message: "Cascading validation failure",
	}

	return &CascadingError{
		Primary:   primary,
		Secondary: secondary,
		Message:   "Cascading error occurred",
	}
}

// CreateNetworkError creates a general network error
func (e *ErrorFactory) CreateNetworkError() error {
	return &NetworkError{
		Type:    "connection_error",
		Host:    "unknown",
		Message: "Network connectivity issue",
		Err:     fmt.Errorf("network unreachable"),
	}
}

// CreateNetworkErrorWithType creates a network error with specific type
func (e *ErrorFactory) CreateNetworkErrorWithType(errorType, host string) error {
	return &NetworkError{
		Type:    errorType,
		Host:    host,
		Message: fmt.Sprintf("Network error: %s", errorType),
		Err:     fmt.Errorf("network error: %s", errorType),
	}
}

// CreateAuthenticationError creates an authentication error
func (e *ErrorFactory) CreateAuthenticationError() error {
	return &AuthenticationError{
		Service: "unknown",
		Message: "Authentication failed",
		Err:     fmt.Errorf("invalid credentials"),
	}
}

// CreateAuthenticationErrorWithService creates an authentication error for specific service
func (e *ErrorFactory) CreateAuthenticationErrorWithService(service string) error {
	return &AuthenticationError{
		Service: service,
		Message: fmt.Sprintf("Authentication failed for %s", service),
		Err:     fmt.Errorf("invalid credentials for %s", service),
	}
}

// Error types

// TimeoutError represents a timeout error
type TimeoutError struct {
	Operation string
	Timeout   time.Duration
	Err       error
}

func (e *TimeoutError) Error() string {
	return fmt.Sprintf("Timeout error: operation '%s' timed out after %v", e.Operation, e.Timeout)
}

func (e *TimeoutError) Unwrap() error {
	return e.Err
}

// ConnectionError represents a connection error
type ConnectionError struct {
	Host    string
	Port    int
	Message string
	Err     error
}

func (e *ConnectionError) Error() string {
	return fmt.Sprintf("Connection error: %s (host: %s:%d)", e.Message, e.Host, e.Port)
}

func (e *ConnectionError) Unwrap() error {
	return e.Err
}

// RateLimitError represents a rate limit error
type RateLimitError struct {
	RetryAfter time.Duration
	Limit      int
	Remaining  int
	Message    string
}

func (e *RateLimitError) Error() string {
	return fmt.Sprintf("Rate limit error: %s (retry after: %v, limit: %d, remaining: %d)",
		e.Message, e.RetryAfter, e.Limit, e.Remaining)
}

// OpenAIError represents an OpenAI API error
type OpenAIError struct {
	Type    string
	Message string
	Code    string
}

func (e *OpenAIError) Error() string {
	return fmt.Sprintf("OpenAI API error [%s]: %s (code: %s)", e.Type, e.Message, e.Code)
}

// TelegramError represents a Telegram API error
type TelegramError struct {
	Code    int
	Message string
	Type    string
}

func (e *TelegramError) Error() string {
	return fmt.Sprintf("Telegram API error [%d]: %s (type: %s)", e.Code, e.Message, e.Type)
}

// DatabaseError represents a database error
type DatabaseError struct {
	Operation string
	Table     string
	Message   string
	Err       error
}

func (e *DatabaseError) Error() string {
	return fmt.Sprintf("Database error: %s (operation: %s, table: %s)", e.Message, e.Operation, e.Table)
}

func (e *DatabaseError) Unwrap() error {
	return e.Err
}

// QueueError represents a queue error
type QueueError struct {
	Type     string
	QueueID  string
	Capacity int
	Size     int
	Message  string
}

func (e *QueueError) Error() string {
	return fmt.Sprintf("Queue error [%s]: %s (queue: %s, size: %d/%d)", e.Type, e.Message, e.QueueID, e.Size, e.Capacity)
}

// ValidationError represents a validation error
type ValidationError struct {
	Field   string
	Value   interface{}
	Message string
}

func (e *ValidationError) Error() string {
	return fmt.Sprintf("Validation error for field '%s': %s (value: %v)", e.Field, e.Message, e.Value)
}

// RetryableError represents an error that can be retried
type RetryableError struct {
	OriginalErr  error
	MaxRetries   int
	CurrentRetry int
	Retryable    bool
}

func (e *RetryableError) Error() string {
	return fmt.Sprintf("Retryable error: %v (retry %d/%d, retryable: %v)",
		e.OriginalErr, e.CurrentRetry, e.MaxRetries, e.Retryable)
}

func (e *RetryableError) Unwrap() error {
	return e.OriginalErr
}

func (e *RetryableError) ShouldRetry() bool {
	return e.Retryable && e.CurrentRetry < e.MaxRetries
}

func (e *RetryableError) IncrementRetry() {
	e.CurrentRetry++
}

// CascadingError represents an error that causes other errors
type CascadingError struct {
	Primary   error
	Secondary error
	Message   string
}

func (e *CascadingError) Error() string {
	return fmt.Sprintf("Cascading error: %s (primary: %v, secondary: %v)",
		e.Message, e.Primary, e.Secondary)
}

func (e *CascadingError) Unwrap() error {
	return e.Primary
}

// NetworkError represents a network error
type NetworkError struct {
	Type    string
	Host    string
	Message string
	Err     error
}

func (e *NetworkError) Error() string {
	return fmt.Sprintf("Network error [%s]: %s (host: %s)", e.Type, e.Message, e.Host)
}

func (e *NetworkError) Unwrap() error {
	return e.Err
}

// AuthenticationError represents an authentication error
type AuthenticationError struct {
	Service string
	Message string
	Err     error
}

func (e *AuthenticationError) Error() string {
	return fmt.Sprintf("Authentication error for %s: %s", e.Service, e.Message)
}

func (e *AuthenticationError) Unwrap() error {
	return e.Err
}

// Utility functions

// IsTimeout checks if an error is a timeout error
func IsTimeout(err error) bool {
	var timeoutErr *TimeoutError
	return errors.As(err, &timeoutErr)
}

// IsRateLimit checks if an error is a rate limit error
func IsRateLimit(err error) bool {
	var rateLimitErr *RateLimitError
	return errors.As(err, &rateLimitErr)
}

// IsRetryable checks if an error is retryable
func IsRetryable(err error) bool {
	var retryableErr *RetryableError
	if errors.As(err, &retryableErr) {
		return retryableErr.ShouldRetry()
	}

	// Check other error types that are typically retryable
	if IsTimeout(err) || IsRateLimit(err) {
		return true
	}

	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Temporary()
}

// IsValidationError checks if an error is a validation error
func IsValidationError(err error) bool {
	var validationErr *ValidationError
	return errors.As(err, &validationErr)
}

// IsDatabaseError checks if an error is a database error
func IsDatabaseError(err error) bool {
	var dbErr *DatabaseError
	return errors.As(err, &dbErr)
}

// IsQueueError checks if an error is a queue error
func IsQueueError(err error) bool {
	var queueErr *QueueError
	return errors.As(err, &queueErr)
}

// IsAuthenticationError checks if an error is an authentication error
func IsAuthenticationError(err error) bool {
	var authErr *AuthenticationError
	return errors.As(err, &authErr)
}

// CreateErrorChain creates a chain of errors for testing cascading failures
func CreateErrorChain(primary error, secondary error, tertiary error) error {
	cascading := &CascadingError{
		Primary:   primary,
		Secondary: secondary,
		Message:   "Primary error caused secondary error",
	}

	if tertiary != nil {
		return fmt.Errorf("cascading error with tertiary: %w", cascading)
	}

	return cascading
}

// ErrorCollection represents a collection of errors
type ErrorCollection struct {
	Errors []error
}

func (e *ErrorCollection) Error() string {
	if len(e.Errors) == 0 {
		return "no errors"
	}

	if len(e.Errors) == 1 {
		return e.Errors[0].Error()
	}

	msg := fmt.Sprintf("multiple errors (%d):", len(e.Errors))
	for i, err := range e.Errors {
		msg += fmt.Sprintf("\n  %d. %v", i+1, err)
	}
	return msg
}

func (e *ErrorCollection) Add(err error) {
	if err != nil {
		e.Errors = append(e.Errors, err)
	}
}

func (e *ErrorCollection) HasErrors() bool {
	return len(e.Errors) > 0
}

func (e *ErrorCollection) Count() int {
	return len(e.Errors)
}

// NewErrorCollection creates a new error collection
func NewErrorCollection() *ErrorCollection {
	return &ErrorCollection{
		Errors: make([]error, 0),
	}
}
