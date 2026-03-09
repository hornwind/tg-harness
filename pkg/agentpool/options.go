package agentpool

import "time"

// Options contains pool configuration.
type Options struct {
	// MaxWorkers is the maximum number of concurrent workers.
	// Default: 10
	//
	// Each worker handles one task at a time.
	// Set based on:
	//   - LLM API rate limits
	//   - Available memory
	//   - Desired throughput
	MaxWorkers int

	// QueueSize is the task queue size.
	// Default: 100
	//
	// 0 = unbounded queue (not recommended for production).
	// When NonBlocking is true and queue is full, Submit returns ErrPoolFull.
	QueueSize int

	// NonBlocking enables non-blocking submission mode.
	// Default: false
	//
	// When true:
	//   - Submit returns ErrPoolFull if queue is full
	//   - No blocking on submission
	//
	// When false:
	//   - Submit blocks until queue has space
	//   - May deadlock if all workers are stuck
	NonBlocking bool

	// TaskTimeout is the per-task execution timeout.
	// Default: 5 minutes
	//
	// 0 = no timeout (not recommended).
	// Agents that exceed timeout receive context.DeadlineExceeded error.
	TaskTimeout time.Duration

	// Logger is an optional logger for debugging.
	// Default: nil (no logging)
	//
	// Implement the Logger interface to receive debug/error messages.
	Logger Logger
}

// Logger interface for optional logging.
// Compatible with pkg/logging.Logger and zap.SugaredLogger.
type Logger interface {
	Debug(args ...interface{})
	Error(args ...interface{})
}

// Option is a functional option for pool configuration.
type Option func(*Options)

// defaultOptions returns Options with sensible defaults.
func defaultOptions() Options {
	return Options{
		MaxWorkers:  10,
		QueueSize:   100,
		TaskTimeout: 5 * time.Minute,
		NonBlocking: false,
	}
}

// WithMaxWorkers sets the maximum number of concurrent workers.
// Default: 10
//
// n must be > 0, otherwise default is used.
func WithMaxWorkers(n int) Option {
	return func(o *Options) {
		if n > 0 {
			o.MaxWorkers = n
		}
	}
}

// WithQueueSize sets the task queue size.
// Default: 100
//
// Set to 0 for unbounded queue (not recommended for production).
func WithQueueSize(n int) Option {
	return func(o *Options) {
		o.QueueSize = n
	}
}

// WithNonBlocking enables non-blocking submission mode.
// Default: false
//
// When true, Submit returns ErrPoolFull if queue is full.
func WithNonBlocking(nonBlocking bool) Option {
	return func(o *Options) {
		o.NonBlocking = nonBlocking
	}
}

// WithTaskTimeout sets the per-task execution timeout.
// Default: 5 minutes
//
// d must be > 0, otherwise default is used.
func WithTaskTimeout(d time.Duration) Option {
	return func(o *Options) {
		if d > 0 {
			o.TaskTimeout = d
		}
	}
}

// WithLogger sets the logger for debugging.
// Default: nil (no logging)
//
// Pass any logger implementing the Logger interface.
func WithLogger(l Logger) Option {
	return func(o *Options) {
		o.Logger = l
	}
}
