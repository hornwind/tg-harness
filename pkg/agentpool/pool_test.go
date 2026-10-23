package agentpool_test

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// CallRecord captures the arguments of a single Execute call.
type CallRecord struct {
	History *[]llms.MessageContent
	Options []llms.CallOption
	Time    time.Time
}

// MockAgent implements the agent interface for testing.
type MockAgent struct {
	// ExecuteFunc is called by Execute. If nil, returns success.
	ExecuteFunc func(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error)

	// CallCount tracks how many times Execute was called.
	CallCount int64

	// CallHistory records all Execute calls for verification.
	CallHistory []CallRecord

	// mu protects CallHistory for concurrent access.
	mu sync.Mutex
}

// Execute implements the agent interface.
func (m *MockAgent) Execute(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	// Record the call
	m.mu.Lock()
	m.CallHistory = append(m.CallHistory, CallRecord{
		History: history,
		Options: opts,
		Time:    time.Now(),
	})
	m.mu.Unlock()

	atomic.AddInt64(&m.CallCount, 1)

	if m.ExecuteFunc != nil {
		return m.ExecuteFunc(ctx, history, opts...)
	}
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: "mock response"}},
	}, nil
}

// Reset clears all call history and counters for reuse in table-driven tests.
func (m *MockAgent) Reset() {
	m.mu.Lock()
	m.CallHistory = nil
	m.mu.Unlock()
	atomic.StoreInt64(&m.CallCount, 0)
}

// AssertCalled verifies the expected number of calls were made.
func (m *MockAgent) AssertCalled(t testing.TB, expected int) {
	t.Helper()
	actual := atomic.LoadInt64(&m.CallCount)
	assert.Equal(t, int64(expected), actual, "unexpected number of calls")
}

// WaitForCalls blocks until n calls are made or timeout expires.
// Returns true if n calls were made, false on timeout.
func (m *MockAgent) WaitForCalls(t testing.TB, n int, timeout time.Duration) bool {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if atomic.LoadInt64(&m.CallCount) >= int64(n) {
			return true
		}
		time.Sleep(10 * time.Millisecond)
	}
	return false
}

// MockAgentOption configures a MockAgent.
type MockAgentOption func(*MockAgent)

// NewMockAgent creates a mock agent with options.
func NewMockAgent(opts ...MockAgentOption) *MockAgent {
	m := &MockAgent{}
	for _, opt := range opts {
		opt(m)
	}
	return m
}

// WithDelay simulates execution delay.
func WithDelay(d time.Duration) MockAgentOption {
	return func(m *MockAgent) {
		original := m.ExecuteFunc
		m.ExecuteFunc = func(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
			select {
			case <-time.After(d):
				if original != nil {
					return original(ctx, history, opts...)
				}
				return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "mock response"}}}, nil
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
	}
}

// WithError simulates execution error.
func WithError(err error) MockAgentOption {
	return func(m *MockAgent) {
		m.ExecuteFunc = func(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
			return nil, err
		}
	}
}

// WithPanic simulates execution panic.
func WithPanic(v any) MockAgentOption {
	return func(m *MockAgent) {
		m.ExecuteFunc = func(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
			panic(v)
		}
	}
}

// WithResponse returns a custom response.
func WithResponse(content string) MockAgentOption {
	return func(m *MockAgent) {
		m.ExecuteFunc = func(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
			return &llms.ContentResponse{
				Choices: []*llms.ContentChoice{{Content: content}},
			}, nil
		}
	}
}
