package tools

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockAccumulationClearer is a mock implementation of the AccumulationClearer interface for testing.
type mockAccumulationClearer struct {
	mu             sync.Mutex
	calls          []clearerCall
	shouldError    bool
	errorMessage   string
	validateCalls  bool
	expectedChatID int64
}

type clearerCall struct {
	chatID int64
}

// newMockAccumulationClearer creates a new mock accumulation clearer with configurable behavior.
func newMockAccumulationClearer() *mockAccumulationClearer {
	return &mockAccumulationClearer{
		calls:        make([]clearerCall, 0),
		shouldError:  false,
		errorMessage: "",
	}
}

// withError configures the mock to return an error.
func (m *mockAccumulationClearer) withError(msg string) *mockAccumulationClearer {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.shouldError = true
	m.errorMessage = msg
	return m
}

// withValidation configures the mock to validate expected parameters.
func (m *mockAccumulationClearer) withValidation(chatID int64) *mockAccumulationClearer {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.validateCalls = true
	m.expectedChatID = chatID
	return m
}

// getCalls returns a copy of the recorded calls for testing.
func (m *mockAccumulationClearer) getCalls() []clearerCall {
	m.mu.Lock()
	defer m.mu.Unlock()
	calls := make([]clearerCall, len(m.calls))
	copy(calls, m.calls)
	return calls
}

// CleanupAccumulation implements the AccumulationClearer interface.
func (m *mockAccumulationClearer) CleanupAccumulation(ctx context.Context, chatID int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.calls = append(m.calls, clearerCall{
		chatID: chatID,
	})

	if m.validateCalls {
		if chatID != m.expectedChatID {
			return fmt.Errorf("unexpected chatID: got %d, want %d", chatID, m.expectedChatID)
		}
	}

	if m.shouldError {
		return errors.New(m.errorMessage)
	}

	return nil
}

// mockRepository is a mock implementation of the models.Repository interface for testing.
type mockRepository struct {
	mu           sync.Mutex
	calls        []repoCall
	buckets      []string
	shouldError  bool
	errorMessage string
}

type repoCall struct {
	method string
}

// newMockRepository creates a new mock repository.
func newMockRepository() *mockRepository {
	return &mockRepository{
		calls:   make([]repoCall, 0),
		buckets: []string{"chat_123", "chat_456"},
	}
}

// withError configures the mock to return an error.
func (m *mockRepository) withError(msg string) *mockRepository {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.shouldError = true
	m.errorMessage = msg
	return m
}

// getCalls returns a copy of the recorded calls for testing.
func (m *mockRepository) getCalls() []repoCall {
	m.mu.Lock()
	defer m.mu.Unlock()
	calls := make([]repoCall, len(m.calls))
	copy(calls, m.calls)
	return calls
}

// CreateBucket implements models.Repository.
func (m *mockRepository) CreateBucket(bucketName string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, repoCall{method: "CreateBucket"})
	if m.shouldError {
		return errors.New(m.errorMessage)
	}
	return nil
}

// DeleteBucket implements models.Repository.
func (m *mockRepository) DeleteBucket(bucketName string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, repoCall{method: "DeleteBucket"})
	if m.shouldError {
		return errors.New(m.errorMessage)
	}
	return nil
}

// InitContextBucket implements models.Repository.
func (m *mockRepository) InitContextBucket(ctxBucketName string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, repoCall{method: "InitContextBucket"})
	if m.shouldError {
		return errors.New(m.errorMessage)
	}
	return nil
}

// GetCtxBucket implements models.Repository.
func (m *mockRepository) GetCtxBucket(ctxBucketName string) (models.ContextBucket, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, repoCall{method: "GetCtxBucket"})
	if m.shouldError {
		return nil, errors.New(m.errorMessage)
	}
	return &mockContextBucket{}, nil
}

// GetBuckets implements models.Repository.
func (m *mockRepository) GetBuckets() ([]string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, repoCall{method: "GetBuckets"})
	if m.shouldError {
		return nil, errors.New(m.errorMessage)
	}
	buckets := make([]string, len(m.buckets))
	copy(buckets, m.buckets)
	return buckets, nil
}

// GetTgBuckets implements models.Repository.
func (m *mockRepository) GetTgBuckets() ([]string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, repoCall{method: "GetTgBuckets"})
	if m.shouldError {
		return nil, errors.New(m.errorMessage)
	}
	return m.buckets, nil
}

// Close implements models.Repository.
func (m *mockRepository) Close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, repoCall{method: "Close"})
}

// GetRunBucket implements models.Repository.
func (m *mockRepository) GetRunBucket(ctxBucketName string) (models.RunBucket, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, repoCall{method: "GetRunBucket"})
	if m.shouldError {
		return nil, errors.New(m.errorMessage)
	}
	return &mockRunBucket{}, nil
}

// mockRunBucket is a mock implementation of models.RunBucket.
type mockRunBucket struct{}

func (m *mockRunBucket) CreateRun(run *models.Run) error {
	return nil
}

func (m *mockRunBucket) GetRun(runID string) (*models.Run, error) {
	return nil, nil //nolint:nilnil // mirrors the real bucket: a missing run is a nil value with a nil error
}

func (m *mockRunBucket) UpdateRun(run *models.Run) error {
	return nil
}

func (m *mockRunBucket) DeleteRun(runID string) error {
	return nil
}

func (m *mockRunBucket) ListAllRuns() ([]*models.Run, error) {
	return nil, nil
}

// mockContextBucket is a mock implementation of models.ContextBucket.
type mockContextBucket struct{}

func (m *mockContextBucket) CreateNestedBucket(bucketName string) error {
	return nil
}

func (m *mockContextBucket) StoreMessages(prefix string, messages []models.Message) error {
	return nil
}

func (m *mockContextBucket) GetCurrentContext(prefix string) ([]*models.Message, error) {
	return nil, nil
}

func (m *mockContextBucket) StoreAndSwitchContext(prefix string, ctxMsgs []*models.Message) error {
	return nil
}

func (m *mockContextBucket) GetLastMessage(prefix string) (*models.Message, error) {
	return nil, nil //nolint:nilnil // mirrors the real bucket: an empty context is a nil message with a nil error
}

func (m *mockContextBucket) ShrinkTo(prefix string, keepLastN int) error {
	return nil
}

func (m *mockContextBucket) Set(key string, value []byte) error {
	return nil
}

func (m *mockContextBucket) Get(key string) ([]byte, error) {
	return nil, nil
}

// mockRepositoryProvider is a mock implementation of the RepositoryProvider interface.
type mockRepositoryProvider struct {
	mu           sync.Mutex
	calls        []providerCall
	repository   models.Repository
	shouldError  bool
	errorMessage string
}

type providerCall struct {
	method string
}

// newMockRepositoryProvider creates a new mock repository provider.
func newMockRepositoryProvider(repo models.Repository) *mockRepositoryProvider {
	return &mockRepositoryProvider{
		calls:      make([]providerCall, 0),
		repository: repo,
	}
}

// withError configures the mock to return an error.
func (m *mockRepositoryProvider) withError(msg string) *mockRepositoryProvider {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.shouldError = true
	m.errorMessage = msg
	return m
}

// getCalls returns a copy of the recorded calls for testing.
func (m *mockRepositoryProvider) getCalls() []providerCall {
	m.mu.Lock()
	defer m.mu.Unlock()
	calls := make([]providerCall, len(m.calls))
	copy(calls, m.calls)
	return calls
}

// GetRepository implements the RepositoryProvider interface.
func (m *mockRepositoryProvider) GetRepository() models.Repository {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, providerCall{method: "GetRepository"})
	if m.shouldError {
		return nil
	}
	return m.repository
}

// ============================================================================
// Interface Compile-Time Verification
// ============================================================================

// Compile-time check that mockAccumulationClearer implements AccumulationClearer.
var _ AccumulationClearer = (*mockAccumulationClearer)(nil)

// Compile-time check that mockRepositoryProvider implements RepositoryProvider.
var _ RepositoryProvider = (*mockRepositoryProvider)(nil)

// ============================================================================
// AccumulationClearer Interface Tests
// ============================================================================

func TestAccumulationClearer_InterfaceImplementation(t *testing.T) {
	mock := newMockAccumulationClearer()
	ctx := context.Background()

	// Should implement AccumulationClearer interface
	var clearer AccumulationClearer = mock

	err := clearer.CleanupAccumulation(ctx, 12345)
	assert.NoError(t, err)
}

func TestMockAccumulationClearer_Success(t *testing.T) {
	mock := newMockAccumulationClearer()
	ctx := context.Background()

	err := mock.CleanupAccumulation(ctx, 12345)

	assert.NoError(t, err)
	calls := mock.getCalls()
	assert.Len(t, calls, 1)
	assert.Equal(t, int64(12345), calls[0].chatID)
}

func TestMockAccumulationClearer_WithValidationError(t *testing.T) {
	mock := newMockAccumulationClearer().withValidation(12345)
	ctx := context.Background()

	err := mock.CleanupAccumulation(ctx, 54321)

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "unexpected chatID")
}

func TestMockAccumulationClearer_WithError(t *testing.T) {
	mock := newMockAccumulationClearer().withError("cleanup failed")
	ctx := context.Background()

	err := mock.CleanupAccumulation(ctx, 12345)

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "cleanup failed")
}

func TestMockAccumulationClearer_MultipleCalls(t *testing.T) {
	mock := newMockAccumulationClearer()
	ctx := context.Background()

	// Make multiple calls
	_ = mock.CleanupAccumulation(ctx, 100)
	_ = mock.CleanupAccumulation(ctx, 200)
	_ = mock.CleanupAccumulation(ctx, 300)

	calls := mock.getCalls()
	assert.Len(t, calls, 3)
	assert.Equal(t, int64(100), calls[0].chatID)
	assert.Equal(t, int64(200), calls[1].chatID)
	assert.Equal(t, int64(300), calls[2].chatID)
}

func TestMockAccumulationClearer_ConcurrentCalls(t *testing.T) {
	mock := newMockAccumulationClearer()
	ctx := context.Background()
	var wg sync.WaitGroup

	// Make concurrent calls
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func(chatID int64) {
			defer wg.Done()
			_ = mock.CleanupAccumulation(ctx, chatID)
		}(int64(i))
	}

	wg.Wait()

	calls := mock.getCalls()
	assert.Len(t, calls, 10)
}

func TestAccumulationClearer_ContextCancellation(t *testing.T) {
	mock := newMockAccumulationClearer()

	// Create a canceled context
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := mock.CleanupAccumulation(ctx, 12345)

	// Mock doesn't check context cancellation, but the test shows it can be called
	// with a canceled context
	assert.NoError(t, err)
}

// ============================================================================
// RepositoryProvider Interface Tests
// ============================================================================

func TestRepositoryProvider_InterfaceImplementation(t *testing.T) {
	repo := newMockRepository()
	mock := newMockRepositoryProvider(repo)

	// Should implement RepositoryProvider interface
	var provider RepositoryProvider = mock

	result := provider.GetRepository()
	assert.NotNil(t, result)
}

func TestMockRepositoryProvider_Success(t *testing.T) {
	repo := newMockRepository()
	mock := newMockRepositoryProvider(repo)

	result := mock.GetRepository()

	assert.NotNil(t, result)
	assert.Equal(t, repo, result)

	calls := mock.getCalls()
	assert.Len(t, calls, 1)
	assert.Equal(t, "GetRepository", calls[0].method)
}

func TestMockRepositoryProvider_WithError(t *testing.T) {
	repo := newMockRepository()
	mock := newMockRepositoryProvider(repo).withError("provider error")

	result := mock.GetRepository()

	assert.Nil(t, result)
}

func TestMockRepositoryProvider_MultipleCalls(t *testing.T) {
	repo := newMockRepository()
	mock := newMockRepositoryProvider(repo)

	// Make multiple calls
	_ = mock.GetRepository()
	_ = mock.GetRepository()
	_ = mock.GetRepository()

	calls := mock.getCalls()
	assert.Len(t, calls, 3)
}

func TestMockRepositoryProvider_ConcurrentCalls(t *testing.T) {
	repo := newMockRepository()
	mock := newMockRepositoryProvider(repo)
	var wg sync.WaitGroup

	// Make concurrent calls
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = mock.GetRepository()
		}()
	}

	wg.Wait()

	calls := mock.getCalls()
	assert.Len(t, calls, 10)
}

// ============================================================================
// Integration Tests
// ============================================================================

func TestAccumulationClearer_WithRealUsage(t *testing.T) {
	mock := newMockAccumulationClearer()
	ctx := context.Background()

	// Simulate tool usage
	err := mock.CleanupAccumulation(ctx, 1234567890)
	require.NoError(t, err)

	calls := mock.getCalls()
	assert.Len(t, calls, 1)
	assert.Equal(t, int64(1234567890), calls[0].chatID)
}

func TestRepositoryProvider_WithRealUsage(t *testing.T) {
	repo := newMockRepository()
	mock := newMockRepositoryProvider(repo)

	// Simulate tool usage
	retrievedRepo := mock.GetRepository()
	require.NotNil(t, retrievedRepo)

	// Use the repository
	buckets, err := retrievedRepo.GetBuckets()
	require.NoError(t, err)
	assert.Len(t, buckets, 2)
}

func TestInterfaceIntegration(t *testing.T) {
	// Test that both interfaces can be used together in a realistic scenario
	mockRepo := newMockRepository()
	mockProvider := newMockRepositoryProvider(mockRepo)
	mockClearer := newMockAccumulationClearer()
	ctx := context.Background()

	// Simulate a tool that uses both interfaces
	repo := mockProvider.GetRepository()
	require.NotNil(t, repo)

	err := mockClearer.CleanupAccumulation(ctx, 12345)
	require.NoError(t, err)

	// Verify calls were recorded
	providerCalls := mockProvider.getCalls()
	clearerCalls := mockClearer.getCalls()

	assert.Len(t, providerCalls, 1)
	assert.Len(t, clearerCalls, 1)
}

// ============================================================================
// Edge Cases and Error Conditions
// ============================================================================

func TestAccumulationClearer_ZeroChatID(t *testing.T) {
	mock := newMockAccumulationClearer()
	ctx := context.Background()

	err := mock.CleanupAccumulation(ctx, 0)

	assert.NoError(t, err)
	calls := mock.getCalls()
	assert.Len(t, calls, 1)
	assert.Equal(t, int64(0), calls[0].chatID)
}

func TestAccumulationClearer_NegativeChatID(t *testing.T) {
	mock := newMockAccumulationClearer()
	ctx := context.Background()

	err := mock.CleanupAccumulation(ctx, -1)

	assert.NoError(t, err)
	calls := mock.getCalls()
	assert.Len(t, calls, 1)
	assert.Equal(t, int64(-1), calls[0].chatID)
}

func TestRepositoryProvider_NilRepository(t *testing.T) {
	mock := newMockRepositoryProvider(nil)

	result := mock.GetRepository()

	assert.Nil(t, result)
}

// ============================================================================
// Mock Helper Tests
// ============================================================================

func TestMockAccumulationClearer_GetCallsThreadSafe(t *testing.T) {
	mock := newMockAccumulationClearer()
	ctx := context.Background()
	var wg sync.WaitGroup

	// Concurrently add calls and read them
	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			_ = mock.CleanupAccumulation(ctx, int64(id))
		}(i)
	}

	wg.Wait()

	calls := mock.getCalls()
	assert.Len(t, calls, 100)
}
