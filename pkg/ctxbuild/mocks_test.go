package ctxbuild

import (
	"bytes"
	"fmt"
	"reflect"
	"strings"
	"sync"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// MockContextBucket implements models.ContextBucket for testing.
// Mirrors the established pattern from internal/ai/msghandler/handlers_test.go
// with errorOn* boolean flags for error injection.
type MockContextBucket struct {
	mu                     sync.RWMutex
	messages               map[string][]*models.Message // prefix -> messages
	data                   map[string][]byte            // key -> value
	revision               uint64
	errorOnGet             bool
	errorOnStore           bool
	errorOnSet             bool
	errorOnClear           bool
	errorOnCompactionRead  bool
	errorOnCompactionWrite bool
	keyReadErrors          map[string]bool
}

// NewMockContextBucket creates an empty MockContextBucket.
func NewMockContextBucket() *MockContextBucket {
	return &MockContextBucket{
		messages: make(map[string][]*models.Message),
		data:     make(map[string][]byte),
	}
}

func (m *MockContextBucket) bumpRevisionLocked() {
	m.revision++
}

func (m *MockContextBucket) snapshotRevisionLocked() string {
	return fmt.Sprintf("%d", m.revision)
}

// ReadCompactionState returns a coherent copy of the main history, present
// requested key values, and the current opaque revision.
func (m *MockContextBucket) ReadCompactionState(keys []string) ([]*models.Message, map[string][]byte, string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.errorOnGet || m.errorOnCompactionRead {
		return nil, nil, "", fmt.Errorf("mock compaction read error")
	}
	history := make([]*models.Message, 0, len(m.messages[""]))
	for _, msg := range m.messages[""] {
		if msg == nil {
			history = append(history, nil)
			continue
		}
		copied := *msg
		if copied.StorageRecord != nil {
			copied.StorageRecord = bytes.Clone(copied.StorageRecord)
		}
		history = append(history, &copied)
	}
	values := make(map[string][]byte, len(keys))
	for _, key := range keys {
		if m.keyReadErrors[key] {
			return nil, nil, "", fmt.Errorf("mock compaction key read error for %s", key)
		}
		value, ok := m.data[key]
		if !ok {
			values[key] = nil
			continue
		}
		if value == nil {
			values[key] = nil
			continue
		}
		values[key] = bytes.Clone(value)
	}
	return history, values, m.snapshotRevisionLocked(), nil
}

// CommitCompactionState validates the snapshot and atomically switches the
// main history and key updates. Any mismatch or injected error leaves storage
// untouched.
func (m *MockContextBucket) CommitCompactionState(expected []*models.Message, expectedValues map[string][]byte, revision string, tail []*models.Message, updates map[string][]byte) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.errorOnSet || m.errorOnCompactionWrite {
		return fmt.Errorf("mock compaction commit error")
	}
	if revision != m.snapshotRevisionLocked() {
		return fmt.Errorf("stale compaction revision")
	}
	if !sameMessages(m.messages[""], expected) {
		return fmt.Errorf("stale compaction history")
	}
	for key, expectedValue := range expectedValues {
		current, ok := m.data[key]
		if expectedValue == nil {
			if ok && current != nil {
				return fmt.Errorf("stale compaction value for %s", key)
			}
			continue
		}
		if !ok || !bytes.Equal(current, expectedValue) {
			return fmt.Errorf("stale compaction value for %s", key)
		}
	}

	newMessages := make([]*models.Message, len(tail))
	for i, msg := range tail {
		if msg == nil {
			continue
		}
		copied := *msg
		if copied.StorageRecord != nil {
			copied.StorageRecord = bytes.Clone(copied.StorageRecord)
		}
		newMessages[i] = &copied
	}
	if m.data == nil {
		m.data = make(map[string][]byte)
	}
	for key, value := range updates {
		if value == nil {
			m.data[key] = nil
			continue
		}
		m.data[key] = bytes.Clone(value)
	}
	if m.messages == nil {
		m.messages = make(map[string][]*models.Message)
	}
	m.messages[""] = newMessages
	m.bumpRevisionLocked()
	return nil
}

func sameMessages(current, expected []*models.Message) bool {
	if len(current) != len(expected) {
		return false
	}
	for i := range current {
		if current[i] == nil || expected[i] == nil {
			if current[i] != expected[i] {
				return false
			}
			continue
		}
		if !reflect.DeepEqual(*current[i], *expected[i]) {
			return false
		}
	}
	return true
}

// StoreMessages appends copies of the given messages under the prefix.
func (m *MockContextBucket) StoreMessages(prefix string, messages []models.Message) error {
	if m.errorOnStore {
		return fmt.Errorf("mock store error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if m.messages == nil {
		m.messages = make(map[string][]*models.Message)
	}

	for i := range messages {
		msgCopy := messages[i]
		m.messages[prefix] = append(m.messages[prefix], &msgCopy)
	}
	m.bumpRevisionLocked()
	return nil
}

// GetCurrentContext returns a COPY of the messages slice for the prefix,
// so callers can mutate the result without affecting the mock's state.
func (m *MockContextBucket) GetCurrentContext(prefix string) ([]*models.Message, error) {
	if m.errorOnGet {
		return nil, fmt.Errorf("mock get error")
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	if msgs, exists := m.messages[prefix]; exists {
		result := make([]*models.Message, len(msgs))
		copy(result, msgs)
		return result, nil
	}

	return []*models.Message{}, nil
}

// StoreAndSwitchContext replaces the messages for the prefix with copies of ctxMsgs.
func (m *MockContextBucket) StoreAndSwitchContext(prefix string, ctxMsgs []*models.Message) error {
	if m.errorOnClear {
		return fmt.Errorf("mock clear error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	m.messages[prefix] = make([]*models.Message, len(ctxMsgs))
	copy(m.messages[prefix], ctxMsgs)
	m.bumpRevisionLocked()
	return nil
}

// GetLastMessage returns the most recently stored message for the prefix.
func (m *MockContextBucket) GetLastMessage(prefix string) (*models.Message, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if msgs, exists := m.messages[prefix]; exists && len(msgs) > 0 {
		return msgs[len(msgs)-1], nil
	}
	return nil, fmt.Errorf("no messages found for prefix %q", prefix)
}

// ShrinkTo trims the prefix's messages to the last keepLastN entries.
func (m *MockContextBucket) ShrinkTo(prefix string, keepLastN int) error {
	if m.errorOnClear {
		return fmt.Errorf("mock shrink error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if msgs, exists := m.messages[prefix]; exists {
		if len(msgs) > keepLastN {
			m.messages[prefix] = msgs[len(msgs)-keepLastN:]
		}
	}
	m.bumpRevisionLocked()
	return nil
}

// Set stores a key-value pair in the mock data map.
func (m *MockContextBucket) Set(key string, value []byte) error {
	if m.errorOnSet {
		return fmt.Errorf("mock set error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if m.data == nil {
		m.data = make(map[string][]byte)
	}

	m.data[key] = value
	m.bumpRevisionLocked()
	return nil
}

// Get retrieves a value by key from the mock data map.
func (m *MockContextBucket) Get(key string) ([]byte, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if value, exists := m.data[key]; exists {
		return value, nil
	}
	return nil, fmt.Errorf("key not found: %s", key)
}

// CreateNestedBucket is a no-op in the mock.
func (m *MockContextBucket) CreateNestedBucket(bucketName string) error {
	return nil
}

// SetErrorOnGet toggles error injection for GetCurrentContext and Get.
func (m *MockContextBucket) SetErrorOnGet(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnGet = enabled
}

// SetErrorOnStore toggles error injection for StoreMessages.
func (m *MockContextBucket) SetErrorOnStore(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnStore = enabled
}

// SetErrorOnClear toggles error injection for StoreAndSwitchContext and ShrinkTo.
func (m *MockContextBucket) SetErrorOnClear(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnClear = enabled
}

// SetErrorOnSet toggles error injection for Set.
func (m *MockContextBucket) SetErrorOnSet(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnSet = enabled
}

// SetErrorOnCompactionRead toggles error injection for ReadCompactionState.
func (m *MockContextBucket) SetErrorOnCompactionRead(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnCompactionRead = enabled
}

// SetErrorOnCompactionWrite toggles error injection for CommitCompactionState.
func (m *MockContextBucket) SetErrorOnCompactionWrite(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnCompactionWrite = enabled
}

// SetErrorOnKeyRead toggles error injection for one requested key in
// ReadCompactionState. Missing keys still return no error.
func (m *MockContextBucket) SetErrorOnKeyRead(key string, enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.keyReadErrors == nil {
		m.keyReadErrors = make(map[string]bool)
	}
	m.keyReadErrors[key] = enabled
}

// Compile-time interface satisfaction checks.
var (
	_ models.ContextBucket = (*MockContextBucket)(nil)
	_ models.RunBucket     = (*MockRunBucket)(nil)
	_ models.Repository    = (*MockRepository)(nil)
)

// MockRunBucket implements models.RunBucket for testing.
type MockRunBucket struct {
	mu   sync.RWMutex
	runs map[string]*models.Run
}

// NewMockRunBucket creates an empty MockRunBucket.
func NewMockRunBucket() *MockRunBucket {
	return &MockRunBucket{
		runs: make(map[string]*models.Run),
	}
}

// CreateRun stores the given run keyed by run.ID.
func (m *MockRunBucket) CreateRun(run *models.Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.runs[run.ID] = run
	return nil
}

// GetRun returns the run with the given ID or models.ErrRunNotFound.
func (m *MockRunBucket) GetRun(runID string) (*models.Run, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	run, exists := m.runs[runID]
	if !exists {
		return nil, models.ErrRunNotFound
	}
	return run, nil
}

// UpdateRun replaces the stored run; errors if it does not exist.
func (m *MockRunBucket) UpdateRun(run *models.Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.runs[run.ID]; !exists {
		return models.ErrRunNotFound
	}
	m.runs[run.ID] = run
	return nil
}

// DeleteRun removes the run with the given ID.
func (m *MockRunBucket) DeleteRun(runID string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.runs[runID]; !exists {
		return models.ErrRunNotFound
	}
	delete(m.runs, runID)
	return nil
}

// ListAllRuns returns all stored runs.
func (m *MockRunBucket) ListAllRuns() ([]*models.Run, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	runs := make([]*models.Run, 0, len(m.runs))
	for _, run := range m.runs {
		runs = append(runs, run)
	}
	return runs, nil
}

// MockRepository implements models.Repository for testing.
// GetCtxBucket and GetRunBucket auto-create missing buckets, matching the
// behavior of the established mock in internal/ai/msghandler/handlers_test.go.
type MockRepository struct {
	mu         sync.RWMutex
	buckets    map[string]*MockContextBucket
	runBuckets map[string]*MockRunBucket
	errorOnGet bool
}

// NewMockRepository creates an empty MockRepository.
func NewMockRepository() *MockRepository {
	return &MockRepository{
		buckets:    make(map[string]*MockContextBucket),
		runBuckets: make(map[string]*MockRunBucket),
	}
}

// CreateBucket creates a new empty context bucket under the given name.
func (m *MockRepository) CreateBucket(bucketName string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.buckets[bucketName] = NewMockContextBucket()
	return nil
}

// DeleteBucket removes the bucket with the given name if it exists.
func (m *MockRepository) DeleteBucket(bucketName string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.buckets, bucketName)
	return nil
}

// InitContextBucket creates the bucket if it does not already exist.
func (m *MockRepository) InitContextBucket(ctxBucketName string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.buckets[ctxBucketName]; !exists {
		m.buckets[ctxBucketName] = NewMockContextBucket()
	}
	return nil
}

// GetCtxBucket returns the context bucket, auto-creating it if missing.
func (m *MockRepository) GetCtxBucket(ctxBucketName string) (models.ContextBucket, error) {
	if m.errorOnGet {
		return nil, fmt.Errorf("mock repository error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if bucket, exists := m.buckets[ctxBucketName]; exists {
		return bucket, nil
	}
	m.buckets[ctxBucketName] = NewMockContextBucket()
	return m.buckets[ctxBucketName], nil
}

// GetBuckets returns all stored bucket names.
func (m *MockRepository) GetBuckets() ([]string, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	buckets := make([]string, 0, len(m.buckets))
	for name := range m.buckets {
		buckets = append(buckets, name)
	}
	return buckets, nil
}

// GetTgBuckets returns all bucket names (same as GetBuckets in the mock).
func (m *MockRepository) GetTgBuckets() ([]string, error) {
	return m.GetBuckets()
}

// GetRunBucket returns the run bucket, auto-creating it if missing.
func (m *MockRepository) GetRunBucket(ctxBucketName string) (models.RunBucket, error) {
	if m.errorOnGet {
		return nil, fmt.Errorf("mock repository error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if bucket, exists := m.runBuckets[ctxBucketName]; exists {
		return bucket, nil
	}
	m.runBuckets[ctxBucketName] = NewMockRunBucket()
	return m.runBuckets[ctxBucketName], nil
}

// Close is a no-op. models.Repository declares Close() with no return value.
func (m *MockRepository) Close() {}

// SetErrorOnGet toggles error injection for GetCtxBucket and GetRunBucket.
func (m *MockRepository) SetErrorOnGet(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnGet = enabled
}

// SetErrorOnSet toggles error injection for Set on all auto-created context
// buckets created AFTER this call. NOTE: this divergence from the source
// handlers_test.go mock is intentional -- it provides repository-level
// symmetric error injection for downstream tests. Buckets already created
// before this call must have their own SetErrorOnSet invoked directly.
func (m *MockRepository) SetErrorOnSet(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, b := range m.buckets {
		b.SetErrorOnSet(enabled)
	}
}

// hasLogMessage checks if the observed logs contain a message containing the
// given substring.
func hasLogMessage(observed []observer.LoggedEntry, substring string) bool {
	for _, entry := range observed {
		if strings.Contains(entry.Message, substring) {
			return true
		}
	}
	return false
}

// newTestLogger creates a zaptest observer logger for use in tests.
func newTestLogger() (*logging.Logger, *observer.ObservedLogs) {
	core, obs := observer.New(zapcore.DebugLevel)
	return &logging.Logger{SugaredLogger: zap.New(core).Sugar()}, obs
}
