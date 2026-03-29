package tests

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"go.etcd.io/bbolt"
	"go.uber.org/zap"
	"go.uber.org/zap/zaptest"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// TestHelper provides common utilities for testing
type TestHelper struct {
	T            *testing.T
	Logger       *zap.Logger
	Config       *TestConfig
	CleanupFuncs []func()
}

// NewTestHelper creates a new test helper instance
func NewTestHelper(t *testing.T, config *TestConfig) *TestHelper {
	if config == nil {
		config = GetUnitTestConfig()
	}
	config.ApplyDefaults()

	logger := zaptest.NewLogger(t, zaptest.Level(config.LogLevel.Level()))

	helper := &TestHelper{
		T:            t,
		Logger:       logger,
		Config:       config,
		CleanupFuncs: []func(){},
	}

	// Register cleanup function
	t.Cleanup(helper.Cleanup)

	return helper
}

// Cleanup runs all registered cleanup functions
func (h *TestHelper) Cleanup() {
	for i := len(h.CleanupFuncs) - 1; i >= 0; i-- {
		h.CleanupFuncs[i]()
	}
	h.CleanupFuncs = h.CleanupFuncs[:0]
}

// AddCleanup registers a cleanup function
func (h *TestHelper) AddCleanup(cleanup func()) {
	h.CleanupFuncs = append(h.CleanupFuncs, cleanup)
}

// CreateTempDB creates a temporary database for testing
func (h *TestHelper) CreateTempDB() *bbolt.DB {
	if h.Config.UseMemoryDB {
		return h.CreateMemoryDB()
	}

	tempDir := h.T.TempDir()
	dbPath := filepath.Join(tempDir, "test.db")

	db, err := bbolt.Open(dbPath, 0600, &bbolt.Options{Timeout: 5 * time.Second})
	if err != nil {
		h.T.Fatalf("Failed to create temporary database: %v", err)
	}

	h.AddCleanup(func() {
		db.Close()
	})

	h.Logger.Debug("Created temporary database", zap.String("path", dbPath))
	return db
}

// CreateMemoryDB creates an in-memory database for testing
func (h *TestHelper) CreateMemoryDB() *bbolt.DB {
	db, err := bbolt.Open(":memory:", 0600, &bbolt.Options{Timeout: 1 * time.Second})
	if err != nil {
		h.T.Fatalf("Failed to create memory database: %v", err)
	}

	h.AddCleanup(func() {
		db.Close()
	})

	h.Logger.Debug("Created in-memory database")
	return db
}

// CreateTestRepository creates a test repository instance
func (h *TestHelper) CreateTestRepository() (models.Repository, func()) {
	repo, err := bboltstor.OpenOrCreateRepository("test.db", "test")
	if err != nil {
		h.T.Fatalf("Failed to create test repository: %v", err)
	}

	cleanup := func() {
		repo.Close()
	}

	return repo, cleanup
}

// CreateTestContext creates a test context with timeout
func (h *TestHelper) CreateTestContext() context.Context {
	timeout := h.Config.TestTimeout
	if timeout == 0 {
		timeout = 30 * time.Second
	}

	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	h.AddCleanup(cancel)

	return ctx
}

// CreateTestLogger creates a test logger with specified level
func (h *TestHelper) CreateTestLogger(level zap.AtomicLevel) *zap.Logger {
	logger := zaptest.NewLogger(h.T, zaptest.Level(level.Level()))
	return logger
}

// GetEnvOrDefault returns environment variable value or default
func (h *TestHelper) GetEnvOrDefault(key, defaultValue string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return defaultValue
}

// AssertNoError is a helper for asserting no error occurred
func (h *TestHelper) AssertNoError(err error, msg ...interface{}) {
	if err != nil {
		h.T.Helper()
		h.T.Fatalf("Unexpected error: %v - %v", err, msg)
	}
}

// AssertError is a helper for asserting an error occurred
func (h *TestHelper) AssertError(err error, msg ...interface{}) {
	if err == nil {
		h.T.Helper()
		h.T.Fatalf("Expected error but got nil - %v", msg)
	}
}

// SkipIfShort skips the test if running in short mode
func (h *TestHelper) SkipIfShort(reason string) {
	if testing.Short() {
		h.T.Skipf("Skipping in short mode: %s", reason)
	}
}

// MeasureTime measures the execution time of a function
func (h *TestHelper) MeasureTime(name string, fn func()) error {
	start := time.Now()
	fn()
	duration := time.Since(start)

	h.Logger.Info("Measured execution time",
		zap.String("operation", name),
		zap.Duration("duration", duration))

	// Check if it exceeds target latency
	if duration > h.Config.TargetLatency {
		h.T.Logf("WARNING: %s took %v, exceeding target of %v",
			name, duration, h.Config.TargetLatency)
	}

	return nil
}

// WaitForCondition waits for a condition to be true or timeout
func (h *TestHelper) WaitForCondition(condition func() bool, maxWait time.Duration, checkInterval time.Duration) bool {
	deadline := time.Now().Add(maxWait)

	for time.Now().Before(deadline) {
		if condition() {
			return true
		}
		time.Sleep(checkInterval)
	}

	return false
}

// RunParallel runs a function in parallel
func (h *TestHelper) RunParallel(count int, fn func(i int)) {
	if count <= 1 {
		fn(0)
		return
	}

	done := make(chan bool, count)

	for i := 0; i < count; i++ {
		go func(index int) {
			defer func() {
				done <- true
			}()
			fn(index)
		}(i)
	}

	// Wait for all goroutines to complete
	for i := 0; i < count; i++ {
		<-done
	}
}

// CreateTestMessage creates a test message with basic fields
func (h *TestHelper) CreateTestMessage(text string, chatID int64) *models.Message {
	return &models.Message{
		ID:       123,
		Text:     text,
		Username: "testuser",
	}
}

// CreateTestCarriage creates a test carriage with basic fields
func (h *TestHelper) CreateTestCarriage(msg *models.Message) *models.Carriage {
	return &models.Carriage{
		MsgType: models.MsgTypeTest,
		ChatID:  12345,
		Msg:     msg,
	}
}

// SetupLogging configures logging for tests
func SetupLogging(t *testing.T) *zap.Logger {
	return zaptest.NewLogger(t, zaptest.Level(zap.DebugLevel))
}

// GetTestDBPath returns a path for test database
func GetTestDBPath(t *testing.T) string {
	return filepath.Join(t.TempDir(), "test.db")
}

// CleanupTestFiles removes test files
func CleanupTestFiles(paths ...string) {
	for _, path := range paths {
		os.RemoveAll(path)
	}
}

// BenchmarkHelper provides utilities for benchmark testing
type BenchmarkHelper struct {
	B *testing.B
}

// NewBenchmarkHelper creates a new benchmark helper
func NewBenchmarkHelper(b *testing.B) *BenchmarkHelper {
	return &BenchmarkHelper{B: b}
}

// ResetTimerAndRun resets the benchmark timer and runs the function
func (bh *BenchmarkHelper) ResetTimerAndRun(fn func()) {
	bh.B.ResetTimer()
	fn()
}

// ReportLatency reports latency metrics
func (bh *BenchmarkHelper) ReportLatency(duration time.Duration) {
	bh.B.ReportMetric(float64(duration.Nanoseconds())/1e6, "ms/op")
}

// SetBytes sets the bytes processed for benchmarking
func (bh *BenchmarkHelper) SetBytes(bytes int64) {
	bh.B.SetBytes(bytes)
}

// MemoryStats provides memory statistics
type MemoryStats struct {
	Alloc      uint64
	TotalAlloc uint64
	Sys        uint64
	NumGC      uint32
}

// GetMemoryStats gets current memory statistics (placeholder)
// In a real implementation, you would use runtime.MemStats
func GetMemoryStats() MemoryStats {
	return MemoryStats{
		Alloc:      0,
		TotalAlloc: 0,
		Sys:        0,
		NumGC:      0,
	}
}

// IntegrationTestHelper provides utilities for integration testing
type IntegrationTestHelper struct {
	*TestHelper
}

// NewIntegrationTestHelper creates a new integration test helper
func NewIntegrationTestHelper(t *testing.T) *IntegrationTestHelper {
	config := GetIntegrationTestConfig()
	return &IntegrationTestHelper{
		TestHelper: NewTestHelper(t, config),
	}
}

// SetupRealServices sets up real services for integration testing
func (ith *IntegrationTestHelper) SetupRealServices() (models.Repository, context.CancelFunc) {
	repo, err := bboltstor.OpenOrCreateRepository("test.db", "test")
	if err != nil {
		ith.T.Fatalf("Failed to create repository: %v", err)
	}

	cancel := func() {}
	ith.AddCleanup(cancel)

	return repo, cancel
}

// ConcurrentTestHelper provides utilities for concurrent testing
type ConcurrentTestHelper struct {
	*TestHelper
}

// NewConcurrentTestHelper creates a new concurrent test helper
func NewConcurrentTestHelper(t *testing.T) *ConcurrentTestHelper {
	config := GetConcurrentTestConfig()
	return &ConcurrentTestHelper{
		TestHelper: NewTestHelper(t, config),
	}
}

// RunConcurrentTest runs a function concurrently with race detection
func (cth *ConcurrentTestHelper) RunConcurrentTest(goroutines int, fn func(id int)) {
	cth.T.Helper()

	done := make(chan bool, goroutines)

	for i := 0; i < goroutines; i++ {
		go func(id int) {
			defer func() {
				if r := recover(); r != nil {
					cth.T.Errorf("Goroutine %d panicked: %v", id, r)
				}
				done <- true
			}()
			fn(id)
		}(i)
	}

	// Wait for all goroutines to complete
	for i := 0; i < goroutines; i++ {
		<-done
	}
}
