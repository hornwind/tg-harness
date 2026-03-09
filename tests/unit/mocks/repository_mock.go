package mocks

import (
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
)

// MockRepository provides a mock implementation of data repository for testing
// Implements MockRepository interface from contracts/test-interfaces.md
type MockRepository struct {
	mu sync.RWMutex

	// Data storage
	data    map[string]map[string][]byte // bucket -> key -> value
	buckets map[string]bool

	// Operation tracking
	operations []MockRepositoryOperation
	errorCount int
	maxErrors  int

	// Mock control
	nextError   error
	getError    error
	putError    error
	deleteError error
	bucketError error
	readOnly    bool
	autoFail    bool
	delay       time.Duration

	// Statistics
	getCount    int64
	putCount    int64
	deleteCount int64
	bucketCount int64
}

// MockRepositoryOperation represents an operation on the repository
type MockRepositoryOperation struct {
	Operation string
	Bucket    string
	Key       string
	Data      []byte
	Error     error
	Timestamp time.Time
	Duration  time.Duration
}

// NewMockRepository creates a new mock repository
func NewMockRepository() *MockRepository {
	return &MockRepository{
		data:       make(map[string]map[string][]byte),
		buckets:    make(map[string]bool),
		operations: make([]MockRepositoryOperation, 0),
		delay:      0,
		readOnly:   false,
		autoFail:   false,
	}
}

// Get retrieves a value from the repository
func (m *MockRepository) Get(bucket string, key string) ([]byte, error) {
	startTime := time.Now()
	m.mu.Lock()
	defer m.mu.Unlock()

	// Simulate delay
	if m.delay > 0 {
		time.Sleep(m.delay)
	}

	// Record operation
	operation := MockRepositoryOperation{
		Operation: "GET",
		Bucket:    bucket,
		Key:       key,
		Timestamp: startTime,
		Duration:  time.Since(startTime),
	}

	if m.shouldError() {
		operation.Error = m.getError
		m.operations = append(m.operations, operation)
		m.getCount++
		return nil, m.getError
	}

	// Check if bucket exists
	if !m.buckets[bucket] {
		operation.Error = &MockRepositoryError{
			Type:    "bucket_not_found",
			Message: "Bucket not found: " + bucket,
		}
		m.operations = append(m.operations, operation)
		m.getCount++
		return nil, operation.Error
	}

	// Get value
	if bucketData, exists := m.data[bucket]; exists {
		if value, exists := bucketData[key]; exists {
			operation.Data = value
			m.operations = append(m.operations, operation)
			m.getCount++
			return value, nil
		}
	}

	// Key not found
	operation.Error = &MockRepositoryError{
		Type:    "key_not_found",
		Message: "Key not found: " + key,
	}
	m.operations = append(m.operations, operation)
	m.getCount++
	return nil, operation.Error
}

// Put stores a value in the repository
func (m *MockRepository) Put(bucket string, key string, data []byte) error {
	startTime := time.Now()
	m.mu.Lock()
	defer m.mu.Unlock()

	// Simulate delay
	if m.delay > 0 {
		time.Sleep(m.delay)
	}

	// Record operation
	operation := MockRepositoryOperation{
		Operation: "PUT",
		Bucket:    bucket,
		Key:       key,
		Data:      data,
		Timestamp: startTime,
		Duration:  time.Since(startTime),
	}

	if m.shouldError() || m.readOnly {
		operation.Error = m.putError
		m.operations = append(m.operations, operation)
		m.putCount++
		return m.putError
	}

	// Create bucket if it doesn't exist
	if !m.buckets[bucket] {
		if m.bucketError != nil {
			operation.Error = m.bucketError
			m.operations = append(m.operations, operation)
			m.putCount++
			return m.bucketError
		}
		m.buckets[bucket] = true
		m.data[bucket] = make(map[string][]byte)
		m.bucketCount++
	}

	// Store value
	m.data[bucket][key] = data
	m.operations = append(m.operations, operation)
	m.putCount++

	return nil
}

// Delete removes a value from the repository
func (m *MockRepository) Delete(bucket string, key string) error {
	startTime := time.Now()
	m.mu.Lock()
	defer m.mu.Unlock()

	// Simulate delay
	if m.delay > 0 {
		time.Sleep(m.delay)
	}

	// Record operation
	operation := MockRepositoryOperation{
		Operation: "DELETE",
		Bucket:    bucket,
		Key:       key,
		Timestamp: startTime,
		Duration:  time.Since(startTime),
	}

	if m.shouldError() || m.readOnly {
		operation.Error = m.deleteError
		m.operations = append(m.operations, operation)
		m.deleteCount++
		return m.deleteError
	}

	// Check if bucket exists
	if !m.buckets[bucket] {
		operation.Error = &MockRepositoryError{
			Type:    "bucket_not_found",
			Message: "Bucket not found: " + bucket,
		}
		m.operations = append(m.operations, operation)
		m.deleteCount++
		return operation.Error
	}

	// Delete key if it exists
	if bucketData, exists := m.data[bucket]; exists {
		if _, exists := bucketData[key]; exists {
			delete(bucketData, key)
			m.operations = append(m.operations, operation)
			m.deleteCount++
			return nil
		}
	}

	// Key not found
	operation.Error = &MockRepositoryError{
		Type:    "key_not_found",
		Message: "Key not found: " + key,
	}
	m.operations = append(m.operations, operation)
	m.deleteCount++
	return operation.Error
}

// GetAll retrieves all key-value pairs from a bucket
func (m *MockRepository) GetAll(bucket string) (map[string][]byte, error) {
	startTime := time.Now()
	m.mu.Lock()
	defer m.mu.Unlock()

	// Simulate delay
	if m.delay > 0 {
		time.Sleep(m.delay)
	}

	// Record operation
	operation := MockRepositoryOperation{
		Operation: "GETALL",
		Bucket:    bucket,
		Timestamp: startTime,
		Duration:  time.Since(startTime),
	}

	if m.shouldError() {
		operation.Error = m.getError
		m.operations = append(m.operations, operation)
		m.getCount++
		return nil, m.getError
	}

	// Check if bucket exists
	if !m.buckets[bucket] {
		operation.Error = &MockRepositoryError{
			Type:    "bucket_not_found",
			Message: "Bucket not found: " + bucket,
		}
		m.operations = append(m.operations, operation)
		m.getCount++
		return nil, operation.Error
	}

	// Return copy of bucket data
	bucketData := m.data[bucket]
	result := make(map[string][]byte, len(bucketData))
	for k, v := range bucketData {
		result[k] = v
	}

	m.operations = append(m.operations, operation)
	m.getCount++
	return result, nil
}

// Exists checks if a key exists in a bucket
func (m *MockRepository) Exists(bucket string, key string) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if !m.buckets[bucket] {
		return false
	}

	bucketData, exists := m.data[bucket]
	if !exists {
		return false
	}

	_, exists = bucketData[key]
	return exists
}

// Mock control methods

// SetData sets a value directly in the repository (for test setup)
func (m *MockRepository) SetData(bucket, key string, data []byte) {
	m.mu.Lock()
	defer m.mu.Unlock()

	// Create bucket if it doesn't exist
	if !m.buckets[bucket] {
		m.buckets[bucket] = true
		m.data[bucket] = make(map[string][]byte)
		m.bucketCount++
	}

	m.data[bucket][key] = data
}

// SetError sets the next error to return
func (m *MockRepository) SetError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.nextError = err
}

// SetGetError sets error for get operations
func (m *MockRepository) SetGetError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.getError = err
}

// SetPutError sets error for put operations
func (m *MockRepository) SetPutError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.putError = err
}

// SetDeleteError sets error for delete operations
func (m *MockRepository) SetDeleteError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.deleteError = err
}

// SetBucketError sets error for bucket operations
func (m *MockRepository) SetBucketError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.bucketError = err
}

// SetErrorCount sets the number of times to return an error
func (m *MockRepository) SetErrorCount(count int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.maxErrors = count
	m.errorCount = 0
}

// SetReadOnly configures the repository as read-only
func (m *MockRepository) SetReadOnly(readOnly bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.readOnly = readOnly
}

// SetAutoFail configures automatic failure mode
func (m *MockRepository) SetAutoFail(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.autoFail = enabled
}

// SetDelay sets operation delay
func (m *MockRepository) SetDelay(delay time.Duration) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.delay = delay
}

// shouldError determines if an error should be returned
func (m *MockRepository) shouldError() bool {
	if m.autoFail {
		return true
	}
	if m.maxErrors > 0 && m.errorCount < m.maxErrors {
		m.errorCount++
		return true
	}
	return m.nextError != nil
}

// Query methods

// GetOperationHistory returns the history of all operations
func (m *MockRepository) GetOperationHistory() []MockRepositoryOperation {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Return a copy to prevent external modification
	history := make([]MockRepositoryOperation, len(m.operations))
	copy(history, m.operations)
	return history
}

// GetBuckets returns a list of all bucket names
func (m *MockRepository) GetBuckets() []string {
	m.mu.RLock()
	defer m.mu.RUnlock()

	buckets := make([]string, 0, len(m.buckets))
	for bucket := range m.buckets {
		buckets = append(buckets, bucket)
	}
	return buckets
}

// GetBucketSize returns the number of keys in a bucket
func (m *MockRepository) GetBucketSize(bucket string) int {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if bucketData, exists := m.data[bucket]; exists {
		return len(bucketData)
	}
	return 0
}

// GetStatistics returns repository statistics
func (m *MockRepository) GetStatistics() MockRepositoryStatistics {
	m.mu.RLock()
	defer m.mu.RUnlock()

	return MockRepositoryStatistics{
		GetCount:    m.getCount,
		PutCount:    m.putCount,
		DeleteCount: m.deleteCount,
		BucketCount: m.bucketCount,
		TotalOps:    int64(len(m.operations)),
		ErrorCount:  int64(m.errorCount),
	}
}

// Reset methods

// ClearOperationHistory clears the operation history
func (m *MockRepository) ClearOperationHistory() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.operations = m.operations[:0]
}

// ClearBucket removes all data from a bucket
func (m *MockRepository) ClearBucket(bucket string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.data[bucket] != nil {
		m.data[bucket] = make(map[string][]byte)
	}
}

// ClearAll removes all data from the repository
func (m *MockRepository) ClearAll() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.data = make(map[string]map[string][]byte)
	m.buckets = make(map[string]bool)
	m.operations = m.operations[:0]
	m.getCount = 0
	m.putCount = 0
	m.deleteCount = 0
	m.bucketCount = 0
	m.errorCount = 0
}

// Reset resets all mock state
func (m *MockRepository) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.ClearAll()
	m.nextError = nil
	m.getError = nil
	m.putError = nil
	m.deleteError = nil
	m.bucketError = nil
	m.maxErrors = 0
	m.readOnly = false
	m.autoFail = false
	m.delay = 0
}

// Assertion methods

// AssertDataExists asserts that data exists for a given bucket and key
func (m *MockRepository) AssertDataExists(bucket, key string) bool {
	return m.Exists(bucket, key)
}

// AssertDataEquals asserts that data for a given bucket and key equals expected value
func (m *MockRepository) AssertDataEquals(bucket, key string, expectedData []byte) bool {
	data, err := m.Get(bucket, key)
	if err != nil {
		return false
	}
	if len(data) != len(expectedData) {
		return false
	}
	for i := range data {
		if data[i] != expectedData[i] {
			return false
		}
	}
	return true
}

// AssertOperationCount asserts that a specific number of operations occurred
func (m *MockRepository) AssertOperationCount(operationType string, expectedCount int) bool {
	history := m.GetOperationHistory()
	count := 0
	for _, op := range history {
		if op.Operation == operationType {
			count++
		}
	}
	return count == expectedCount
}

// MockRepositoryError represents a mock repository error
type MockRepositoryError struct {
	Type    string
	Message string
}

func (e *MockRepositoryError) Error() string {
	return e.Message
}

// MockRepositoryStatistics represents repository statistics
type MockRepositoryStatistics struct {
	GetCount    int64
	PutCount    int64
	DeleteCount int64
	BucketCount int64
	TotalOps    int64
	ErrorCount  int64
}

// MockRepositoryFactory provides factory methods for creating test repositories
type MockRepositoryFactory struct{}

// NewMockRepositoryFactory creates a new mock repository factory
func NewMockRepositoryFactory() *MockRepositoryFactory {
	return &MockRepositoryFactory{}
}

// CreateSimpleRepository creates a simple mock repository
func (f *MockRepositoryFactory) CreateSimpleRepository() *MockRepository {
	return NewMockRepository()
}

// CreateErrorRepository creates a mock repository that returns errors
func (f *MockRepositoryFactory) CreateErrorRepository(err error) *MockRepository {
	repo := NewMockRepository()
	repo.SetError(err)
	return repo
}

// CreateReadOnlyRepository creates a read-only mock repository
func (f *MockRepositoryFactory) CreateReadOnlyRepository() *MockRepository {
	repo := NewMockRepository()
	repo.SetReadOnly(true)
	return repo
}

// CreateDelayedRepository creates a mock repository with operation delays
func (f *MockRepositoryFactory) CreateDelayedRepository(delay time.Duration) *MockRepository {
	repo := NewMockRepository()
	repo.SetDelay(delay)
	return repo
}

// CreatePopulatedRepository creates a mock repository with initial data
func (f *MockRepositoryFactory) CreatePopulatedRepository(data map[string]map[string][]byte) *MockRepository {
	repo := NewMockRepository()
	for bucket, bucketData := range data {
		for key, value := range bucketData {
			repo.SetData(bucket, key, value)
		}
	}
	return repo
}

// CreateRepositoryFromMessages creates a mock repository from messages
func (f *MockRepositoryFactory) CreateRepositoryFromMessages(messages []models.Message, bucketName string) *MockRepository {
	repo := NewMockRepository()
	for i, msg := range messages {
		// Simple serialization for testing
		data := []byte(msg.Text)
		key := msg.Username + "_" + string(rune(i))
		repo.SetData(bucketName, key, data)
	}
	return repo
}
