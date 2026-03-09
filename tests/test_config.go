package tests

import (
	"go.uber.org/zap"
	"time"
)

// TestConfig provides configuration for different test environments
type TestConfig struct {
	// Database settings
	DatabasePath string
	UseMemoryDB  bool

	// External service mocks
	MockOpenAI   bool
	MockTelegram bool
	MockQueue    bool

	// Test execution settings
	TestTimeout   time.Duration
	ParallelTests int

	// Performance settings
	TargetLatency time.Duration
	MaxThroughput int

	// Logging
	LogLevel zap.AtomicLevel

	// Error simulation
	EnableErrorScenarios bool
}

// GetUnitTestConfig returns configuration for unit tests
func GetUnitTestConfig() *TestConfig {
	logLevel := zap.NewAtomicLevelAt(zap.ErrorLevel)

	return &TestConfig{
		DatabasePath:         "",
		UseMemoryDB:          true,
		MockOpenAI:           true,
		MockTelegram:         true,
		MockQueue:            true,
		TestTimeout:          30 * time.Second,
		ParallelTests:        4,
		TargetLatency:        100 * time.Millisecond,
		MaxThroughput:        100,
		LogLevel:             logLevel,
		EnableErrorScenarios: true,
	}
}

// GetIntegrationTestConfig returns configuration for integration tests
func GetIntegrationTestConfig() *TestConfig {
	logLevel := zap.NewAtomicLevelAt(zap.InfoLevel)

	return &TestConfig{
		DatabasePath:         "",
		UseMemoryDB:          false, // Use real temporary database
		MockOpenAI:           true,  // Still mock external APIs
		MockTelegram:         true,
		MockQueue:            false, // Use real queue for integration
		TestTimeout:          120 * time.Second,
		ParallelTests:        2,
		TargetLatency:        500 * time.Millisecond,
		MaxThroughput:        50,
		LogLevel:             logLevel,
		EnableErrorScenarios: true,
	}
}

// GetConcurrentTestConfig returns configuration for concurrent tests
func GetConcurrentTestConfig() *TestConfig {
	logLevel := zap.NewAtomicLevelAt(zap.WarnLevel)

	return &TestConfig{
		DatabasePath:         "",
		UseMemoryDB:          true,
		MockOpenAI:           true,
		MockTelegram:         true,
		MockQueue:            true,
		TestTimeout:          300 * time.Second,
		ParallelTests:        10,
		TargetLatency:        200 * time.Millisecond,
		MaxThroughput:        200,
		LogLevel:             logLevel,
		EnableErrorScenarios: true,
	}
}

// GetPerformanceTestConfig returns configuration for performance benchmarks
func GetPerformanceTestConfig() *TestConfig {
	logLevel := zap.NewAtomicLevelAt(zap.FatalLevel) // Minimal logging for benchmarks

	return &TestConfig{
		DatabasePath:         "",
		UseMemoryDB:          true,
		MockOpenAI:           true,
		MockTelegram:         true,
		MockQueue:            true,
		TestTimeout:          600 * time.Second,
		ParallelTests:        1,                     // Sequential for benchmarks
		TargetLatency:        50 * time.Millisecond, // Stricter targets
		MaxThroughput:        500,
		LogLevel:             logLevel,
		EnableErrorScenarios: false, // No error scenarios in benchmarks
	}
}

// ApplyDefaults applies default values to unset configuration fields
func (c *TestConfig) ApplyDefaults() {
	if c.TestTimeout == 0 {
		c.TestTimeout = 60 * time.Second
	}
	if c.ParallelTests == 0 {
		c.ParallelTests = 4
	}
	if c.TargetLatency == 0 {
		c.TargetLatency = 100 * time.Millisecond
	}
	if c.MaxThroughput == 0 {
		c.MaxThroughput = 100
	}
}
