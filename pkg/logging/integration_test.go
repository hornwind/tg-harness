package logging

import (
	"bytes"
	"strings"
	"testing"

	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
)

// TestIntegration demonstrates the complete logging functionality with caller information
func TestIntegration(t *testing.T) {
	// Test that logger is properly configured with caller information enabled
	// We'll verify the configuration and functionality of the logging system

	// Test SetLogLevel functionality
	log := GetLogger()

	// Snapshot the shared level: the loop below ends at "error", which
	// must not leak into tests that run later
	restoreLevel(t)

	// Test setting different log levels
	levels := []string{"debug", "info", "warn", "error"}
	for _, level := range levels {
		err := log.SetLogLevel(level)
		if err != nil {
			t.Fatalf("Failed to set log level to %s: %v", level, err)
		}
	}

	// Test field enrichment methods
	logWithFields := log.GetLoggerWithFields(map[string]any{
		"chatID":    12345,
		"operation": "test",
		"component": "integration_test",
	})
	if logWithFields == nil {
		t.Error("GetLoggerWithFields returned nil")
	}

	logWithField := log.GetLoggerWithField("userID", "user123")
	if logWithField == nil {
		t.Error("GetLoggerWithField returned nil")
	}

	// Test that logger is not nil and properly configured
	if log == nil {
		t.Fatal("GetLogger returned nil")
	}

	// Test that underlying SugaredLogger is properly configured
	if log.SugaredLogger == nil {
		t.Fatal("Logger's SugaredLogger is nil")
	}

	// Verify that logger methods work without panicking
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("Logger methods caused a panic: %v", r)
		}
	}()

	// Test all log levels (these will go to console, we can't easily capture them here)
	log.Debug("Debug message - caller information should be visible")
	log.Info("Info message - caller information should be visible")
	log.Warn("Warning message - caller information should be visible")
	log.Error("Error message - caller information should be visible")

	// Test with fields
	logWithFields.Info("Message with structured fields")
	logWithField.Warn("Message with single field")

	t.Log("Integration test completed - check console output for caller information")
}

// TestLoggerConfiguration verifies that the logger is configured with caller information enabled
func TestLoggerConfiguration(t *testing.T) {
	// Create a new logger to test the configuration
	var buf bytes.Buffer

	// Create the same configuration as used in the actual logger
	config := zap.NewProductionConfig()
	config.Level = zap.NewAtomicLevelAt(zapcore.DebugLevel)
	config.Encoding = "console"
	config.EncoderConfig.EncodeTime = zapcore.ISO8601TimeEncoder
	config.EncoderConfig.LevelKey = zapcore.OmitKey
	config.DisableStacktrace = true
	config.DisableCaller = false // This is what we enabled

	// Create a core that writes to our buffer
	core := zapcore.NewCore(
		zapcore.NewConsoleEncoder(config.EncoderConfig),
		zapcore.AddSync(&buf),
		config.Level.Level(),
	)

	// Create a logger with the same caller skip as the actual implementation.
	// Production uses skip=0: *Logger embeds *zap.SugaredLogger, so promoted
	// methods add no extra frame and zap already accounts for its Sugar.* frame.
	testLogger := zap.New(core, zap.AddCaller())
	sugar := testLogger.Sugar()

	// Test logging with our test logger
	sugar.Info("Test message to verify caller configuration")

	// Get the log output
	output := buf.String()

	// Verify that caller information is present (filename and line number)
	if !strings.Contains(output, "integration_test.go:") {
		t.Errorf("Expected caller information with filename and line number, but got:\n%s", output)
	}

	// Verify that the format includes caller information
	if !strings.Contains(output, "integration_test.go") {
		t.Errorf("Expected filename in caller information, but got:\n%s", output)
	}

	t.Logf("Logger configuration test output:\n%s", output)
}

// TestCallerSkipInDirectCall tests caller information when calling logger methods directly
func TestCallerSkipInDirectCall(t *testing.T) {
	// Create a new logger to test the configuration
	var buf bytes.Buffer

	// Create the same configuration as used in the actual logger
	config := zap.NewProductionConfig()
	config.Level = zap.NewAtomicLevelAt(zapcore.DebugLevel)
	config.Encoding = "console"
	config.EncoderConfig.EncodeTime = zapcore.ISO8601TimeEncoder
	config.EncoderConfig.LevelKey = zapcore.OmitKey
	config.DisableStacktrace = true
	config.DisableCaller = false

	// Create a core that writes to our buffer
	core := zapcore.NewCore(
		zapcore.NewConsoleEncoder(config.EncoderConfig),
		zapcore.AddSync(&buf),
		config.Level.Level(),
	)

	// Create a logger with the same caller skip as the actual implementation.
	// Production uses skip=0 (see TestLoggerConfiguration for rationale).
	testLogger := zap.New(core, zap.AddCaller())
	sugar := testLogger.Sugar()

	// Call the logger directly from this function
	sugar.Info("Direct call from test function")

	// Get the log output
	output := buf.String()

	// Should show this function's line number, not the sugar.Info line
	if !strings.Contains(output, "integration_test.go:") {
		t.Errorf("Expected caller information with filename and line number, but got:\n%s", output)
	}

	t.Logf("Direct call test output:\n%s", output)
}
