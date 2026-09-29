package logging

import (
	"bytes"
	"strings"
	"testing"

	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
)

// Test function that simulates how the AI package uses the logger
func simulateAIPackageLogging() {
	// This simulates the pattern used in AI package: var log = logging.GetLogger()
	log := GetLogger()
	log.Info("This is a message from AI package simulation")
}

func TestCallerSkipBehavior(t *testing.T) {
	// Create a buffer to capture log output
	var buf bytes.Buffer

	// Create a custom encoder config that includes caller information
	encoderConfig := zapcore.EncoderConfig{
		TimeKey:        "T",
		LevelKey:       "L",
		NameKey:        "N",
		CallerKey:      "C",
		FunctionKey:    zapcore.OmitKey,
		MessageKey:     "M",
		LineEnding:     zapcore.DefaultLineEnding,
		EncodeLevel:    zapcore.CapitalLevelEncoder,
		EncodeTime:     zapcore.ISO8601TimeEncoder,
		EncodeDuration: zapcore.StringDurationEncoder,
		EncodeCaller:   zapcore.ShortCallerEncoder,
	}

	// Create a core that writes to our buffer
	core := zapcore.NewCore(
		zapcore.NewConsoleEncoder(encoderConfig),
		zapcore.AddSync(&buf),
		zapcore.DebugLevel,
	)

	// Caller skip of 1, contrasting TestCallerWithoutSkip below; production uses skip=0 (rationale in logger.go)
	logger := zap.New(core, zap.AddCaller(), zap.AddCallerSkip(1))
	sugar := logger.Sugar()

	// Temporarily replace the default logger's underlying logger
	originalLogger := defaultLogger.SugaredLogger
	defaultLogger.SugaredLogger = sugar
	defer func() {
		defaultLogger.SugaredLogger = originalLogger
	}()

	// Call the function that simulates AI package logging
	simulateAIPackageLogging()

	// Get the log output
	output := buf.String()

	// The caller should be caller_test.go, not the logger wrapper
	if !strings.Contains(output, "caller_test.go") {
		t.Errorf("Expected caller information to contain 'caller_test.go', but got:\n%s", output)
	}

	// Check that it shows the correct line number where simulateAIPackageLogging is called
	// With AddCallerSkip(1), it should show line 57 where simulateAIPackageLogging() is called
	if !strings.Contains(output, "caller_test.go:57") {
		t.Errorf("Expected line number 57 in caller, but got:\n%s", output)
	}

	t.Logf("Caller skip test output:\n%s", output)
}

func TestCallerWithoutSkip(t *testing.T) {
	// Create a buffer to capture log output
	var buf bytes.Buffer

	// Create a custom encoder config that includes caller information
	encoderConfig := zapcore.EncoderConfig{
		TimeKey:        "T",
		LevelKey:       "L",
		NameKey:        "N",
		CallerKey:      "C",
		FunctionKey:    zapcore.OmitKey,
		MessageKey:     "M",
		LineEnding:     zapcore.DefaultLineEnding,
		EncodeLevel:    zapcore.CapitalLevelEncoder,
		EncodeTime:     zapcore.ISO8601TimeEncoder,
		EncodeDuration: zapcore.StringDurationEncoder,
		EncodeCaller:   zapcore.ShortCallerEncoder,
	}

	// Create a core that writes to our buffer
	core := zapcore.NewCore(
		zapcore.NewConsoleEncoder(encoderConfig),
		zapcore.AddSync(&buf),
		zapcore.DebugLevel,
	)

	// Create a logger WITHOUT caller skip to see the difference
	logger := zap.New(core, zap.AddCaller())
	sugar := logger.Sugar()

	// Temporarily replace the default logger's underlying logger
	originalLogger := defaultLogger.SugaredLogger
	defaultLogger.SugaredLogger = sugar
	defer func() {
		defaultLogger.SugaredLogger = originalLogger
	}()

	// Call the function that simulates AI package logging
	simulateAIPackageLogging()

	// Get the log output
	output := buf.String()

	// Without caller skip, it should show line 16 where log.Info() is actually called
	if !strings.Contains(output, "caller_test.go:16") {
		t.Errorf("Expected line number 16 in caller without skip, but got:\n%s", output)
	}

	t.Logf("Without caller skip test output:\n%s", output)
}
