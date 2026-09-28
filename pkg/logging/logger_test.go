package logging

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestLoggerAPICompatibility(t *testing.T) {
	logger := GetLogger()
	assert.NotNil(t, logger)

	// Test Logger methods
	chained := logger.WithString("key", "value").
		WithInt("count", 42).
		WithBool("enabled", true)
	assert.NotNil(t, chained)

	// Test that Logger has logging methods (inherited from zap.SugaredLogger)
	assert.NotPanics(t, func() {
		chained.Info("test message")
		chained.Debugf("formatted message: %s", "test")
	})

	// Test GetLoggerWithField and GetLoggerWithFields
	loggerWithField := logger.GetLoggerWithField("field", "value")
	assert.NotNil(t, loggerWithField)

	loggerWithFields := logger.GetLoggerWithFields(map[string]any{
		"key1": "value1",
		"key2": 42,
	})
	assert.NotNil(t, loggerWithFields)

	// Test SetLogLevel; restore the shared level so the debug change does
	// not leak into tests that run after this one
	restoreLevel(t)
	assert.NotPanics(t, func() {
		err := logger.SetLogLevel("debug")
		assert.NoError(t, err)
	})
}

func TestLoggerFluentInterface(t *testing.T) {
	logger := GetLogger()

	// Test fluent chaining
	chained := logger.
		WithString("string", "value").
		WithInt("int", 42).
		WithFloat64("float", 3.14).
		WithBool("bool", true).
		WithAny("any", map[string]string{"nested": "value"})

	assert.NotNil(t, chained)

	// Test that we can continue chaining from Logger
	moreChained := chained.
		WithString("another", "chain").
		WithInt64("int64", 1234567890)

	assert.NotNil(t, moreChained)

	// Test logging at the end of chain
	assert.NotPanics(t, func() {
		moreChained.Info("end of chain test")
	})
}

func TestValidateLogLevel(t *testing.T) {
	tests := []struct {
		name    string
		level   string
		wantErr bool
	}{
		{"valid debug", "debug", false},
		{"valid info", "info", false},
		{"valid warn", "warn", false},
		{"valid error", "error", false},
		{"invalid level", "invalid", true},
		{"empty level", "", true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := ValidateLogLevel(tt.level)
			if tt.wantErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}
