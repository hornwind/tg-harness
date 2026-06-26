package logging

import (
	"fmt"

	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
)

// ValidateLogLevel validates that the provided log level is valid
func ValidateLogLevel(level string) error {
	var zapLevel zapcore.Level
	if level == "" {
		return fmt.Errorf("log level is empty")
	}
	if err := zapLevel.UnmarshalText([]byte(level)); err != nil {
		return fmt.Errorf("invalid log level %q: %w", level, err)
	}
	return nil
}

type Logger struct {
	*zap.SugaredLogger
}

var defaultLogger *Logger

func GetLogger() *Logger {
	return defaultLogger
}

func (l *Logger) GetLoggerWithField(k string, v interface{}) *Logger {
	return &Logger{l.With(k, v)}
}

func (l *Logger) GetLoggerWithFields(fields map[string]any) *Logger {
	// Convert map to key-value pairs for zap
	args := make([]interface{}, 0, len(fields)*2)
	for k, v := range fields {
		args = append(args, k, v)
	}
	return &Logger{l.With(args...)}
}

// Typed field methods for better type safety and fluent interface
func (l *Logger) WithString(key, value string) *Logger {
	return &Logger{l.With(zap.String(key, value))}
}

func (l *Logger) WithFloat32(key string, value float32) *Logger {
	return &Logger{l.With(zap.Float32(key, value))}
}

func (l *Logger) WithFloat64(key string, value float64) *Logger {
	return &Logger{l.With(zap.Float64(key, value))}
}

func (l *Logger) WithInt(key string, value int) *Logger {
	return &Logger{l.With(zap.Int(key, value))}
}

func (l *Logger) WithInt64(key string, value int64) *Logger {
	return &Logger{l.With(zap.Int64(key, value))}
}

func (l *Logger) WithBool(key string, value bool) *Logger {
	return &Logger{l.With(zap.Bool(key, value))}
}

func (l *Logger) WithAny(key string, value interface{}) *Logger {
	return &Logger{l.With(zap.Any(key, value))}
}

func (l *Logger) WithError(err error) *Logger {
	return &Logger{l.With(zap.Error(err))}
}

func (l *Logger) Write(b []byte) (int, error) {
	n := len(b)
	if n > 0 && b[n-1] == '\n' {
		b = b[:n-1]
	}
	l.Info(string(b))
	return n, nil
}

func (l *Logger) SetLogLevel(level string) error {
	var zapLevel zapcore.Level
	if err := zapLevel.UnmarshalText([]byte(level)); err != nil {
		return err
	}

	// Create new logger configuration with the new level
	config := zap.NewProductionConfig()
	config.Level = zap.NewAtomicLevelAt(zapLevel)
	config.Encoding = "console"
	config.EncoderConfig.EncodeTime = zapcore.ISO8601TimeEncoder
	config.EncoderConfig.LevelKey = zapcore.OmitKey
	config.DisableStacktrace = true
	config.DisableCaller = false

	// Create new logger.
	// AddCallerSkip is intentionally omitted (skip=0): *Logger embeds
	// *zap.SugaredLogger, so promoted methods (Info/Warn/...) add no extra
	// stack frame. zap already accounts for its own Sugar.* frame, so any
	// non-zero skip over-reports the caller's caller (verified empirically).
	newLogger, err := config.Build()
	if err != nil {
		return err
	}

	// Replace the existing logger
	l.SugaredLogger = newLogger.Sugar()
	return nil
}

func init() {
	// Create the default production configuration
	config := zap.NewProductionConfig()
	config.EncoderConfig.EncodeTime = zapcore.ISO8601TimeEncoder
	config.DisableStacktrace = true
	config.Level = zap.NewAtomicLevelAt(zap.InfoLevel)
	config.Encoding = "console"
	config.DisableCaller = false

	// Build the logger.
	// No AddCallerSkip: see SetLogLevel for why skip=0 is correct.
	logger, err := config.Build()
	if err != nil {
		panic(err)
	}

	// Create and set the default logger
	defaultLogger = &Logger{logger.Sugar()}
}
