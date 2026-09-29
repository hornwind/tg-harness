package logging

import (
	"fmt"
	"os"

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

// atomicLevel is the single level enabler behind every logger this package
// builds. Mutated only by SetLogLevel. AtomicLevel shares its internal
// counter across copies, so the root core and every With*-derived child --
// including package-level children captured at init -- observe level
// changes without rebuilding anything.
var atomicLevel = zap.NewAtomicLevelAt(zapcore.InfoLevel)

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
	// +1 caller skip so records attribute to Write's caller, not this
	// adapter frame. Std-library adapters (e.g. log.Logger.SetOutput) add
	// one more frame and will still show the adapter's caller.
	l.WithOptions(zap.AddCallerSkip(1)).Info(string(b))
	return n, nil
}

// SetLogLevel changes the verbosity of every logger this package built.
// The level lives in one shared zap.AtomicLevel wired into the root core in
// init; derived children reuse the same enabler, so flipping it re-levels
// the root, long-lived package-level children, and future loggers alike --
// no core rebuild, no encoder swap (severity column retained), no pointer
// write, race-free under concurrent log calls. Kept as a method for API
// compatibility; the effect is global and the receiver's own fields
// (including injected SugaredLoggers) are not touched.
func (l *Logger) SetLogLevel(level string) error {
	if err := ValidateLogLevel(level); err != nil {
		return err
	}
	var zapLevel zapcore.Level
	if err := zapLevel.UnmarshalText([]byte(level)); err != nil {
		return fmt.Errorf("invalid log level %q: %w", level, err)
	}
	atomicLevel.SetLevel(zapLevel)
	return nil
}

// newLogger is the single production construction path: console encoder
// with ISO8601 timestamps, caller enabled, stacktrace disabled, no sampling,
// and the shared atomicLevel as the level enabler. init and the capturing
// tests share it, so a regression to an unshared AtomicLevel anywhere in
// this path breaks the test suite immediately.
func newLogger(ws zapcore.WriteSyncer) *Logger {
	encoderConfig := zap.NewProductionEncoderConfig()
	encoderConfig.EncodeTime = zapcore.ISO8601TimeEncoder
	// atomicLevel passes by value but copies share the internal counter,
	// so SetLogLevel flipping the package var re-levels every logger built
	// here; an inline NewAtomicLevelAt instead would silently no-op it.
	core := zapcore.NewCore(zapcore.NewConsoleEncoder(encoderConfig), ws, atomicLevel)
	// No AddCallerSkip (skip=0): *Logger embeds *zap.SugaredLogger, so
	// promoted methods (Info/Warn/...) add no extra stack frame. zap already
	// accounts for its own Sugar.* frame, so any non-zero skip over-reports
	// the caller's caller (verified empirically). Write compensates its own
	// adapter frame locally via WithOptions(zap.AddCallerSkip(1)).
	return &Logger{zap.New(core, zap.AddCaller()).Sugar()}
}

func init() {
	defaultLogger = newLogger(zapcore.Lock(os.Stderr))
}
