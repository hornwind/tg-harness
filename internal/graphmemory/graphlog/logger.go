// Package graphlog is the leaf logger package. The prompts parsers and
// the pipeline helpers log through this interface while the root package
// imports them, so defining the interface in the root would create an
// import cycle. No logging library is imported here; the application
// adapts its own logging package at the bot layer.
package graphlog

// Field is one structured key/value pair.
type Field struct {
	Key   string
	Value any
}

// Logger is the minimal logging surface of the graph memory package.
type Logger interface {
	Info(msg string, fields ...Field)
	Warn(msg string, fields ...Field)
	Error(msg string, fields ...Field)
}

type noopLogger struct{}

func (noopLogger) Info(string, ...Field)  {}
func (noopLogger) Warn(string, ...Field)  {}
func (noopLogger) Error(string, ...Field) {}

// NoopLogger discards everything; it is the default when none is injected.
func NoopLogger() Logger { return noopLogger{} }
