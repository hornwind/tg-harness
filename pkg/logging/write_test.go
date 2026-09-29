package logging

import (
	"bytes"
	"testing"

	"github.com/stretchr/testify/assert"
	"go.uber.org/zap/zapcore"
)

// callWrite isolates the Write call in its own frame so the caller
// attribution assert can distinguish Write's caller from Write itself.
func callWrite(l *Logger, s string) (int, error) {
	return l.Write([]byte(s))
}

// TestWriteAttributesCallerToCaller: records written through the io.Writer
// adapter must attribute to Write's caller, not the adapter frame inside
// logger.go.
func TestWriteAttributesCallerToCaller(t *testing.T) {
	restoreLevel(t)
	atomicLevel.SetLevel(zapcore.InfoLevel)

	var buf bytes.Buffer
	l := newCapturingLogger(t, zapcore.AddSync(&buf))

	n, err := callWrite(l, "hello\n")
	assert.NoError(t, err)
	assert.Equal(t, 6, n)

	out := buf.String()
	// Message logged with the trailing newline trimmed: an untrimmed
	// newline would render as "hello\n\n" (message plus line ending).
	assert.Contains(t, out, "\thello")
	assert.NotContains(t, out, "hello\n\n")
	assert.Contains(t, out, "write_test.go:")
	assert.NotContains(t, out, "logger.go:")
}
