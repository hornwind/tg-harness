package logging

import (
	"bytes"
	"fmt"
	"io"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"go.uber.org/zap/zapcore"
)

// No t.Parallel anywhere in this package: every test shares the package
// globals (defaultLogger, atomicLevel).

// newCapturingLogger routes the production construction path into ws, so
// tests exercise the exact core init uses and SetLogLevel drives the
// captured logger exactly like the default one.
func newCapturingLogger(t *testing.T, ws zapcore.WriteSyncer) *Logger {
	t.Helper()
	return newLogger(ws)
}

// restoreLevel snapshots atomicLevel and restores it when the test finishes,
// so a level change cannot leak into tests that run later.
func restoreLevel(t *testing.T) {
	t.Helper()
	saved := atomicLevel.Level()
	t.Cleanup(func() {
		atomicLevel.SetLevel(saved)
	})
}

// columnCount returns the number of tab-separated console columns in the
// last log line of s.
func columnCount(s string) int {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	return strings.Count(lines[len(lines)-1], "\t") + 1
}

// TestSetLogLevelKeepsSeverityColumnAndCore guards the severity column and
// the core: SetLogLevel must neither strip the severity column nor orphan a
// previously swapped-in core.
func TestSetLogLevelKeepsSeverityColumnAndCore(t *testing.T) {
	restoreLevel(t)

	var buf bytes.Buffer
	capturing := newCapturingLogger(t, zapcore.AddSync(&buf))
	orig := defaultLogger.SugaredLogger
	defaultLogger.SugaredLogger = capturing.SugaredLogger
	t.Cleanup(func() {
		defaultLogger.SugaredLogger = orig
	})

	defaultLogger.Info("before level change")
	before := buf.String()
	assert.Contains(t, before, "\tinfo\t")

	if err := defaultLogger.SetLogLevel("error"); err != nil {
		t.Fatalf("SetLogLevel(error) failed: %v", err)
	}
	defaultLogger.Info("should be filtered out")
	defaultLogger.Error("after level change")
	after := buf.String()

	assert.Contains(t, after, "\terror\t")
	assert.NotContains(t, after, "should be filtered out")
	// The swapped-in core must keep receiving records: the previous
	// implementation rebuilt the core and silenced this buffer entirely.
	assert.Equal(t, columnCount(before), columnCount(after))

	t.Run("idempotent at same level", func(t *testing.T) {
		restoreLevel(t)
		var sub bytes.Buffer
		subCapturing := newCapturingLogger(t, zapcore.AddSync(&sub))
		subOrig := defaultLogger.SugaredLogger
		defaultLogger.SugaredLogger = subCapturing.SugaredLogger
		t.Cleanup(func() {
			defaultLogger.SugaredLogger = subOrig
		})

		assert.NoError(t, defaultLogger.SetLogLevel("info"))
		assert.NoError(t, defaultLogger.SetLogLevel("info"))
		defaultLogger.Info("idempotent message")
		assert.Contains(t, sub.String(), "\tinfo\t")
	})
}

// TestSetLogLevelChildrenFollowSharedLevel guards long-lived children
// derived before any level change, like the package-level cron loggers:
// they must follow every later level change.
func TestSetLogLevelChildrenFollowSharedLevel(t *testing.T) {
	restoreLevel(t)

	var buf bytes.Buffer
	l := newCapturingLogger(t, zapcore.AddSync(&buf))
	child := l.WithString("component", "controller")

	assert.NoError(t, l.SetLogLevel("debug"))
	child.Debug("debug follows shared level")
	assert.Contains(t, buf.String(), "debug follows shared level")
	// Console encoder renders fields as a spaced JSON object.
	assert.Contains(t, buf.String(), fmt.Sprintf("%q: %q", "component", "controller"))

	buf.Reset()

	assert.NoError(t, l.SetLogLevel("error"))
	child.Info("info hidden at error level")
	child.Error("error follows shared level")
	out := buf.String()
	assert.NotContains(t, out, "info hidden at error level")
	assert.Contains(t, out, "error follows shared level")
	assert.Contains(t, out, fmt.Sprintf("%q: %q", "component", "controller"))
}

// TestSetLogLevelConcurrentWithLogging is meaningful only under -race: the
// previous SetLogLevel implementation overwrote the SugaredLogger pointer
// unsynchronized while promoted methods read it.
func TestSetLogLevelConcurrentWithLogging(t *testing.T) {
	restoreLevel(t)

	// zapcore.Lock: a raw bytes.Buffer shared by the logging goroutines
	// would itself be a fixture race, independent of the code under test.
	var buf bytes.Buffer
	l := newCapturingLogger(t, zapcore.Lock(zapcore.AddSync(&buf)))

	stop := make(chan struct{})
	var wg sync.WaitGroup
	for i := range 4 {
		wg.Go(func() {
			for j := 0; ; j++ {
				select {
				case <-stop:
					return
				default:
				}
				// Deriving reads the embedded SugaredLogger pointer on
				// every call -- the access that raced the old write.
				_ = l.WithInt("seq", j)
				if j%1000 == 0 {
					l.Info(fmt.Sprintf("worker %d heartbeat %d", i, j))
				}
			}
		})
	}
	for range 25 {
		for _, level := range []string{"debug", "info", "warn", "error"} {
			assert.NoError(t, l.SetLogLevel(level))
		}
	}
	close(stop)
	wg.Wait()

	assert.NoError(t, l.SetLogLevel("info"))
}

// TestSetLogLevelRejectsEmptyString: SetLogLevel used to bypass
// ValidateLogLevel, so an empty string silently succeeded.
func TestSetLogLevelRejectsEmptyString(t *testing.T) {
	restoreLevel(t)
	l := newCapturingLogger(t, zapcore.AddSync(io.Discard))

	before := atomicLevel.Level()

	err := l.SetLogLevel("")
	if assert.Error(t, err) {
		assert.Contains(t, err.Error(), "log level is empty")
	}
	assert.Equal(t, before, atomicLevel.Level())

	err = l.SetLogLevel("invalid")
	if assert.Error(t, err) {
		assert.Contains(t, err.Error(), "invalid log level")
	}
	assert.Equal(t, before, atomicLevel.Level())
}
