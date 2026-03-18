# Logging Package Usage

Package: `pkg/logging`

## Quick Reference

```go
import "github.com/hornwind/tg-harness/pkg/logging"

// Simple message
logging.GetLogger().Info("message")

// With chained typed fields (ALWAYS use this pattern)
logging.GetLogger().
	WithString("component", "aletheia").
	WithError(err).
	Warn("something failed")

// Reusable logger with context
logger := logging.GetLogger().WithString("component", "aletheia")
logger.WithInt("count", 42).Info("processed items")
```

## Patterns

| Use Case | Pattern |
|----------|---------|
| Simple log | `logging.GetLogger().Info("msg")` |
| With error | `logging.GetLogger().WithError(err).Error("msg")` |
| With string field | `logging.GetLogger().WithString("key", value).Info("msg")` |
| Multiple fields | `logging.GetLogger().WithString("k1", v1).WithInt("k2", v2).Info("msg")` |
| Reusable context | `log := logging.GetLogger().WithString("component", "x")` |

## Typed Field Methods (for chained context)

```go
log.WithString(key, value string) *Logger
log.WithInt(key string, value int) *Logger
log.WithInt64(key string, value int64) *Logger
log.WithBool(key string, value bool) *Logger
log.WithError(err error) *Logger
log.WithAny(key string, value interface{}) *Logger
```

## Rules

1. **Always use chained typed methods**: `.WithString("key", val).WithInt("count", n).Warn("msg")`
2. **Never use inline key-value pairs**: `Warn("msg", "key", val)` is forbidden
3. **Never use `fmt.Sprintf`** in log messages - pass values as typed fields
4. **Error field** is added via `.WithError(err)`: `.WithError(err).Warn("msg")`