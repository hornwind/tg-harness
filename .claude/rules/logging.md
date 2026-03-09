# Logging Package Usage

Package: `pkg/logging`

## Quick Reference

```go
import "github.com/hornwind/tg-harness/pkg/logging"

// Simple message
logging.GetLogger().Info("message")

// With inline key-value pairs (PREFERRED for one-off logs)
logging.GetLogger().Warn("something failed",
    "error", err,
    "field", value,
)

// With chained typed fields (for reusable logger with context)
logger := logging.GetLogger().WithString("component", "aletheia")
logger.Info("message", "extraField", value)
```

## Patterns

| Use Case | Pattern |
|----------|---------|
| Simple log | `logging.GetLogger().Info("msg")` |
| With error | `logging.GetLogger().Error("msg", "error", err)` |
| With fields | `logging.GetLogger().Info("msg", "key", value, "key2", value2)` |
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

1. **Use inline key-value pairs** for one-off logs: `Info("msg", "key", val)`
2. **Use chained methods** when building a logger with persistent context
3. **Never use `fmt.Sprintf`** in log messages - pass values as fields
4. **Error field** is always named `"error"`: `Warn("msg", "error", err)`