# Context Compaction Tool - Usage Guide

## Import Cycle Fix

The context compaction tool now uses the **Interface Dependency Injection Pattern** to break the import cycle between `msghandler` and `tools` packages.

## Architecture

**Before (Import Cycle):**
```
msghandler → tools → contextcompaction → msghandler (CYCLE!)
```

**After (Dependency Injection):**
```
msghandler → tools → contextcompaction ✓ (no cycle)
msghandler → tools.RegisterContextCompactionTool(msghandler) (runtime registration)
```

## Interface Definition

The `ContextCompacter` interface is defined in `internal/ai/tools/contextcompaction/interface.go`:

```go
type ContextCompacter interface {
    CompactContextWithInstructions(ctx context.Context, chatID int64, instructions string) error
}
```

## Integration Steps

### 1. MessageHandler Implements the Interface

The MessageHandler already implements this interface via its `CompactContextWithInstructions` method.

### 2. Register the Tool After Initialization

In the MessageHandler initialization or application startup, register the context compaction tool:

```go
import (
    "github.com/hornwind/tg-harness/internal/ai/tools"
)

// After MessageHandler and ToolExecutor are initialized
toolExecutor := tools.GetToolRegistry()
mh := GetMessageHandler()

// Register the context compaction tool with MessageHandler as the compacter
err := toolExecutor.RegisterContextCompactionTool(mh)
if err != nil {
    log.Fatalf("failed to register context compaction tool: %v", err)
}
```

### 3. Tool is Available for AI Calls

Once registered, the context compaction tool is available in the tool registry and can be called by AI through tool calling:

```json
{
  "name": "context_compaction",
  "arguments": {
    "instructions": "Keep recent messages and preserve technical details"
  }
}
```

## Files Modified

1. **internal/ai/tools/contextcompaction/interface.go** (NEW)
   - Defines the `ContextCompacter` interface

2. **internal/ai/tools/contextcompaction/contextcompaction.go**
   - Removed direct `msghandler` import
   - Added `compacter ContextCompacter` field
   - Constructor now accepts `ContextCompacter` parameter
   - Uses injected compacter instead of direct `msghandler` call

3. **internal/ai/tools/langchain_integration.go**
   - Removed context compaction tool from `initializeTools()`
   - Added `RegisterContextCompactionTool()` method for deferred registration

## Benefits

1. **No Import Cycle**: Packages can be compiled independently
2. **Testability**: Can inject mock `ContextCompacter` for testing
3. **Flexibility**: Any type implementing the interface can be used as compacter
4. **Clean Separation**: `contextcompaction` package doesn't depend on `msghandler`

## Testing

To test the context compaction tool with a mock:

```go
type MockCompacter struct{}

func (m *MockCompacter) CompactContextWithInstructions(ctx context.Context, chatID int64, instructions string) error {
    // Mock implementation
    return nil
}

tool := contextcompaction.NewContextCompactionTool(&MockCompacter{})
```