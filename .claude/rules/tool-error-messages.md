# LLM Tool Error Messages (CRITICAL)

All errors returned from tool `Call(ctx, input string) (string, error)` functions must be **self-contained and actionable** for the LLM — not just for the developer.

## What This Means

The LLM receives the error string and must decide what to do (retry, inform user, try alternative). Raw Go errors like `bbolt.Error` or `json.UnmarshalTypeError` are meaningless to it.

Every error message must include:

1. **What failed** — the operation and context
2. **Why it failed** — the root cause in plain language
3. **What to do** — implied or explicit (retry, ask user, skip)

## Examples

```go
// BAD — opaque, Go-internal, useless to LLM
return nil, fmt.Errorf("tool call failed: %w", err)

// BAD — partial, no actionable context
return nil, fmt.Errorf("search failed: %s", resp.Status)

// GOOD — self-contained, LLM can reason and relay to user
return nil, fmt.Errorf(
    "web search failed: DuckDuckGo returned HTTP 429 (rate limited). Retry after a few seconds or try a different query",
)

// GOOD — actionable, user-facing
return nil, fmt.Errorf(
    "failed to read file %q: file not found. Check the path and try again. Attempted: %s",
    filename, fullPath,
)
```

## Rules

1. **Never wrap errors with just `%w`** — always translate into natural language
2. **Include the operation context** — which tool call, which resource, which parameter
3. **Provide recovery guidance** — what should the LLM or user do next
4. **Apply to all `Call` implementations** in `internal/ai/tools/`
