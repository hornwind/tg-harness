package toolsearch

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Result vocabulary of call_tool for the tool_calls_total metric: one
// constant per dispatch outcome family. Outer dispatch success is never
// labeled as operation success; a decoded MCP result carrying isError=true
// records its own distinct value.
const (
	resultCallSuccess           metrics.ToolResult = "success"
	resultCallInvalidArguments  metrics.ToolResult = "invalid_arguments"
	resultCallArgumentsJSON     metrics.ToolResult = "invalid_arguments_json"
	resultCallToolNotFound      metrics.ToolResult = "tool_not_found"
	resultCallExcludedOnSurface metrics.ToolResult = "excluded_on_surface"
	resultCallNotDeferred       metrics.ToolResult = "tool_not_deferred"
	resultCallExecutionFailed   metrics.ToolResult = "execution_failed"
	resultCallMCPToolError      metrics.ToolResult = "mcp_tool_error"
	resultCallInternalError     metrics.ToolResult = "internal_error"
)

// Failure codes of the call_tool result envelope.
const (
	callErrorCodeInvalidArguments = "INVALID_CALL_ARGUMENTS"
	callErrorCodeToolNotFound     = "TOOL_NOT_FOUND"
	callErrorCodeExcluded         = "EXCLUDED_ON_SURFACE"
	callErrorCodeNotDeferred      = "TOOL_NOT_DEFERRED"
	callErrorCodeInvalidJSON      = "INVALID_ARGUMENTS_JSON"
	callErrorCodeExecutionFailed  = "EXECUTION_FAILED"
	callErrorCodeInternal         = "INTERNAL_ERROR"
)

// callSuccessEnvelope is the stable success envelope of call_tool. ok=true
// means dispatch returned normally; the embedded result may still describe
// a tool failure (an MCP result with isError=true is one).
type callSuccessEnvelope struct {
	OK     bool   `json:"ok"`
	Tool   string `json:"tool"`
	Result any    `json:"result"`
}

// callFailEnvelope is the stable failure envelope: the exact requested
// name when the input yielded one, or empty when it did not.
type callFailEnvelope struct {
	OK    bool         `json:"ok"`
	Tool  string       `json:"tool"`
	Error callFailBody `json:"error"`
}

// callFailBody carries the machine-readable code and an actionable,
// self-contained reason.
type callFailBody struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// nameResolver is the registry-resolution seam: it reports whether the
// exact name is registered, keeping the live registry out of this package.
type nameResolver interface {
	Resolve(name string) bool
}

// CallTool is the call_tool bridge: after the target boundary checks pass,
// it dispatches exactly one call to a deferred tool through the injected
// executor. It adds no timeout, no retry, and no context mutation.
type CallTool struct {
	set    *DeferredSet
	exec   lightweight.ToolExecutor // mirror of ProcessToolCall
	exists nameResolver
}

// NewCallTool binds the bridge to one FINAL deferred set, the dispatch
// executor, and the registry-resolution seam.
func NewCallTool(set *DeferredSet, exec lightweight.ToolExecutor, exists nameResolver) *CallTool {
	return &CallTool{set: set, exec: exec, exists: exists}
}

func (c *CallTool) Name() string        { return "call_tool" }
func (c *CallTool) Description() string { return callToolDescription }

func (c *CallTool) GetOpenAISchema() llms.Tool { return CallToolDeclaration() }

// Call always returns a JSON envelope string. The Go error is reserved for
// failures so deep that even the failure envelope could not be produced;
// every documented failure comes back as an ok:false result.
func (c *CallTool) Call(ctx context.Context, input string) (string, error) {
	start := time.Now()
	log := logging.GetLogger().
		WithString("component", "toolsearch").
		WithString("tool", c.Name())
	callResult := resultCallInternalError
	defer func() {
		metrics.RecordToolCall(chatIDFromContext(ctx), c.Name(), callResult)
	}()

	args, reason := parseCallArgs(input)
	if reason != "" {
		callResult = resultCallInvalidArguments
		return c.reject(log, args.nameHint, callResult, callErrorCodeInvalidArguments, reason, start)
	}
	target := args.name

	// Boundary precedence: registry resolution, caller exclusions, then
	// FINAL membership. Every rejection happens before any dispatch, so no
	// guarded native route or delegate side effect can be reached through
	// the bridge.
	if !c.exists.Resolve(target) {
		callResult = resultCallToolNotFound
		return c.reject(log, target, callResult, callErrorCodeToolNotFound, fmt.Sprintf(
			"tool %q is not a registered tool name; use search_tools to find a valid eligible name and pass its exact registry name", target), start)
	}

	// A missing scope marker is the permissive main-surface fallback.
	scope, ok := requeststate.ToolScopeFromContext(ctx)
	if !ok {
		scope = requeststate.ScopeMain
		// Debug-only visibility: a missing marker usually means a spawn path
		// did not bind the scope; the fallback itself stays permissive.
		log.WithString("scope", "main").
			Debug("no tool-scope marker on the context; falling back to the main surface")
	}
	if excludedOnSurface(c.set, target, scope) || excludedByParent(ctx, c.set, target) {
		callResult = resultCallExcludedOnSurface
		return c.reject(log, target, callResult, callErrorCodeExcluded, fmt.Sprintf(
			"tool %q is not available on this execution surface; do not retry it through another bridge or surface", target), start)
	}

	if !c.set.IsDeferred(target) {
		callResult = resultCallNotDeferred
		return c.reject(log, target, callResult, callErrorCodeNotDeferred, fmt.Sprintf(
			"tool %q is eager or protected and cannot be called through this bridge; use its native declaration directly instead of searching for it", target), start)
	}

	if reason = validateArgumentsJSON(args.argumentsJSON); reason != "" {
		callResult = resultCallArgumentsJSON
		return c.reject(log, target, callResult, callErrorCodeInvalidJSON, reason, start)
	}

	// The caller's context travels unchanged: cancellation, actor, request
	// and chat IDs, and any deadline stay exactly as the caller set them.
	tc := llms.ToolCall{
		ID:           fmt.Sprintf("call_tool_%d", time.Now().UnixNano()),
		Type:         "function",
		FunctionCall: &llms.FunctionCall{Name: target, Arguments: args.argumentsJSON},
	}
	result, err := c.exec.ProcessToolCall(ctx, tc)
	if err != nil {
		// The underlying text is reported verbatim; the envelope injects no
		// retry guidance, because a timeout can follow a completed write.
		callResult = resultCallExecutionFailed
		log.WithString("target", target).
			WithString("result", string(callResult)).
			WithString("code", callErrorCodeExecutionFailed).
			WithError(err).
			WithInt64("duration_ms", time.Since(start).Milliseconds()).
			Warn("call_tool dispatch returned an error")
		return c.failEnvelope(target, callErrorCodeExecutionFailed, err.Error())
	}

	payload, err := json.Marshal(callSuccessEnvelope{OK: true, Tool: target, Result: result})
	if err != nil {
		callResult = resultCallInternalError
		log.WithString("target", target).
			WithString("result", string(callResult)).
			WithString("code", callErrorCodeInternal).
			WithError(err).
			WithInt64("duration_ms", time.Since(start).Milliseconds()).
			Error("call_tool could not serialize the dispatch result")
		return c.failEnvelope(target, callErrorCodeInternal, fmt.Sprintf(
			"call_tool could not serialize the result of tool %q (%s). The dispatch may have taken effect: inspect available outcome evidence before deciding whether to repeat it", target, err))
	}

	callResult = resultCallSuccess
	if mcpResultIsError(result) {
		callResult = resultCallMCPToolError
	}
	log.WithString("target", target).
		WithString("result", string(callResult)).
		WithInt64("duration_ms", time.Since(start).Milliseconds()).
		Info("call_tool dispatch returned")
	return string(payload), nil
}

// reject logs one pre-dispatch rejection and returns its envelope.
func (c *CallTool) reject(log *logging.Logger, target string, result metrics.ToolResult, code, message string, start time.Time) (string, error) {
	log.WithString("target", target).
		WithString("result", string(result)).
		WithString("code", code).
		WithString("reason", message).
		WithInt64("duration_ms", time.Since(start).Milliseconds()).
		Warn("call_tool rejected before dispatch")
	return c.failEnvelope(target, code, message)
}

// failEnvelope serializes the failure envelope; an error here means the
// fixed envelope itself is broken, which no caller can recover from.
func (c *CallTool) failEnvelope(name, code, message string) (string, error) {
	payload, err := json.Marshal(callFailEnvelope{
		OK:    false,
		Tool:  name,
		Error: callFailBody{Code: code, Message: message},
	})
	if err != nil {
		return "", fmt.Errorf(
			"call_tool could not serialize its own %s failure envelope (%s): this is a toolsearch bug, not an arguments problem; report it to the operator",
			code, err)
	}
	return string(payload), nil
}

// callArgs is the validated outer input of one call_tool call. nameHint
// carries a best-effort requested name for failure envelopes when other
// fields fail validation; it is empty when no string name was recoverable.
type callArgs struct {
	name          string
	argumentsJSON string
	nameHint      string
}

// parseCallArgs strictly decodes the tool input: exactly one JSON object,
// no unknown fields, and explicit null invalid for every field. The second
// return value is the rejection reason, empty when the input is valid.
func parseCallArgs(input string) (callArgs, string) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal([]byte(input), &raw); err != nil {
		return callArgs{}, "the input must be exactly one valid JSON object; it is malformed or contains trailing JSON"
	}
	args := callArgs{nameHint: rawNameHint(raw)}

	for key := range raw {
		switch key {
		case "name", "arguments_json":
		default:
			return args, fmt.Sprintf("unknown argument %q; allowed arguments are name and arguments_json", key)
		}
	}

	rawName, ok := raw["name"]
	if !ok {
		return args, "name is required: pass the exact registry name returned by search_tools"
	}
	if isJSONNull(rawName) {
		return args, "name must be a nonempty string, not null"
	}
	if err := json.Unmarshal(rawName, &args.name); err != nil {
		return args, "name must be a nonempty string holding the exact registry name"
	}
	if args.name == "" {
		return args, "name must not be empty: pass the exact registry name returned by search_tools"
	}

	rawJSON, ok := raw["arguments_json"]
	if !ok {
		return args, "arguments_json is required: pass one JSON object, or {} for no arguments"
	}
	if isJSONNull(rawJSON) {
		return args, "arguments_json must be a string containing one JSON object, not null"
	}
	if err := json.Unmarshal(rawJSON, &args.argumentsJSON); err != nil {
		return args, "arguments_json must be a string containing one JSON object"
	}
	return args, ""
}

// rawNameHint extracts the requested name for failure envelopes whenever
// it decoded as a string, even when other fields failed validation.
func rawNameHint(raw map[string]json.RawMessage) string {
	var name string
	if err := json.Unmarshal(raw["name"], &name); err != nil {
		return ""
	}
	return name
}

// validateArgumentsJSON checks that the string holds exactly one JSON
// object: leading and trailing whitespace are fine, quoted values with
// braces or newlines are fine. The second return value is the rejection
// reason with the observed shape or syntax position, empty when valid.
func validateArgumentsJSON(s string) string {
	if strings.TrimSpace(s) == "" {
		return "arguments_json is empty: pass exactly one JSON object, or {} for no arguments"
	}
	dec := json.NewDecoder(strings.NewReader(s))
	var value any
	if err := dec.Decode(&value); err != nil {
		if syn, ok := errors.AsType[*json.SyntaxError](err); ok {
			return fmt.Sprintf("arguments_json is not valid JSON: %s (byte offset %d); correct the syntax and pass exactly one JSON object", syn.Error(), syn.Offset)
		}
		return fmt.Sprintf("arguments_json is not valid JSON (%s); correct the syntax and pass exactly one JSON object", err)
	}
	if _, ok := value.(map[string]any); !ok {
		return fmt.Sprintf("arguments_json must contain exactly one JSON object, got %s; wrap the value in an object or use {}", describeJSONValue(value))
	}
	var extra any
	if err := dec.Decode(&extra); !errors.Is(err, io.EOF) {
		return "arguments_json must contain exactly one JSON object; additional JSON content follows the object"
	}
	return ""
}

// describeJSONValue names the observed top-level JSON kind for rejection
// messages; it never sees a map, the accepted shape.
func describeJSONValue(value any) string {
	switch value.(type) {
	case nil:
		return "null"
	case []any:
		return "an array"
	case string:
		return "a string value"
	case float64:
		return "a number"
	case bool:
		return "a boolean"
	default:
		return "an unrecognized value"
	}
}

// excludedOnSurface reports whether the scope's exclusion list contains
// the name. The check deliberately runs before FINAL membership: a name
// that is both excluded and eager reports the exclusion, which is what
// keeps guarded native routes from being reached through the bridge.
func excludedOnSurface(set *DeferredSet, name string, scope requeststate.ToolScope) bool {
	var orchExcl []string
	if set != nil {
		orchExcl = set.orchExcl
	}
	return slices.Contains(ScopeExclusions(scope, orchExcl), name)
}

// mcpResultIsError reports whether a decoded dispatch result observably
// carries the MCP isError=true marker. Only a boolean true on a decoded
// map counts; strings and any other shape never do, and outer dispatch
// success is never treated as operation success.
func mcpResultIsError(result any) bool {
	obj, ok := result.(map[string]any)
	if !ok {
		return false
	}
	flag, ok := obj["isError"].(bool)
	return ok && flag
}
