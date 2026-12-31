package toolsearch

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Result vocabulary of search_tools for the tool_calls_total metric.
const (
	resultSearchSuccess          metrics.ToolResult = "success"
	resultSearchInvalidArguments metrics.ToolResult = "invalid_arguments"
	resultSearchInternalError    metrics.ToolResult = "internal_error"
)

// Failure codes of the search_tools result envelope.
const (
	searchErrorCodeInvalidArguments = "INVALID_SEARCH_ARGUMENTS"
	searchErrorCodeInternal         = "INTERNAL_ERROR"
)

// Input-handling constants: the hard per-call limit cap and the two detail
// modes.
const (
	maxSearchLimitInput = 10
	detailModeSummary   = "summary"
	detailModeSchema    = "schema"
)

// searchFailEnvelope is the stable failure envelope of search_tools.
type searchFailEnvelope struct {
	OK    bool           `json:"ok"`
	Error searchFailBody `json:"error"`
}

// searchFailBody carries the machine-readable code and an actionable,
// self-contained reason.
type searchFailBody struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// SearchTool is the search_tools disclosure tool. It ranks the caller's
// eligible deferred tools for a query and returns them inside the fixed
// success envelope, never exceeding the configured serialized-result byte
// budget.
type SearchTool struct {
	set      *DeferredSet
	searcher Searcher
	limit    int // effective configured default result count (1-10)
	budget   int // effective search_result_budget_bytes
}

// NewSearchTool binds the tool to one FINAL deferred set, a ranking engine,
// the effective configured limit, and the effective result budget computed
// by Finalize and carried on the set. There is deliberately no zero-value
// fallback for the budget: a construction site that passes an unset budget
// must fail loudly, not silently substitute a default.
func NewSearchTool(set *DeferredSet, searcher Searcher, cfg config.ToolSearchConfig, resultBudget int) *SearchTool {
	if searcher == nil {
		searcher = NewLexicalSearcher()
	}
	return &SearchTool{
		set:      set,
		searcher: searcher,
		limit:    cfg.GetSearchLimit(),
		budget:   resultBudget,
	}
}

func (s *SearchTool) Name() string        { return "search_tools" }
func (s *SearchTool) Description() string { return searchToolsDescription }

func (s *SearchTool) GetOpenAISchema() llms.Tool { return SearchToolsDeclaration() }

// Call always returns a JSON envelope string. The Go error is reserved for
// failures so deep that even the failure envelope could not be produced;
// ordinary input problems come back as an ok:false result.
func (s *SearchTool) Call(ctx context.Context, input string) (string, error) {
	start := time.Now()
	log := logging.GetLogger().
		WithString("component", "toolsearch").
		WithString("tool", s.Name())
	callResult := resultSearchInternalError
	defer func() {
		metrics.RecordToolCall(chatIDFromContext(ctx), s.Name(), callResult)
	}()

	args, reason := parseSearchArgs(input, s.limit)
	if reason != "" {
		callResult = resultSearchInvalidArguments
		log.WithString("result", string(callResult)).
			WithString("code", searchErrorCodeInvalidArguments).
			WithString("reason", reason).
			WithInt64("duration_ms", time.Since(start).Milliseconds()).
			Warn("search_tools rejected invalid arguments")
		return s.failEnvelope(searchErrorCodeInvalidArguments, reason)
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

	docs := s.eligibleDocs(ctx, scope)
	matched := s.searcher.Search(args.query, docs, len(docs))
	total := int64(len(matched))
	prefix := matched
	if len(prefix) > args.limit {
		prefix = prefix[:args.limit]
	}

	entries := make([]any, 0, len(prefix))
	for _, name := range prefix {
		entry, err := s.buildEntry(name, args.detail)
		if err != nil {
			callResult = resultSearchInternalError
			return s.internalEnvelope(log, err, start)
		}
		entries = append(entries, entry)
	}

	// Grow the result one ranked entry at a time and stop before the entry
	// that would push the final envelope over the byte budget: an
	// over-budget entry is never skipped past to pack a smaller one. Each
	// entry serializes at most once per query: the stop decision reads the
	// marshaled entry bytes plus the envelope framing arithmetic instead of
	// re-marshaling the whole prefix per candidate.
	raws := make([]json.RawMessage, len(entries))
	kept := 0
	entryBytes := 0
	for kept < len(entries) {
		raw, err := json.Marshal(entries[kept])
		if err != nil {
			callResult = resultSearchInternalError
			return s.internalEnvelope(log, err, start)
		}
		raws[kept] = raw
		entryBytes += len(raw)
		if searchEnvelopeLen(entryBytes, kept+1, total) > s.budget {
			break
		}
		kept++
	}
	if total > 0 && kept == 0 {
		// Matches exist but none were kept: every entry alone exceeded the
		// budget. The startup eligibility checks make this unreachable for a
		// correctly wired effective budget, so reaching it means a manual or
		// inconsistent construction - answer with an internal error rather
		// than a misleading empty success envelope, whatever the empty
		// envelope's own size.
		log.WithInt("budget", s.budget).WithInt64("total", total).
			Warn("search matched tools but no entry fits the result budget; returning an internal error")
		callResult = resultSearchInternalError
		return s.internalEnvelope(log, fmt.Errorf("no matching entry fits the result budget"), start)
	}
	// The final envelope is framed once from the marshaled entry bytes, so
	// the emitted bytes cannot drift from the framing authority.
	emitted := make([]any, kept)
	for i := range kept {
		emitted[i] = raws[i]
	}
	result, err := marshalSearchEnvelope(emitted, total)
	if err != nil {
		callResult = resultSearchInternalError
		return s.internalEnvelope(log, err, start)
	}

	callResult = resultSearchSuccess
	log.WithString("result", string(callResult)).
		WithString("mode", args.detail).
		WithInt("returned", kept).
		WithInt64("omitted", total-int64(kept)).
		WithInt64("duration_ms", time.Since(start).Milliseconds()).
		Info("search_tools call completed")
	return string(result), nil
}

// eligibleDocs builds the searchable corpus for one scope: an owned snapshot
// copy per eligible name, never a live registry read.
func (s *SearchTool) eligibleDocs(ctx context.Context, scope requeststate.ToolScope) []ToolDoc {
	if s.set == nil {
		return nil
	}
	eligible := s.set.Eligible(scope)
	docs := make([]ToolDoc, 0, len(eligible))
	for _, name := range eligible {
		if excludedByParent(ctx, s.set, name) {
			continue
		}
		meta, ok := s.set.SnapshotDoc(name)
		if !ok {
			continue
		}
		docs = append(docs, NewToolDoc(name, meta.Description, meta.Parameters))
	}
	return docs
}

// buildEntry renders one ranked name in the requested detail mode, reading
// only owned snapshot copies.
func (s *SearchTool) buildEntry(name, detail string) (any, error) {
	meta, ok := s.set.SnapshotDoc(name)
	if !ok {
		return nil, fmt.Errorf("the deferred set carries no snapshot metadata for eligible tool %q", name)
	}
	if detail == detailModeSchema {
		return detailEntry{Name: name, Description: meta.Description, Parameters: meta.Parameters}, nil
	}
	return summaryEntry{Name: name, Description: s.set.Summary(name), Required: topLevelRequired(meta.Parameters)}, nil
}

// internalEnvelope logs an unexpected failure and answers with the
// recoverable INTERNAL_ERROR result envelope.
func (s *SearchTool) internalEnvelope(log *logging.Logger, err error, start time.Time) (string, error) {
	log.WithString("code", searchErrorCodeInternal).
		WithError(err).
		WithInt64("duration_ms", time.Since(start).Milliseconds()).
		Error("search_tools failed internally")
	return s.failEnvelope(searchErrorCodeInternal, fmt.Sprintf(
		"search_tools could not serialize the search results (%s). Retry with summary detail, or query one exact tool name with detail=schema and limit=1",
		err))
}

// failEnvelope serializes the failure envelope; an error here means the
// fixed envelope itself is broken, which no caller can recover from.
func (s *SearchTool) failEnvelope(code, message string) (string, error) {
	payload, err := json.Marshal(searchFailEnvelope{
		OK:    false,
		Error: searchFailBody{Code: code, Message: message},
	})
	if err != nil {
		return "", fmt.Errorf(
			"search_tools could not serialize its own %s failure envelope (%s): this is a search tool bug, not an arguments problem; report it to the operator",
			code, err)
	}
	return string(payload), nil
}

// searchArgs is the validated input of one search_tools call.
type searchArgs struct {
	query  string
	limit  int
	detail string
}

// parseSearchArgs strictly decodes the tool input: exactly one JSON object,
// no unknown fields, and explicit null invalid for every field. The second
// return value is the rejection reason, empty when the input is valid.
func parseSearchArgs(input string, defaultLimit int) (searchArgs, string) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal([]byte(input), &raw); err != nil {
		return searchArgs{}, "arguments must be exactly one valid JSON object; the input is malformed or contains trailing JSON"
	}
	for key := range raw {
		switch key {
		case "query", "limit", "detail":
		default:
			return searchArgs{}, fmt.Sprintf("unknown argument %q; allowed arguments are query, limit, and detail", key)
		}
	}

	args := searchArgs{limit: defaultLimit, detail: detailModeSummary}

	rawQuery, ok := raw["query"]
	if !ok {
		return searchArgs{}, "query is required: pass a nonblank action or tool-name string"
	}
	if isJSONNull(rawQuery) {
		return searchArgs{}, "query must be a nonblank string, not null"
	}
	if err := json.Unmarshal(rawQuery, &args.query); err != nil {
		return searchArgs{}, "query must be a nonblank string"
	}
	if strings.TrimSpace(args.query) == "" {
		return searchArgs{}, "query must not be blank: pass an action or tool-name keyword"
	}

	if rawLimit, ok := raw["limit"]; ok {
		if isJSONNull(rawLimit) {
			return searchArgs{}, "limit must be a positive integer, not null; values above 10 are capped at 10"
		}
		var limit int64
		if err := json.Unmarshal(rawLimit, &limit); err != nil || limit <= 0 {
			return searchArgs{}, "limit must be a positive integer; values above 10 are capped at 10"
		}
		if limit > maxSearchLimitInput {
			limit = maxSearchLimitInput
		}
		args.limit = int(limit)
	}

	if rawDetail, ok := raw["detail"]; ok {
		if isJSONNull(rawDetail) {
			return searchArgs{}, fmt.Sprintf("detail must be %q or %q, not null", detailModeSummary, detailModeSchema)
		}
		if err := json.Unmarshal(rawDetail, &args.detail); err != nil {
			return searchArgs{}, fmt.Sprintf("detail must be %q or %q", detailModeSummary, detailModeSchema)
		}
		if args.detail != detailModeSummary && args.detail != detailModeSchema {
			return searchArgs{}, fmt.Sprintf("detail must be %q or %q, got %q", detailModeSummary, detailModeSchema, args.detail)
		}
	}

	return args, ""
}

// isJSONNull reports whether one raw field value is an explicit JSON null;
// absence and null are different inputs.
func isJSONNull(raw json.RawMessage) bool {
	return strings.TrimSpace(string(raw)) == "null"
}

// msgLenOmitted and msgLenNoMatch are the marshaled byte lengths of the
// fixed envelope messages; the empty message is always the two quote
// bytes of "". Derived from the same constants marshalSearchEnvelope
// serves; marshaling a plain string cannot fail.
var (
	msgLenOmitted = searchMessageLen(searchMsgOmitted)
	msgLenNoMatch = searchMessageLen(searchMsgNoMatch)
)

func searchMessageLen(message string) int {
	data, err := json.Marshal(message)
	if err != nil {
		panic(fmt.Sprintf("toolsearch: cannot marshal the fixed search envelope message: %s", err))
	}
	return len(data)
}

// searchEnvelopeLen reports the exact byte length marshalSearchEnvelope
// produces for the first kept entries given their accumulated marshaled
// byte count. It lets the packing loop make the stop decision without
// re-marshaling the prefix: the pieces mirror the fixed envelope framing
// (scaffolding, commas, boolean literal, omitted-count digits, message
// variant) and the equivalence oracle pins the agreement.
func searchEnvelopeLen(entryBytes, kept int, total int64) int {
	length := len(`{"ok":true,"tools":[`) + len(`],"has_more":`) +
		len(`,"omitted_count":`) + len(`,"message":`) + len(`}`)
	length += entryBytes
	if kept > 0 {
		length += kept - 1 // commas between adjacent entries
	}
	if int64(kept) < total {
		length += len("true")
	} else {
		length += len("false")
	}
	length += len(strconv.FormatInt(total-int64(kept), 10))
	switch {
	case total == 0:
		length += msgLenNoMatch
	case int64(kept) < total:
		length += msgLenOmitted
	default:
		length += len(`""`)
	}
	return length
}

// marshalSearchEnvelope serializes the success envelope for the first
// len(tools) ranked entries of total matches: complete matches carry an
// empty message, omissions carry the exact recovery hint, and an empty
// match set carries the fixed no-match hint.
func marshalSearchEnvelope(tools []any, total int64) ([]byte, error) {
	returned := int64(len(tools))
	message := ""
	switch {
	case total == 0:
		message = searchMsgNoMatch
	case returned < total:
		message = searchMsgOmitted
	}
	return json.Marshal(searchResultEnvelope{
		OK:           true,
		Tools:        tools,
		HasMore:      returned < total,
		OmittedCount: total - returned,
		Message:      message,
	})
}

// chatIDFromContext resolves the metrics chat label; an unresolved chat is
// the reserved 0 that RecordToolCall labels "unknown".
func chatIDFromContext(ctx context.Context) int64 {
	chatID, _ := requeststate.GetChatIDFromContext(ctx)
	return chatID
}
