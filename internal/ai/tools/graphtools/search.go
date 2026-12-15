package graphtools

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// readEnvelope carries just the result count for metric classification;
// the full shaping contract stays behind the seam.
type readEnvelope struct {
	Results []json.RawMessage `json:"results"`
}

// classifyReadResult maps a nil-error read exit onto the shared metric
// vocabulary by counting the shaped envelope's entries. A seam reply that
// cannot be decoded keeps the universal error value: the call succeeded
// but the envelope broke its contract.
func classifyReadResult(out string) metrics.ToolResult {
	var env readEnvelope
	if err := json.Unmarshal([]byte(out), &env); err != nil {
		return metrics.ToolResultError
	}
	if len(env.Results) == 0 {
		return resultNoResults
	}
	return resultResults
}

// deriveSeamContext returns a context canceled when either the tool
// caller's context or the service operation context cancels. The caller
// context alone cannot bound a read: tool calls may arrive without a
// deadline, and close cancels only the operation context at drain-grace
// expiry. release stops the tie and releases the derived context; run it
// exactly once when the seam call ends.
func deriveSeamContext(callerCtx, opCtx context.Context) (context.Context, func()) {
	derived, cancel := context.WithCancel(callerCtx)
	stop := context.AfterFunc(opCtx, cancel)
	return derived, func() {
		stop()
		cancel()
	}
}

// SearchNodesTool searches entity nodes behind the read seam.
type SearchNodesTool struct {
	lifecycle ToolLifecycle
	searcher  NodeSearcher
	limits    config.GraphMemoryToolLimitsConfig
}

// NewSearchNodesTool binds the drain-admission lifecycle, the read seam,
// and the effective input caps.
func NewSearchNodesTool(lifecycle ToolLifecycle, searcher NodeSearcher, limits config.GraphMemoryToolLimitsConfig) *SearchNodesTool {
	return &SearchNodesTool{lifecycle: lifecycle, searcher: searcher, limits: limits}
}

func (t *SearchNodesTool) Name() string        { return ToolNameSearchNodes }
func (t *SearchNodesTool) Description() string { return searchNodesDescription }

func (t *SearchNodesTool) GetOpenAISchema() llms.Tool { return searchNodesDeclaration() }

// ValidateParameters always succeeds: strict validation lives in Call.
func (t *SearchNodesTool) ValidateParameters(_ map[string]any) error { return nil }

func (t *SearchNodesTool) HasRequestScopedState() bool { return false }

// Call guards the scope, validates the query, joins the service drain
// set, then delegates to the read seam with the trusted group and a
// context derived from both the caller context and the service operation
// context, so a blocked read ends at drain-grace expiry even when the
// caller carries no deadline. Everything behind the seam (recipe clone,
// envelope, budget) is the shaping layer's.
func (t *SearchNodesTool) Call(ctx context.Context, input string) (string, error) {
	started := time.Now()
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
		metrics.GraphMemoryOperationDuration.WithLabelValues(t.Name(), string(callResult)).Observe(time.Since(started).Seconds())
	}()

	scope, err := requireMainScope(ctx, t.Name())
	if err != nil {
		logToolFailure(ctx, t.Name(), err)
		return "", err
	}
	args, reason := parseSearchArgs(input, t.limits)
	if reason != "" {
		callErr := fmt.Errorf("search_nodes failed argument validation: %s", reason)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	if err := t.lifecycle.BeginCall(); err != nil {
		callErr := fmt.Errorf("search_nodes did not run: the memory service refused the call (%s); retry after the service restarts", err.Error())
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	defer t.lifecycle.EndCall()
	// Tie the caller context to the service operation context so a blocked
	// seam call ends at drain-grace expiry even when the caller context
	// carries no deadline.
	seamCtx, releaseSeam := deriveSeamContext(ctx, t.lifecycle.OpContext())
	defer releaseSeam()
	result, err := t.searcher.SearchNodes(seamCtx, scope.group, args.query)
	if err != nil {
		// Seam text carries engine/driver output of unbounded length and
		// unknown byte validity, so the detail is bounded through the
		// shared sanitizer before it reaches the model; operation name
		// and guidance stay outside the sanitized span.
		callErr := fmt.Errorf("search_nodes failed: %s. If the message names a transient condition, retry shortly; otherwise report it to the user", memory.SanitizeErrorText(err.Error()))
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	callResult = classifyReadResult(result)
	return result, nil
}

// SearchMemoryFactsTool searches relationship facts behind the read seam.
type SearchMemoryFactsTool struct {
	lifecycle ToolLifecycle
	searcher  FactSearcher
	limits    config.GraphMemoryToolLimitsConfig
}

// NewSearchMemoryFactsTool binds the drain-admission lifecycle, the read
// seam, and the effective input caps.
func NewSearchMemoryFactsTool(lifecycle ToolLifecycle, searcher FactSearcher, limits config.GraphMemoryToolLimitsConfig) *SearchMemoryFactsTool {
	return &SearchMemoryFactsTool{lifecycle: lifecycle, searcher: searcher, limits: limits}
}

func (t *SearchMemoryFactsTool) Name() string        { return ToolNameSearchMemoryFacts }
func (t *SearchMemoryFactsTool) Description() string { return searchMemoryFactsDescription }

func (t *SearchMemoryFactsTool) GetOpenAISchema() llms.Tool { return searchMemoryFactsDeclaration() }

// ValidateParameters always succeeds: strict validation lives in Call.
func (t *SearchMemoryFactsTool) ValidateParameters(_ map[string]any) error { return nil }

func (t *SearchMemoryFactsTool) HasRequestScopedState() bool { return false }

// Call mirrors SearchNodesTool.Call against the fact seam, including the
// derived seam context.
func (t *SearchMemoryFactsTool) Call(ctx context.Context, input string) (string, error) {
	started := time.Now()
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
		metrics.GraphMemoryOperationDuration.WithLabelValues(t.Name(), string(callResult)).Observe(time.Since(started).Seconds())
	}()

	scope, err := requireMainScope(ctx, t.Name())
	if err != nil {
		logToolFailure(ctx, t.Name(), err)
		return "", err
	}
	args, reason := parseFactSearchArgs(input, t.limits)
	if reason != "" {
		callErr := fmt.Errorf("search_memory_facts failed argument validation: %s", reason)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	if err := t.lifecycle.BeginCall(); err != nil {
		callErr := fmt.Errorf("search_memory_facts did not run: the memory service refused the call (%s); retry after the service restarts", err.Error())
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	defer t.lifecycle.EndCall()
	// Tie the caller context to the service operation context so a blocked
	// seam call ends at drain-grace expiry even when the caller context
	// carries no deadline.
	seamCtx, releaseSeam := deriveSeamContext(ctx, t.lifecycle.OpContext())
	defer releaseSeam()
	result, err := t.searcher.SearchMemoryFacts(seamCtx, scope.group, args.query, &args.temporal)
	if err != nil {
		callErr := fmt.Errorf("search_memory_facts failed: %s. If the message names a transient condition, retry shortly; otherwise report it to the user", memory.SanitizeErrorText(err.Error()))
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	callResult = classifyReadResult(result)
	return result, nil
}

// GetEpisodesTool lists stored episodes behind the read seam.
type GetEpisodesTool struct {
	lifecycle ToolLifecycle
	lister    EpisodeLister
	limits    config.GraphMemoryToolLimitsConfig
}

// NewGetEpisodesTool binds the drain-admission lifecycle, the read seam,
// and the effective input caps.
func NewGetEpisodesTool(lifecycle ToolLifecycle, lister EpisodeLister, limits config.GraphMemoryToolLimitsConfig) *GetEpisodesTool {
	return &GetEpisodesTool{lifecycle: lifecycle, lister: lister, limits: limits}
}

func (t *GetEpisodesTool) Name() string        { return ToolNameGetEpisodes }
func (t *GetEpisodesTool) Description() string { return getEpisodesDescription }

func (t *GetEpisodesTool) GetOpenAISchema() llms.Tool { return getEpisodesDeclaration() }

// ValidateParameters always succeeds: strict validation lives in Call.
func (t *GetEpisodesTool) ValidateParameters(_ map[string]any) error { return nil }

func (t *GetEpisodesTool) HasRequestScopedState() bool { return false }

// Call mirrors the search tools with the raw episode limit: nil means
// absent and present values cross the seam unclamped, because the
// shaper's default, hard cap, and truncation report all depend on the
// raw request. The seam context is derived like the search tools'.
func (t *GetEpisodesTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	scope, err := requireMainScope(ctx, t.Name())
	if err != nil {
		logToolFailure(ctx, t.Name(), err)
		return "", err
	}
	args, reason := parseEpisodesArgs(input, t.limits)
	if reason != "" {
		callErr := fmt.Errorf("get_episodes failed argument validation: %s", reason)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	if err := t.lifecycle.BeginCall(); err != nil {
		callErr := fmt.Errorf("get_episodes did not run: the memory service refused the call (%s); retry after the service restarts", err.Error())
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	defer t.lifecycle.EndCall()
	// Tie the caller context to the service operation context so a blocked
	// seam call ends at drain-grace expiry even when the caller context
	// carries no deadline.
	seamCtx, releaseSeam := deriveSeamContext(ctx, t.lifecycle.OpContext())
	defer releaseSeam()
	result, err := t.lister.ListEpisodes(seamCtx, scope.group, args.limit, &args.window)
	if err != nil {
		callErr := fmt.Errorf("get_episodes failed: %s. If the message names a transient condition, retry shortly; otherwise report it to the user", memory.SanitizeErrorText(err.Error()))
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	callResult = classifyReadResult(result)
	return result, nil
}
