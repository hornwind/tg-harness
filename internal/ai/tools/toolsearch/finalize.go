package toolsearch

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// ToolView is the disclosure-only view of one registered tool. The tools
// package's LangChainTool interface satisfies it structurally.
type ToolView interface {
	Description() string
	GetOpenAISchema() llms.Tool
}

// RegistryView is the cycle-free mirror of the registry surface this package
// consumes: the tools package cannot be imported here (it imports this
// package), so the executor exposes these three methods instead. Lazy
// factories are resolved through GetOpenAISchemas and GetToolView.
type RegistryView interface {
	ListTools() []string
	GetOpenAISchemas() []llms.Tool
	GetToolView(name string) (ToolView, error)
}

// neverDeferrableTools is the pinned guard set: delegation and control
// tools, the fork-guarded resource-heavy tools, and the discovery pair
// itself. No override can move any of these names into the deferred set.
// The set is a superset of lightweight.SubagentExcludedTools and of the
// orchestrator exclusion list, which is what keeps main, fork, and cron
// eligible deferred sets equal; scope_test.go pins both properties.
var neverDeferrableTools = []string{
	"delegate_task",
	"TaskCreate",
	"TaskGet",
	"TaskList",
	"TaskUpdate",
	"agent",
	"orchestrator_status",
	"orchestrator_stop",
	"schedule_reminder",
	"load_skill",
	"search_tools",
	"call_tool",
	"context_compaction",
	"attach_files",
	"send_message",
	"send_sticker",
	"image_generation",
	"aletheia_solve",
	// Graph memory tools are eager by decision; they never enter the
	// deferred corpus on any scope.
	"add_memory",
	"search_nodes",
	"search_memory_facts",
	"get_episodes",
	"delete_entity_edge",
	"get_episode_entities",
	"delete_episode",
	"add_triplet",
	"delete_entity_node",
}

var neverDeferrableSet = nameSet(neverDeferrableTools)

// Fixed success-hint messages of the search envelope, defined once here:
// the envelope reserve below marshals each of them to derive the byte
// budget reserve, and the search tool reuses the same constants.
const (
	searchMsgNoMatch = "No matching deferred tools found. Use different tool-name or action keywords; do not repeat the same query."
	searchMsgOmitted = `Additional matching tools were omitted. Query an exact omitted tool name with detail="schema" and limit=1.`
)

// searchResultEnvelope is the stable success envelope of search_tools. Every
// field is always present, in this order. Tools must hold a non-nil slice
// at marshal time so an empty result serializes as [] rather than null.
type searchResultEnvelope struct {
	OK           bool   `json:"ok"`
	Tools        []any  `json:"tools"`
	HasMore      bool   `json:"has_more"`
	OmittedCount int64  `json:"omitted_count"`
	Message      string `json:"message"`
}

// summaryEntry is one summary-mode search result. Description carries the
// resolved summary; Required lists the complete top-level required names,
// lexically sorted, [] when absent.
type summaryEntry struct {
	Name        string   `json:"name"`
	Description string   `json:"description"`
	Required    []string `json:"required"`
}

// detailEntry is one schema-mode search result carrying the complete
// original description and the complete original parameter schema, never a
// summary substitution or a trimmed form.
type detailEntry struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Parameters  any    `json:"parameters"`
}

// envelopeReserve returns the fixed-envelope byte reserve R: the largest
// compact-marshaled success envelope across the fixed success hints, with
// an empty tools array, the longer boolean literal for has_more, and
// omitted_count at its maximum. It is derived from the real serializer and
// the fixed strings, not guessed padding.
var envelopeReserve = sync.OnceValue(func() int {
	longest := 0
	for _, message := range []string{searchMsgNoMatch, searchMsgOmitted, ""} {
		env := searchResultEnvelope{
			OK:           true,
			Tools:        []any{},
			HasMore:      false,
			OmittedCount: math.MaxInt64,
			Message:      message,
		}
		data, err := json.Marshal(env)
		if err != nil {
			panic(fmt.Sprintf("toolsearch: cannot marshal the fixed search envelope: %s", err))
		}
		longest = max(longest, len(data))
	}
	return longest
})

// DeferredSet is the FINAL deferred set: membership, owned metadata copies,
// resolved summaries, and the injected orchestrator exclusions. It is
// immutable after Finalize returns and drives schema removal, catalog,
// corpus, and bridge membership identically.
type DeferredSet struct {
	final     map[string]struct{}
	snapshot  *Snapshot
	summaries ResolvedSummaries
	orchExcl  []string

	// Effective budgets after the restore rules: a result budget at or
	// below the envelope reserve was replaced by the default, and the
	// schema budget getter already restores nonpositive values. Set once
	// by Finalize before the set is published; startup sizing and
	// query-time packing must read these, never the raw config.
	resultBudget int
	schemaBudget int
}

// EffectiveResultBudget returns the result budget Finalize computed for
// this set, with the at-or-below-reserve restore already applied. The
// search tool copies this value at construction; later config changes do
// not affect a constructed tool.
func (d *DeferredSet) EffectiveResultBudget() int {
	if d == nil {
		return 0
	}
	return d.resultBudget
}

// IsDeferred reports FINAL membership.
func (d *DeferredSet) IsDeferred(name string) bool {
	if d == nil {
		return false
	}
	_, ok := d.final[name]
	return ok
}

// IsEligible reports whether name is in FINAL minus the scope's exclusions.
// A missing scope marker is the caller's cue to pass ScopeMain, which has no
// exclusions.
func (d *DeferredSet) IsEligible(name string, scope requeststate.ToolScope) bool {
	if !d.IsDeferred(name) {
		return false
	}
	return !slices.Contains(ScopeExclusions(scope, d.orchExcl), name)
}

// Eligible returns the FINAL names minus the scope's exclusions, sorted by
// exact name.
func (d *DeferredSet) Eligible(scope requeststate.ToolScope) []string {
	excluded := nameSet(ScopeExclusions(scope, d.orchExcl))
	names := make([]string, 0, len(d.final))
	for name := range d.final {
		if !excluded[name] {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	return names
}

// SnapshotDoc returns an owned copy of one FINAL member's frozen metadata;
// eager and unknown names report false, and a nil set reports false like
// every other accessor.
func (d *DeferredSet) SnapshotDoc(name string) (ToolMeta, bool) {
	if d == nil {
		return ToolMeta{}, false
	}
	return d.snapshot.Get(name)
}

// Summary returns the resolved summary served for one FINAL member. A name
// absent from the resolved map falls back to the deterministic extraction of
// the frozen description; a name outside FINAL yields the empty string.
func (d *DeferredSet) Summary(name string) string {
	if !d.IsDeferred(name) {
		return ""
	}
	if summary, ok := d.summaries[name]; ok {
		return summary
	}
	meta, _ := d.snapshot.Get(name)
	return DeterministicSummary(meta.Description)
}

// PairDeclarations returns the discovery pair as fresh declarations built
// from the canonical literals: search_tools first, then call_tool.
func (d *DeferredSet) PairDeclarations() []llms.Tool {
	return []llms.Tool{SearchToolsDeclaration(), CallToolDeclaration()}
}

// IsEmpty reports whether the set holds no deferred names. A nil set is
// empty: disabled and empty-FINAL are indistinguishable no-ops.
func (d *DeferredSet) IsEmpty() bool {
	return d == nil || len(d.final) == 0
}

// activeSet is the process-wide FINAL set, stored once at startup after
// finalization and read by ToolExecutor.GetToolSchemas on every schema
// request. A nil value means the feature is disabled or produced an empty
// FINAL set.
var activeSet atomic.Pointer[DeferredSet]

// SetActive publishes the FINAL set. A set with no members is stored as nil
// so an all-fallback finalization behaves exactly like a disabled feature.
// Set once at startup, before the first schema request.
func SetActive(d *DeferredSet) {
	if d.IsEmpty() {
		d = nil
	}
	activeSet.Store(d)
}

// ActiveSet returns the published FINAL set, nil when the feature is
// disabled or empty.
func ActiveSet() *DeferredSet {
	return activeSet.Load()
}

// DeriveCandidates derives the deferred-candidate list: registered mcp_*
// names plus registered extra_deferred names, minus always_eager overrides,
// minus the never-deferrable guard set, with lazy factories materialized
// through the view's GetTool path (a factory error skips that candidate
// with a warning and the tool stays eager). Startup calls it exactly once
// and feeds the single result to summary resolution and finalization, so
// the resolution list and FINAL's candidate set cannot diverge.
func DeriveCandidates(view RegistryView, cfg config.ToolSearchConfig) []CandidateMeta {
	universe := registeredNames(view)
	alwaysEager := nameSet(cfg.AlwaysEager)
	extraDeferred := nameSet(cfg.ExtraDeferred)

	// Override audit: unknown names cannot apply, protected names stay eager
	// in either list, and a name in both lists stays eager.
	for _, name := range sortedNames(cfg.AlwaysEager) {
		switch {
		case neverDeferrableSet[name]:
			warnOverride(name, "always_eager", "the name is protected and stays eager")
		case !universe[name]:
			warnOverride(name, "always_eager", "the name is not registered and is ignored")
		}
	}
	for _, name := range sortedNames(cfg.ExtraDeferred) {
		switch {
		case neverDeferrableSet[name]:
			warnOverride(name, "extra_deferred", "the name is protected and stays eager")
		case !universe[name]:
			warnOverride(name, "extra_deferred", "the name is not registered and is ignored")
		case alwaysEager[name]:
			warnOverride(name, "extra_deferred", "the name is also listed in always_eager; eager wins")
		}
	}

	names := make([]string, 0, len(universe))
	for name := range universe {
		if !strings.HasPrefix(name, "mcp_") && !extraDeferred[name] {
			continue
		}
		if alwaysEager[name] || neverDeferrableSet[name] {
			continue
		}
		names = append(names, name)
	}
	slices.Sort(names)

	cands := make([]CandidateMeta, 0, len(names))
	for _, name := range names {
		meta, err := candidateFromView(view, name)
		if err != nil {
			logging.GetLogger().
				WithString("component", "toolsearch").
				WithString("tool", name).
				WithError(err).
				Warn("deferred candidate could not be materialized; the tool stays eager")
			continue
		}
		cands = append(cands, meta)
	}
	return cands
}

// Finalize computes the FINAL deferred set from the caller-derived
// candidate list: every candidate minus each name failing the
// disclosure-size checks. Summaries must already be resolved for the same
// list (ResolveSummaries runs before this) because the size checks measure
// the resolved summary, and a generated summary can push a candidate over
// the summary bound and keep it eager. Deriving the list exactly once per
// startup is the caller's job; a second derivation would re-fire every
// override warning and factory scan. orchestratorExclusions is the
// orchestrator package's exclusion list, injected as a plain slice because
// importing that package from here would close an import cycle. A nil
// return means the feature is a no-op: disabled, no candidates, or every
// candidate fell back to native eager availability.
func Finalize(cfg config.ToolSearchConfig, cands []CandidateMeta, resolved ResolvedSummaries, orchestratorExclusions []string) *DeferredSet {
	if !cfg.Enabled {
		return nil
	}
	if len(cands) == 0 {
		return nil
	}

	reserve := envelopeReserve()
	resultBudget := cfg.GetSearchResultBudgetBytes()
	// Captured before the restore: the size-fallback warning must log the
	// configured value, not the restored default.
	cfgResultBudget := resultBudget
	if resultBudget <= reserve {
		logging.GetLogger().
			WithString("component", "toolsearch").
			WithInt("configured", resultBudget).
			WithInt("reserve", reserve).
			WithInt("fallback", config.DefaultToolSearchConfig().SearchResultBudgetBytes).
			Warn("tool_search.search_result_budget_bytes is not greater than the envelope reserve; restoring the default")
		resultBudget = config.DefaultToolSearchConfig().SearchResultBudgetBytes
	}
	schemaBudget := cfg.GetSchemaBudgetBytes()
	capacity := resultBudget - reserve
	schemaCap := min(schemaBudget, capacity)

	final := make(map[string]struct{}, len(cands))
	metas := make([]ToolMeta, 0, len(cands))
	summaries := make(ResolvedSummaries, len(cands))
	for _, cand := range cands {
		summary, ok := resolved[cand.Name]
		if !ok {
			summary = DeterministicSummary(cand.Description)
		}
		meta := ToolMeta(cand)
		if !fitsBudgets(meta, summary, cfgResultBudget, schemaBudget, schemaCap, capacity) {
			continue
		}
		final[cand.Name] = struct{}{}
		metas = append(metas, meta)
		summaries[cand.Name] = summary
	}
	if len(final) == 0 {
		return nil
	}
	return &DeferredSet{
		final:     final,
		snapshot:  newSnapshot(metas),
		summaries: summaries,
		orchExcl:  orchestratorExclusions,

		resultBudget: resultBudget,
		schemaBudget: schemaBudget,
	}
}

// fitsBudgets applies the disclosure-size checks to one candidate: the
// compact-marshaled detailed entry must fit min(schema_budget_bytes,
// search_result_budget_bytes - R), and the marshaled summary entry must
// fit search_result_budget_bytes - R. Equality fits. Any failure logs the
// measured serialized sizes with the configured budgets and the failure
// reason and keeps the tool natively (eagerly) available. The configured
// values are passed separately from the derived caps: a restored result
// budget makes them differ.
func fitsBudgets(meta ToolMeta, summary string, cfgResultBudget, cfgSchemaBudget, schemaCap, capacity int) bool {
	detail, derr := json.Marshal(detailEntry{Name: meta.Name, Description: meta.Description, Parameters: meta.Parameters})
	if derr != nil {
		warnSizeFallback(meta.Name, cfgResultBudget, cfgSchemaBudget, 0, 0, schemaCap, capacity, "the detailed entry is not JSON-serializable", derr)
		return false
	}
	entry, serr := json.Marshal(summaryEntry{Name: meta.Name, Description: summary, Required: topLevelRequired(meta.Parameters)})
	if serr != nil {
		warnSizeFallback(meta.Name, cfgResultBudget, cfgSchemaBudget, len(detail), 0, schemaCap, capacity, "the summary entry is not JSON-serializable", serr)
		return false
	}
	if len(detail) > schemaCap {
		warnSizeFallback(meta.Name, cfgResultBudget, cfgSchemaBudget, len(detail), len(entry), schemaCap, capacity, "the detailed entry exceeds its byte budget", nil)
		return false
	}
	if len(entry) > capacity {
		warnSizeFallback(meta.Name, cfgResultBudget, cfgSchemaBudget, len(detail), len(entry), schemaCap, capacity, "the summary entry exceeds the result budget capacity", nil)
		return false
	}
	return true
}

// warnSizeFallback logs one size-fallback decision with the measured
// serialized sizes, the configured budgets, the derived caps, the failure
// reason, and the consequence: the tool stays available through its native
// eager declaration.
func warnSizeFallback(name string, cfgResultBudget, cfgSchemaBudget, detailedBytes, summaryBytes, schemaCap, capacity int, reason string, err error) {
	logger := logging.GetLogger().
		WithString("component", "toolsearch").
		WithString("tool", name).
		WithInt("configured_result_budget_bytes", cfgResultBudget).
		WithInt("configured_schema_budget_bytes", cfgSchemaBudget).
		WithInt("detailed_bytes", detailedBytes).
		WithInt("summary_bytes", summaryBytes).
		WithInt("schema_cap_bytes", schemaCap).
		WithInt("result_capacity_bytes", capacity).
		WithString("reason", reason)
	if err != nil {
		logger = logger.WithError(err)
	}
	logger.Warn("deferred candidate stays natively eager: disclosure does not fit the byte budgets")
}

// registeredNames returns the complete registered-name universe. Resolving
// the schema list first materializes every lazy factory (registry
// behavior), so factory-backed names appear; ListTools is unioned in
// because the two surfaces can expose different name sets.
func registeredNames(view RegistryView) map[string]bool {
	universe := map[string]bool{}
	for _, schema := range view.GetOpenAISchemas() {
		if schema.Function != nil && schema.Function.Name != "" {
			universe[schema.Function.Name] = true
		}
	}
	for _, name := range view.ListTools() {
		universe[name] = true
	}
	return universe
}

// candidateFromView materializes one candidate's metadata as owned copies:
// the registry name, the complete original description, and a deep copy of
// the parameter schema.
func candidateFromView(view RegistryView, name string) (CandidateMeta, error) {
	tool, err := view.GetToolView(name)
	if err != nil {
		return CandidateMeta{}, fmt.Errorf("registry lookup failed for tool '%s': %w", name, err)
	}
	meta := CandidateMeta{Name: name, Description: tool.Description()}
	schema := tool.GetOpenAISchema()
	if schema.Function != nil {
		if schema.Function.Description != "" {
			meta.Description = schema.Function.Description
		}
		params, ok := schema.Function.Parameters.(map[string]any)
		if !ok && schema.Function.Parameters != nil {
			return CandidateMeta{}, fmt.Errorf("parameter schema of tool '%s' is not a JSON object", name)
		}
		meta.Parameters = deepCopyParams(params)
	}
	return meta, nil
}

// topLevelRequired extracts the complete top-level required-name list from
// a parameter schema, lexically sorted. An absent or unrecognized required
// field yields an empty (never nil) slice so the summary entry always
// marshals a JSON array.
func topLevelRequired(params map[string]any) []string {
	required := make([]string, 0, 4)
	switch list := params["required"].(type) {
	case []string:
		required = append(required, list...)
	case []any:
		for _, entry := range list {
			if name, ok := entry.(string); ok {
				required = append(required, name)
			}
		}
	}
	slices.Sort(required)
	return required
}

func nameSet(names []string) map[string]bool {
	set := make(map[string]bool, len(names))
	for _, name := range names {
		set[name] = true
	}
	return set
}

func sortedNames(names []string) []string {
	sorted := slices.Clone(names)
	slices.Sort(sorted)
	return sorted
}

func warnOverride(name, list, reason string) {
	logging.GetLogger().
		WithString("component", "toolsearch").
		WithString("tool", name).
		WithString("list", list).
		WithString("reason", reason).
		Warn("toolsearch override rejected")
}
