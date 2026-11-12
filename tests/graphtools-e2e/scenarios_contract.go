// Contract scenarios (TASK-009): the model-free scope-guard matrix,
// argument validation with the three-part error-text quality assertion,
// schema presence, and the zero-chat-traffic no-model-call observable.
// This file is also the SINGLE home of the E26 envelope capture machinery
// (envelopeSink, envelopeRecord, callTool) that TASK-010/011/013/016/017
// consume byte-identical and never redefine.
package main

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/pkg/config"
)

// --- E26 capture machinery: byte-identical to TASK-016's pinned reference.
// Introduced HERE (first producer in wave order); TASK-010/011/013/016/017
// consume it and must never redefine it.

// envelopeRecord is one tool call's verbatim capture (FR-18).
type envelopeRecord struct {
	Seq      int           // 1-based call sequence across the whole run
	Tool     string        // canonical tool name
	Args     string        // the JSON argument string passed to Call
	Raw      string        // verbatim success envelope; empty when Call errored
	Err      string        // Call error text; empty on success
	Duration time.Duration // measured, no acceptance bound (FR-5)
}

// envelopeSink collects every Call's envelope. Mutex-guarded: scenarios are
// sequential today, but the sink must not assume it (A5 is a design choice).
type envelopeSink struct {
	mu      sync.Mutex
	records []envelopeRecord
}

func (s *envelopeSink) record(tool, args, raw string, callErr error, d time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()
	errText := ""
	if callErr != nil {
		errText = callErr.Error()
	}
	s.records = append(s.records, envelopeRecord{
		Seq:      len(s.records) + 1,
		Tool:     tool,
		Args:     args,
		Raw:      raw,
		Err:      errText,
		Duration: d,
	})
}

func (s *envelopeSink) snapshot() []envelopeRecord {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]envelopeRecord, len(s.records))
	copy(out, s.records)
	return out
}

// callTool looks up a registered tool, calls it through Call with the scope
// context, records the envelope, and returns the raw result. It never reaches
// the service or engine directly (FR-3).
func callTool(ctx context.Context, r *run, toolName, args string) (string, error) {
	tool, ok := r.stack.tools.byName[toolName]
	if !ok {
		return "", fmt.Errorf("mutation scenario cannot find tool %q in the registered set; the assembly did not register all nine tools — inspect the registration-order observation and rerun", toolName)
	}
	start := time.Now()
	raw, err := tool.Call(ctx, args)
	r.envelopeLog.record(toolName, args, raw, err, time.Since(start))
	return raw, err
}

// --- Contract scenarios

// Error-class markers: stable contract wording verified against guard.go and
// the nine Call wrappers. Classification by these prefixes is error-class
// identification, not the drain's forbidden completion-by-text matching.
const (
	guardRejectionMarker    = "rejected:"
	validationMarker        = "failed argument validation:"
	addMemoryValidationMark = "not accepted:"
)

// contractScenarioNames is the phase roster in execution order. The
// no-model-call check runs LAST so it covers the whole phase.
var contractScenarioNames = []string{
	"contract-scope-guard",
	"contract-arg-validation",
	"contract-schema-presence",
	"contract-no-model-call",
}

// guardProbePayload returns a payload that passes the guard but fails
// argument validation, so guard passage is observable without reaching a
// seam. get_episodes has no required argument: {} would reach the engine
// read, so its probe is an invalid limit instead.
func guardProbePayload(toolName string) string {
	if toolName == graphtools.ToolNameGetEpisodes {
		return `{"limit":0}`
	}
	return `{}`
}

// submitRefusalMarker distinguishes add_memory's SEAM-class Submit refusal
// from its validation rejections; both begin "not accepted:" (verified at
// addmemory.go:73 vs :121-123).
const submitRefusalMarker = "Fix the reported condition or retry later"

// classifyToolError names the error class for the recording policy.
func classifyToolError(err error) string {
	if err == nil {
		return ""
	}
	msg := err.Error()
	if strings.Contains(msg, guardRejectionMarker) {
		return "guard"
	}
	if strings.Contains(msg, validationMarker) {
		return "validation"
	}
	if strings.Contains(msg, addMemoryValidationMark) && !strings.Contains(msg, submitRefusalMarker) {
		return "validation"
	}
	return "seam"
}

// assertErrorParts is the SEC-6 three-part quality assertion. A non-nil
// error alone does not satisfy it. The returned error names which part is
// missing so the FAIL reason is actionable.
func assertErrorParts(err error, operation, parameter, recovery string) error {
	if err == nil {
		return fmt.Errorf(
			"%s was expected to reject the call, but the call succeeded; inspect the probe payload and the tool's validation, then rerun",
			operation)
	}
	msg := err.Error()
	for _, part := range []struct {
		name  string
		token string
	}{
		{"operation", operation},
		{"parameter or resource", parameter},
		{"recovery clause", recovery},
	} {
		if part.token == "" {
			return fmt.Errorf(
				"%s assertion carries an empty %s token; an empty token matches every rejection text and would green vacuously — pin the token from the production wording and rerun",
				operation, part.name)
		}
		if !strings.Contains(msg, part.token) {
			return fmt.Errorf(
				"%s rejection is missing its %s %q; the rejection text was: %s. A production wording change must move the pinned token with it, never silently; update the token together with the wording and rerun",
				operation, part.name, part.token, msg)
		}
	}
	return nil
}

// observeSeamError records seam-reaching error text as non-gating
// observation CONTENT (SEC-6, class 1 of the adjudicated three-class
// rendering). The verdict is VerdictPass because the RECORDING succeeded;
// the underlying Call failure stays the scenario's own contract VerdictFail.
// The contract tier never uses the flagged verdict (TASK-001 contract 3).
func observeSeamError(r *run, scenarioName, toolName string, err error) {
	recErr := r.addObservation(Observation{
		Scenario: scenarioName,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Reason:   fmt.Sprintf("seam error text recorded, not gated (tool %s): %s", toolName, err.Error()),
		Values: map[string]string{
			"tool":            toolName,
			"class":           "seam",
			"seam_error_text": "recorded",
		},
	})
	if recErr != nil {
		fmt.Printf("FAIL %s: could not record the seam-error observation: %v\n", scenarioName, recErr)
	}
}

// runContractScopeGuard runs the nine-tool × four-context matrix against
// the assembled stack. Rejection cases assert the guard class plus the
// three parts; the valid case asserts the validation class (guard passed).
func runContractScopeGuard(ctx context.Context, r *run) error {
	primary := r.fixture.RunChats.Primary
	contexts := []struct {
		name      string
		ctx       context.Context
		wantGuard bool
		// parameter and recovery are the expected resource and recovery
		// tokens of the guard rejection; both stay empty for the
		// valid-context case, which must classify as validation instead.
		parameter string
		recovery  string
	}{
		{
			name:      "missing-scope-marker",
			ctx:       requeststate.SetRequestIDInContext(ctx, requeststate.GenerateRequestID(primary)),
			wantGuard: true,
			parameter: "execution-scope marker",
			recovery:  "Run this tool from the main conversation only",
		},
		{
			name:      "missing-request-id",
			ctx:       requeststate.WithToolScope(ctx, requeststate.ScopeMain),
			wantGuard: true,
			parameter: "chat ID",
			recovery:  "Retry from an active chat session",
		},
		{
			name:      "zero-chat-id",
			ctx:       scopeContext(ctx, 0),
			wantGuard: true,
			parameter: "chat ID",
			recovery:  "Retry from an active chat session",
		},
		{
			name: "valid-context",
			ctx:  scopeContext(ctx, primary),
		},
	}
	for _, name := range graphtools.ToolNames() {
		for _, c := range contexts {
			_, err := callTool(c.ctx, r, name, guardProbePayload(name))
			if err == nil {
				return fmt.Errorf(
					"contract scope guard: tool %s accepted the %s case; every call in this matrix must be rejected, inspect the guard wiring and rerun",
					name, c.name)
			}
			class := classifyToolError(err)
			if class == "seam" {
				observeSeamError(r, "contract-scope-guard", name, err)
				return fmt.Errorf(
					"contract scope guard: tool %s reached a seam in the %s case; the payload table, not the tool, is the suspect — inspect the probe payload and rerun",
					name, c.name)
			}
			if c.wantGuard {
				if class != "guard" {
					return fmt.Errorf(
						"contract scope guard: tool %s classified the %s case as %q, expected a guard rejection; inspect the guard wiring and rerun",
						name, c.name, class)
				}
				if perr := assertErrorParts(err, name, c.parameter, c.recovery); perr != nil {
					return fmt.Errorf("contract scope guard: tool %s, %s case: %w", name, c.name, perr)
				}
			} else if class != "validation" {
				return fmt.Errorf(
					"contract scope guard: tool %s classified the valid-context case as %q, expected validation; the guard must pass and argument validation must reject, rerun",
					name, class)
			}
		}
		if err := r.addObservation(Observation{
			Scenario: "contract-scope-guard",
			Tier:     TierContract,
			Verdict:  VerdictPass,
			Values:   map[string]string{"cases": "4"},
		}); err != nil {
			return err
		}
	}
	return nil
}

// validationCase is one row of the argument-validation matrix. The three
// token fields are the SEC-6 observable parts, pinned from current source.
type validationCase struct {
	tool      string
	name      string
	payload   string
	parameter string
	recovery  string
}

// validationCases builds the shared and per-tool cases from the EFFECTIVE
// limits. Oversized payloads are constructed here so a config change moves
// the boundary with the configuration.
func validationCases(limits config.GraphMemoryToolLimitsConfig) []validationCase {
	oversizedRaw := strings.Repeat("a", limits.MaxRawArgsBytes+1)
	oversizedName := strings.Repeat("n", limits.MaxNameBytes+1)
	oversizedQuery := strings.Repeat("q", limits.MaxQueryBytes+1)

	// Shared cases run for ALL nine tools; the operation token is the tool
	// name every wrapper prefixes. The oversized-raw payload is deliberately
	// not JSON: the raw cap runs before decode, so the rejection must be the
	// cap reason, never the malformed reason.
	shared := []validationCase{
		{name: "malformed-truncated", payload: `{"x":`, parameter: "arguments", recovery: "must be exactly one valid JSON object"},
		{name: "malformed-array", payload: `[1]`, parameter: "arguments", recovery: "must be exactly one valid JSON object"},
		{name: "malformed-scalar", payload: `"s"`, parameter: "arguments", recovery: "must be exactly one valid JSON object"},
		{name: "malformed-trailing", payload: `{} {}`, parameter: "arguments", recovery: "must be exactly one valid JSON object"},
		{name: "oversized-raw", payload: oversizedRaw, parameter: "arguments", recovery: "Shorten the arguments and retry"},
		{name: "unknown-argument", payload: `{"bogus_argument":1}`, parameter: "bogus_argument", recovery: "allowed argument"},
	}
	perTool := map[string][]validationCase{
		graphtools.ToolNameAddMemory: {
			{name: "name-required", payload: `{}`, parameter: "name", recovery: "pass the episode name"},
			{name: "text-blank", payload: `{"name":"x","text":"   "}`, parameter: "text", recovery: "pass the episode text"},
			{name: "name-oversized", payload: fmt.Sprintf(`{"name":%q,"text":"t"}`, oversizedName), parameter: "name", recovery: "shorten the episode name and retry"},
			{name: "source-description-null", payload: `{"name":"x","text":"t","source_description":null}`, parameter: "source_description", recovery: "pass the provenance note"},
		},
		graphtools.ToolNameSearchNodes: {
			{name: "query-required", payload: `{}`, parameter: "query", recovery: "pass the search query"},
			{name: "query-oversized", payload: fmt.Sprintf(`{"query":%q}`, oversizedQuery), parameter: "query", recovery: "shorten the search query and retry"},
		},
		graphtools.ToolNameSearchMemoryFacts: {
			{name: "query-required", payload: `{}`, parameter: "query", recovery: "pass the search query"},
			{name: "query-oversized", payload: fmt.Sprintf(`{"query":%q}`, oversizedQuery), parameter: "query", recovery: "shorten the search query and retry"},
		},
		graphtools.ToolNameGetEpisodes: {
			{name: "limit-zero", payload: `{"limit":0}`, parameter: "limit", recovery: "omit it to use the configured default"},
			{name: "limit-negative", payload: `{"limit":-1}`, parameter: "limit", recovery: "omit it to use the configured default"},
			{name: "limit-null", payload: `{"limit":null}`, parameter: "limit", recovery: "omit it to use the configured default"},
		},
		graphtools.ToolNameDeleteEntityEdge: {
			{name: "edge-uuid-required", payload: `{}`, parameter: "edge_uuid", recovery: "pass the canonical UUID of the edge to delete"},
			{name: "edge-uuid-not-a-uuid", payload: `{"edge_uuid":"not-a-uuid"}`, parameter: "edge_uuid", recovery: "pass the edge UUID in canonical form"},
		},
		graphtools.ToolNameGetEpisodeEntities: {
			{name: "episode-uuids-required", payload: `{}`, parameter: "episode_uuids", recovery: "pass 1 to 50 episode UUIDs in canonical form"},
			{name: "episode-uuids-empty", payload: `{"episode_uuids":[]}`, parameter: "episode_uuids", recovery: "pass 1 to 50 episode UUIDs in canonical form"},
			{name: "episode-uuids-bad-element", payload: `{"episode_uuids":["bad"]}`, parameter: "episode_uuids", recovery: "pass episode UUIDs in canonical form exactly as returned by get_episodes"},
		},
		graphtools.ToolNameDeleteEpisode: {
			{name: "uuid-required", payload: `{}`, parameter: "uuid", recovery: "pass the episode UUID in canonical form exactly as returned by get_episodes"},
			{name: "uuid-not-a-uuid", payload: `{"uuid":"not-a-uuid"}`, parameter: "uuid", recovery: "pass the episode UUID in canonical form exactly as returned by get_episodes"},
		},
		graphtools.ToolNameAddTriplet: {
			{name: "source-node-name-required", payload: `{}`, parameter: "source_node_name", recovery: "pass the source entity name"},
		},
		graphtools.ToolNameDeleteEntityNode: {
			{name: "node-uuid-required", payload: `{}`, parameter: "node_uuid", recovery: "pass the canonical UUID of the node to delete"},
			{name: "node-uuid-not-a-uuid", payload: `{"node_uuid":"not-a-uuid"}`, parameter: "node_uuid", recovery: "pass the node UUID in canonical form exactly as returned by search_nodes"},
		},
	}

	cases := make([]validationCase, 0, len(graphtools.ToolNames())*(len(shared)+3))
	for _, tool := range graphtools.ToolNames() {
		for _, tc := range shared {
			tc.tool = tool
			cases = append(cases, tc)
		}
		for _, tc := range perTool[tool] {
			tc.tool = tool
			cases = append(cases, tc)
		}
	}
	return cases
}

// runContractArgValidation submits every case through Call with a valid
// scope context and asserts rejection plus the three parts.
func runContractArgValidation(ctx context.Context, r *run) error {
	sctx := scopeContext(ctx, r.fixture.RunChats.Primary)
	limits := r.cfg.GetGraphMemoryConfig().Tools
	cases := validationCases(limits)
	for _, tc := range cases {
		_, err := callTool(sctx, r, tc.tool, tc.payload)
		if err == nil {
			return fmt.Errorf(
				"contract arg validation: %s case %s was accepted; every case in the matrix must be rejected, inspect the case payload and rerun",
				tc.tool, tc.name)
		}
		class := classifyToolError(err)
		if class == "seam" {
			observeSeamError(r, "contract-arg-validation", tc.tool, err)
			return fmt.Errorf(
				"contract arg validation: %s case %s reached a seam; the payload table, not the tool, is the suspect — inspect the case payload and rerun",
				tc.tool, tc.name)
		}
		if class != "validation" {
			return fmt.Errorf(
				"contract arg validation: %s case %s classified as %q, expected validation; inspect the guard wiring and rerun",
				tc.tool, tc.name, class)
		}
		if perr := assertErrorParts(err, tc.tool, tc.parameter, tc.recovery); perr != nil {
			return fmt.Errorf("contract arg validation: %s case %s: %w", tc.tool, tc.name, perr)
		}
	}
	return r.addObservation(Observation{
		Scenario: "contract-arg-validation",
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values:   map[string]string{"cases": fmt.Sprintf("%d", len(cases))},
	})
}

// runContractSchemaPresence checks the registration surface: every tool
// exposes a function schema naming itself with parameters and a description.
// No Call is involved; this is not a tool invocation, so the envelope sink
// captures nothing here.
func runContractSchemaPresence(ctx context.Context, r *run) error {
	for _, name := range graphtools.ToolNames() {
		tool, ok := r.stack.tools.byName[name]
		if !ok {
			// The same actionable not-found wording callTool carries (E26
			// cross-file identity): a bare map index would panic on a nil
			// interface under a broken assembly instead of failing with a
			// reason.
			return fmt.Errorf("mutation scenario cannot find tool %q in the registered set; the assembly did not register all nine tools — inspect the registration-order observation and rerun", name)
		}
		schema := tool.GetOpenAISchema()
		if schema.Type != "function" || schema.Function == nil ||
			schema.Function.Name != name || schema.Function.Description == "" ||
			schema.Function.Parameters == nil {
			return fmt.Errorf(
				"contract schema presence: tool %s does not expose a function schema naming itself with a description and parameters; inspect GetOpenAISchema and rerun",
				name)
		}
	}
	return r.addObservation(Observation{
		Scenario: "contract-schema-presence",
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values:   map[string]string{"tools": "9"},
	})
}

// runContractNoModelCall is the phase's no-model-call observable: zero chat
// entries in the recorded traffic. It runs after the other contract
// scenarios and before ingestion. Reranker entries from preflight probes
// are expected and recorded, not gated.
func runContractNoModelCall(ctx context.Context, r *run) error {
	chat := r.trafficLog.CountByDirection(directionChat)
	rerank := r.trafficLog.CountByDirection(directionReranker)
	obs := Observation{
		Scenario: "contract-no-model-call",
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"chat_entries":     fmt.Sprintf("%d", chat),
			"reranker_entries": fmt.Sprintf("%d", rerank),
		},
	}
	if chat != 0 {
		obs.Verdict = VerdictFail
		obs.Reason = fmt.Sprintf(
			"the contract phase recorded %d chat-direction traffic entries; a contract scenario reached the model; inspect the scenario bodies for a seam-reaching payload and rerun",
			chat)
	}
	if err := r.addObservation(obs); err != nil {
		return err
	}
	if chat != 0 {
		return errors.New(obs.Reason)
	}
	return nil
}
