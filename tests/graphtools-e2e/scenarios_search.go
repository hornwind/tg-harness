// Retrieval round (TASK-013): all 16 fixture query rows go through both search
// tools via the shared callTool seam, each envelope is checked against its
// kind's contract and every row is keyed to a cluster by TASK-012's pure layer,
// the spec's Retrieval step 6 observations are recorded per query and per pool,
// and the round-level contract invariants of FR-22 and FR-24 are evaluated once
// the whole round has run.
//
// [TASK-009] envelopeSink, envelopeRecord, callTool, and observeSeamError live
// in scenarios_contract.go (E26). They are CONSUMED here byte-identical: every
// search invocation goes through callTool, and each pool's verbatim envelope,
// duration, and error are READ back from the resulting sink record — never
// captured privately, never re-measured.
// [TASK-015] DeriveTrafficMargin is the margin join; this file only associates
// one recorded reranker exchange with the call that produced it. E20: a
// derivation error is relevance-tier and flagged, never a contract exit.
// [TASK-019] extends this file: resolveRoundQuery is the single
// expected-cluster resolution point its injection override attaches to, and the
// appended tail holds that override plus the independent roster pin and the
// runbook parser it reads.
package main

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/pkg/config"
)

// Scenario names. They are part of the stable roster TASK-019's independent
// literal pins, so each is declared once and referenced by the scenario table.
const (
	scenarioNameSearchRetrieval    = "search-retrieval"
	scenarioNameSearchNonEmptiness = "search-non-emptiness"
	scenarioNameSearchDivergence   = "search-query-divergence"
	scenarioNameRosterPin          = "roster-pin"
)

// searchRoundState accumulates one retrieval round's results for the
// round-invariant scenarios and the evidence writer. It lives on run
// (additive main.go field) so the invariant scenarios can read it after the
// round scenario completes, and so TASK-017 can write the pools verbatim.
type searchRoundState struct {
	ChatID    int64
	Ran       bool         // false when the round was skipped or filtered out
	Pools     []poolResult // fixture order, nodes then facts per query
	NodeRows  int          // rows from contract-PASSING node envelopes only
	FactRows  int          // rows from contract-PASSING fact envelopes only
	QuerySets []QueryRowSet
}

// poolResult is one query-through-one-tool outcome, retained verbatim for
// evidence re-derivability (FR-18). RawEnvelope, CallErr, and DurationMS are
// SOURCED FROM THE SHARED SINK's envelopeRecord (Raw/Err/Duration) for this
// call — no private capture, no re-measurement (erratum E26).
type poolResult struct {
	QueryID     string
	Tool        string // graphtools.ToolNameSearchNodes | ToolNameSearchMemoryFacts
	SinkSeq     int    // envelopeRecord.Seq identifying this call's capture
	RawEnvelope string // verbatim from the sink record; empty on Call error
	CallErr     error
	ContractErr error // envelope contract failure, if any
	RowVerdicts []RowVerdict
	Assignments []ClusterAssignment
	DurationMS  int64      // from the sink record's Duration
	Scores      []scoreRow // snapshot delta from r.stack.scores for this call
	Margin      *TrafficMargin
	MarginNote  string // not-applicable reason or finding
}

// queryPools is one query's two pool outcomes. The fields are named because
// the two pools are distinct roles rather than interchangeable elements: the
// off-topic answer needs both, and the per-pool expectations read different
// pool_documents flags.
type queryPools struct {
	nodes poolResult
	facts poolResult
}

// poolRun is one completed pool call: the retained result, the reranker
// exchanges recorded during that call, and the row UUIDs its envelope yielded.
// The UUIDs are empty whenever the call or the contract check failed, so an
// untrusted envelope can never satisfy the round invariants.
type poolRun struct {
	pool      poolResult
	exchanges []trafficEntry
	uuids     []string
}

// pooledRow is one decoded row's rank-order identity, resolved cluster, and
// verdict. It is the single source the retained pool's parallel projections
// (assignments, verdicts, UUIDs) are built from.
type pooledRow struct {
	UUID       string
	Assignment ClusterAssignment
	Verdict    RowVerdict
}

// ingestionView is the retrieval round's read-only projection of the gate
// output (INDEX R1). It is derived ONCE per round so a nil or filtered
// ingestion state is never mistaken for "every topic extraction-missing".
type ingestionView struct {
	provenance       map[string]string     // episode UUID -> topic, the fact keying oracle
	topicStored      map[string]PoolStored // topic -> summed stored nodes and facts
	gateRan          bool                  // an extraction map exists at all
	chainWearPresent bool                  // the bike fact text carried a chain-wear anchor
}

// factSearchArgs is the search_memory_facts argument object. Temporal fields
// are omitted when the fixture supplies none, so a query-only row produces the
// same single-key object the node search always sends. The values are forwarded
// verbatim: the tool boundary owns their grammar and interaction rules.
type factSearchArgs struct {
	Query              string `json:"query"`
	ValidAtAfter       string `json:"valid_at_after,omitempty"`
	ValidAtBefore      string `json:"valid_at_before,omitempty"`
	InvalidAtAfter     string `json:"invalid_at_after,omitempty"`
	InvalidAtBefore    string `json:"invalid_at_before,omitempty"`
	CreatedAtAfter     string `json:"created_at_after,omitempty"`
	CreatedAtBefore    string `json:"created_at_before,omitempty"`
	AsOf               string `json:"as_of,omitempty"`
	IncludeInvalidated bool   `json:"include_invalidated,omitempty"`
}

// searchNodesArgs builds the node-search arguments. Node-scope temporal filters
// are out of scope, so this object is always query-only.
func searchNodesArgs(q queryRow) (string, error) {
	payload, err := json.Marshal(struct {
		Query string `json:"query"`
	}{Query: q.Text})
	if err != nil {
		return "", fmt.Errorf(
			"search-retrieval cannot build the node-search argument JSON for query %s: %v; the query text must be JSON-encodable, inspect the fixture row and rerun",
			q.ID, err)
	}
	return string(payload), nil
}

// searchFactsArgs builds the fact-search arguments, carrying every temporal
// filter the fixture row supplies and nothing else.
func searchFactsArgs(q queryRow) (string, error) {
	payload, err := json.Marshal(factSearchArgs{
		Query:              q.Text,
		ValidAtAfter:       q.ValidAtAfter,
		ValidAtBefore:      q.ValidAtBefore,
		InvalidAtAfter:     q.InvalidAtAfter,
		InvalidAtBefore:    q.InvalidAtBefore,
		CreatedAtAfter:     q.CreatedAtAfter,
		CreatedAtBefore:    q.CreatedAtBefore,
		AsOf:               q.AsOf,
		IncludeInvalidated: q.IncludeInvalidated,
	})
	if err != nil {
		return "", fmt.Errorf(
			"search-retrieval cannot build the fact-search argument JSON for query %s: %v; the query text and its temporal filters must be JSON-encodable, inspect the fixture row and rerun",
			q.ID, err)
	}
	return string(payload), nil
}

// scenarioSearchRetrieval runs all 16 query rows through both search tools.
// Registered name: "search-retrieval". Fail-continue WITHIN the round: one
// failed call or envelope never stops the remaining calls, and the round state
// is complete when the scenario returns. The scenario returns a summary error
// iff at least one pool produced a CONTRACT-tier failure (a failed Call or a
// contract-violating envelope), which is what makes the frozen loop print the
// scenario-level FAIL line the triage record keys on (FR-19). Relevance misses
// are appended as observations and never cause the error return.
func scenarioSearchRetrieval(ctx context.Context, r *run) error {
	chatID, err := r.fixture.chatID(r.opts.ChatSelection)
	if err != nil {
		return fmt.Errorf(
			"search-retrieval cannot resolve the chat under test: %w; pass --chat primary or --chat secondary (GRAPHTEST_CHAT) and rerun",
			err)
	}
	r.searchRound = &searchRoundState{ChatID: chatID}

	// Spec Ingestion step 5: the breaker skips the round entirely. The distinct
	// result-line label belongs to the frozen exit decision, not here.
	if r.abort == abortIngestionInsufficient {
		addRoundObservation(r, Observation{
			Scenario: scenarioNameSearchRetrieval,
			Tier:     TierRelevance,
			Verdict:  VerdictNotApplicable,
			Reason:   "retrieval round aborted: ingestion insufficient",
			Values:   map[string]string{"chat_id": groupKey(chatID)},
		})
		return nil
	}
	r.searchRound.Ran = true
	ctx = scopeContext(ctx, chatID)

	view := newIngestionView(r.ingest)
	caps := envelopeCapsFromSearch(r.cfg.GetGraphMemoryConfig().Search)
	anchors := r.fixture.Anchors

	// Reranker presence comes from the assembled stack, never from the config
	// field: a configured name that failed to resolve leaves the entry nil, and
	// then no exchange can exist to derive a margin from.
	protocol := ""
	if r.stack.rerankerEntry != nil {
		protocol = r.stack.rerankerEntry.Protocol
	} else {
		addRoundObservation(r, Observation{
			Scenario: scenarioNameSearchRetrieval,
			Tier:     TierRelevance,
			Verdict:  VerdictNotApplicable,
			Reason:   "no reranker is configured, so the per-document traffic-derived margins are not applicable for this round; the envelope-derived rank gap is still recorded for every pool",
			Values:   map[string]string{"check": "traffic-margin", "chat_id": groupKey(chatID)},
		})
	}

	// Contract-tier pool failures are recorded per pool inside the round and
	// summarized here at the end: the frozen loop's scenario-level FAIL line is
	// what keeps the triage record agreeing with the outcome label.
	callFailures, contractFailures := 0, 0
	failedTools := make(map[string]bool)

	for _, fixtureRow := range r.fixture.Queries {
		q, err := resolveRoundQuery(r, fixtureRow)
		if err != nil {
			return err
		}
		nodesArgs, err := searchNodesArgs(q)
		if err != nil {
			return err
		}
		factsArgs, err := searchFactsArgs(q)
		if err != nil {
			return err
		}

		nodesRun := runSearchPool(ctx, r, q, graphtools.ToolNameSearchNodes, nodesArgs, caps, view.provenance, anchors)
		factsRun := runSearchPool(ctx, r, q, graphtools.ToolNameSearchMemoryFacts, factsArgs, caps, view.provenance, anchors)

		// The two pools are interchangeable for this aggregate count; their
		// individual records were already emitted by the pool runner.
		for _, pool := range []poolResult{nodesRun.pool, factsRun.pool} {
			switch {
			case pool.CallErr != nil:
				callFailures++
				failedTools[pool.Tool] = true
			case pool.ContractErr != nil:
				contractFailures++
				failedTools[pool.Tool] = true
			}
		}

		relevanceObservations(r, q, queryPools{nodes: nodesRun.pool, facts: factsRun.pool}, view)

		if r.stack.rerankerEntry != nil {
			recordPoolMargin(r, q, &nodesRun.pool, nodesRun.exchanges, protocol, anchors)
			recordPoolMargin(r, q, &factsRun.pool, factsRun.exchanges, protocol, anchors)
		}

		// The pools are staged AFTER the margin derivation so the retained copy
		// carries its Margin, and the counts come from the retained verdict
		// slices: those are nil unless the envelope contract passed.
		r.searchRound.Pools = append(r.searchRound.Pools, nodesRun.pool, factsRun.pool)
		r.searchRound.NodeRows += len(nodesRun.pool.RowVerdicts)
		r.searchRound.FactRows += len(factsRun.pool.RowVerdicts)
		r.searchRound.QuerySets = append(r.searchRound.QuerySets, QueryRowSet{
			QueryID:       q.ID,
			ExpectedTopic: q.Expect,
			UUIDs:         uuidUnion(nodesRun.uuids, factsRun.uuids),
		})
	}

	if callFailures == 0 && contractFailures == 0 {
		return nil
	}
	return fmt.Errorf(
		"search-retrieval: the round recorded %d failed search Call(s) and %d envelope contract failure(s) (tools: %s); the read path cannot be trusted until they are fixed, and every one of them is also recorded as its own contract-tier verdict with the query and tool that produced it, inspect those records and rerun",
		callFailures, contractFailures, strings.Join(slices.Sorted(maps.Keys(failedTools)), ","))
}

// resolveRoundQuery is the round's SINGLE expected-cluster resolution point. It
// takes the fixture row and returns a COPY: the loaded fixture is never edited
// in place, because an in-place expectation change would alter the corpus
// fingerprint mid-run and break the label invariants the remaining queries rely
// on. TASK-019's injection override attaches HERE and nowhere else.
func resolveRoundQuery(r *run, q queryRow) (queryRow, error) {
	chainWearPresent := false
	if r.ingest != nil {
		chainWearPresent = r.ingest.bikeChainWearPresent
	}
	labeled, err := resolveInjectedExpectation(
		q.ID, q.Expect, r.opts.InjectFailure, eligibleInjectionIDs(r.fixture.Queries, chainWearPresent))
	if err != nil {
		return queryRow{}, err
	}
	out := q
	out.Expect = labeled
	return out, nil
}

// newIngestionView derives the round's projections of the extraction gate's
// output. provenance maps an episode UUID to its topic; topicStored sums each
// topic's per-episode stored node and fact counts, so emptiness can be
// classified against the kind a pool actually reads (a Missing episode
// contributes zero counts); gateRan distinguishes "the gate ran and found
// nothing" from "the gate never ran", which an empty extraction map cannot.
func newIngestionView(ingest *ingestionState) ingestionView {
	view := ingestionView{
		provenance:  make(map[string]string),
		topicStored: make(map[string]PoolStored),
	}
	if ingest == nil {
		return view
	}
	view.gateRan = len(ingest.extraction) > 0
	view.chainWearPresent = ingest.bikeChainWearPresent
	for uuid, ref := range ingest.episodes {
		view.provenance[uuid] = ref.Topic
		if counts, known := ingest.extraction[uuid]; known {
			stored := view.topicStored[ref.Topic]
			stored.Nodes += counts.Nodes
			stored.Facts += counts.Facts
			view.topicStored[ref.Topic] = stored
		}
	}
	return view
}

// envelopeCapsFromSearch projects the effective search configuration onto the
// contract checks' cap surface. The caps come from the loaded configuration
// (INDEX R7) and never from a stack field.
func envelopeCapsFromSearch(search config.GraphMemorySearchConfig) EnvelopeCaps {
	return EnvelopeCaps{
		NodeCap:           search.NodeCap,
		FactsCap:          search.FactsCap,
		OverfetchFactor:   search.OverfetchFactor,
		ResultBudgetBytes: search.ResultBudgetBytes,
	}
}

// runSearchPool performs ONE query-through-one-tool Call, checks the resulting
// envelope against its kind's contract, and resolves every row's cluster. A
// failed call or envelope is recorded as a contract-tier observation and never
// aborts the remaining calls: one broken read must not hide the rest of the
// round, and the round invariants need the whole picture.
func runSearchPool(ctx context.Context, r *run, q queryRow, toolName, argsJSON string, caps EnvelopeCaps, provenance map[string]string, anchors map[string][]string) poolRun {
	scoresBefore := r.stack.scores.snapshot()
	trafficBefore := r.trafficLog.Entries()
	sinkBefore := r.envelopeLog.snapshot()

	// The raw return is deliberately discarded: the sink record below is the
	// pool's source of truth (E26), so the two can never drift.
	_, callErr := callTool(ctx, r, toolName, argsJSON)

	pool := poolResult{QueryID: q.ID, Tool: toolName, CallErr: callErr}
	if delta := appendedTail(sinkBefore, r.envelopeLog.snapshot()); len(delta) > 0 {
		// callTool appends exactly one record on a registered tool; a
		// not-found tool appends none, and then the pool carries no capture.
		record := delta[len(delta)-1]
		pool.SinkSeq = record.Seq
		pool.RawEnvelope = record.Raw
		pool.DurationMS = record.Duration.Milliseconds()
	}
	pool.Scores = appendedTail(scoresBefore, r.stack.scores.snapshot())
	exchanges := rerankExchanges(appendedTail(trafficBefore, r.trafficLog.Entries()))

	if callErr != nil {
		recordPoolCallFailure(r, q, toolName, callErr)
		return poolRun{pool: pool, exchanges: exchanges}
	}

	var rows []pooledRow
	switch toolName {
	case graphtools.ToolNameSearchNodes:
		decoded, err := CheckAndDecodeNodes(pool.RawEnvelope, caps)
		if err != nil {
			pool.ContractErr = err
			recordPoolContractFailure(r, q, toolName, err)
			return poolRun{pool: pool, exchanges: exchanges}
		}
		rows = classifyNodeRows(decoded, q.Expect, anchors)
	case graphtools.ToolNameSearchMemoryFacts:
		decoded, err := CheckAndDecodeFacts(pool.RawEnvelope, caps)
		if err != nil {
			pool.ContractErr = err
			recordPoolContractFailure(r, q, toolName, err)
			return poolRun{pool: pool, exchanges: exchanges}
		}
		rows = classifyFactRows(decoded, q.Expect, provenance, anchors)
	default:
		pool.ContractErr = fmt.Errorf(
			"search-retrieval pool runner: tool %q is neither search_nodes nor search_memory_facts, and only those two read tools have an envelope contract; fix the call site and rerun",
			toolName)
		recordPoolContractFailure(r, q, toolName, pool.ContractErr)
		return poolRun{pool: pool, exchanges: exchanges}
	}

	pool.Assignments = make([]ClusterAssignment, len(rows))
	pool.RowVerdicts = make([]RowVerdict, len(rows))
	uuids := make([]string, len(rows))
	for i, row := range rows {
		pool.Assignments[i] = row.Assignment
		pool.RowVerdicts[i] = row.Verdict
		uuids[i] = row.UUID
	}
	return poolRun{pool: pool, exchanges: exchanges, uuids: uuids}
}

// recordPoolCallFailure records a search Call failure as the contract data-flow
// verdict it is (E22 class 3: it gates) and, separately, its error TEXT as
// non-gating observation content (E22 class 1). The two records are distinct on
// purpose: the failure gates, a finding about its wording does not.
func recordPoolCallFailure(r *run, q queryRow, toolName string, err error) {
	addRoundObservation(r, Observation{
		Scenario: scenarioNameSearchRetrieval,
		Tier:     TierContract,
		Verdict:  VerdictFail,
		Reason: fmt.Sprintf(
			"%s failed for query %s: %v; the read path broke and produced no envelope at all, inspect the tool call failure and rerun",
			toolName, q.ID, err),
		Values: map[string]string{"query": q.ID, "tool": toolName},
	})
	observeSeamError(r, scenarioNameSearchRetrieval, toolName, err)
}

// recordPoolContractFailure records a contract-tier failure for one pool. The
// check's own error text already names the operation, the offending field or
// limit, and the recovery clause.
func recordPoolContractFailure(r *run, q queryRow, toolName string, err error) {
	addRoundObservation(r, Observation{
		Scenario: scenarioNameSearchRetrieval,
		Tier:     TierContract,
		Verdict:  VerdictFail,
		Reason:   err.Error(),
		Values:   map[string]string{"query": q.ID, "tool": toolName},
	})
}

// relevanceObservations emits the per-query-per-pool relevance observations.
// Verdict semantics (frozen TASK-001 pairing): a failed relevance expectation
// OR a derivation finding = TierRelevance + VerdictFlagged (never VerdictFail);
// a skip = VerdictNotApplicable. Unclusterable rows and undefined gaps are
// RECORDED EVIDENCE (OBS values / structural not-applicable), never flagged.
//
// DEDUP: the two per-QUERY observations are emitted exactly once per query and
// before the per-pool ones, so the record's observation counts are
// deterministic — the off-topic answer needs BOTH pools, and the no-reranker
// rescue answer is a property of the round rather than of a pool. Every
// per-POOL observation emits for both pools.
func relevanceObservations(r *run, q queryRow, pools queryPools, view ingestionView) {
	if q.Expect == clusterNone {
		observeOffTopicQuery(r, q, pools)
	}
	if q.CrossLanguage && r.stack.rerankerEntry == nil {
		addRoundObservation(r, Observation{
			Scenario: scenarioNameSearchRetrieval,
			Tier:     TierOf(CheckCrossLangRescue),
			Verdict:  VerdictNotApplicable,
			Reason: fmt.Sprintf(
				"query %s is in the cross-language population, but no reranker is configured: the rescue expectation measures the reranking path, so it has nothing to measure in this run",
				q.ID),
			Values: map[string]string{"query": q.ID, "check": "cross-language-rescue"},
		})
	}

	for _, side := range []struct {
		pool    *poolResult
		hasDocs bool
	}{
		{pool: &pools.nodes, hasDocs: q.PoolDocuments.Nodes},
		{pool: &pools.facts, hasDocs: q.PoolDocuments.Facts},
	} {
		if side.pool.CallErr != nil || side.pool.ContractErr != nil {
			// The call failure carries its own contract verdict above, and a
			// contract-failed envelope's rows are untrusted: neither may
			// contribute a relevance verdict.
			continue
		}
		if q.ProtocolA1 {
			observeTopRank(r, q, side.pool, side.hasDocs, view)
		}
		if q.CrossLanguage && r.stack.rerankerEntry != nil && side.hasDocs {
			observeCrossLanguageRescue(r, q, side.pool)
		}
		if q.Expect != clusterNone && len(side.pool.RowVerdicts) == 0 {
			observeEmptiness(r, q, side.pool, view)
		}
		observeRankGap(r, q, side.pool)
		observeRowSummary(r, q, side.pool)
		observeScores(r, q, side.pool)
		observeDuration(r, q, side.pool)
	}
}

// observeTopRank records the protocol A1 top-rank expectation for one pool. A
// cluster that declares no documents in this pool is not applicable, not a
// miss. The queries 5/11 chain-wear exemption is CONDITIONAL: it fires only when
// the gate ran AND found no chain-wear anchor, so both branches stay observable
// and an unconditional skip cannot drop two queries every run.
func observeTopRank(r *run, q queryRow, pool *poolResult, hasDocs bool, view ingestionView) {
	obs := poolObservation(q, pool, "top-rank", TierOf(CheckTopRank))
	switch {
	case !hasDocs:
		obs.Verdict = VerdictNotApplicable
		obs.Reason = fmt.Sprintf(
			"the %q cluster declares no documents in the %s pool, so its top rank is not applicable there; the fixture's pool_documents flag decides this, never the returned rows",
			q.Expect, pool.Tool)
	case q.ChainWearExempt && view.gateRan && !view.chainWearPresent:
		obs.Verdict = VerdictNotApplicable
		obs.Reason = fmt.Sprintf(
			"EXTRACTION-MISSING: the %q chain-wear fact was absent at the extraction gate, so query %s is excluded from the top-rank expectation rather than counted as a retrieval failure",
			bikeTopic, q.ID)
	default:
		topExpected := TopRankExpected(pool.RowVerdicts)
		obs.Values["top_expected"] = strconv.FormatBool(topExpected)
		obs.Values["rows"] = strconv.Itoa(len(pool.RowVerdicts))
		if !topExpected {
			obs.Verdict = VerdictFlagged
			obs.Reason = fmt.Sprintf(
				"query %s expects cluster %q, but the top-ranked row of the %s pool does not belong to it; the recorded row_clusters show where the expected cluster actually landed",
				q.ID, q.Expect, pool.Tool)
		}
	}
	addRoundObservation(r, obs)
}

// observeCrossLanguageRescue records the cross-language presence expectation for
// one pool. Presence is deliberately weaker than top rank, which protocol A1
// already covers for these queries.
func observeCrossLanguageRescue(r *run, q queryRow, pool *poolResult) {
	obs := poolObservation(q, pool, "cross-language-rescue", TierOf(CheckCrossLangRescue))
	rescued := AnyExpectedRow(pool.RowVerdicts)
	obs.Values["rescued"] = strconv.FormatBool(rescued)
	if !rescued {
		obs.Verdict = VerdictFlagged
		obs.Reason = fmt.Sprintf(
			"query %s is in the cross-language population and a reranker is enabled, but the %s pool returned no row of the expected cluster %q; presence is what the rescue expectation measures",
			q.ID, pool.Tool, q.Expect)
	}
	addRoundObservation(r, obs)
}

// observeOffTopicQuery records the off-topic control exactly once per query: it
// passes only when BOTH pools returned nothing. Untrusted pools (a call failure
// or a contract violation) must not read as empty — their own contract verdicts
// already gate the run.
func observeOffTopicQuery(r *run, q queryRow, pools queryPools) {
	obs := Observation{
		Scenario: scenarioNameSearchRetrieval,
		Tier:     TierOf(CheckOffTopicEmpty),
		Verdict:  VerdictPass,
		Values: map[string]string{
			"query":     q.ID,
			"check":     "off-topic-empty",
			"node_rows": strconv.Itoa(len(pools.nodes.RowVerdicts)),
			"fact_rows": strconv.Itoa(len(pools.facts.RowVerdicts)),
		},
	}
	switch {
	case pools.nodes.CallErr != nil || pools.nodes.ContractErr != nil ||
		pools.facts.CallErr != nil || pools.facts.ContractErr != nil:
		obs.Verdict = VerdictNotApplicable
		obs.Reason = fmt.Sprintf(
			"query %s is the off-topic control, but at least one pool envelope was not trustworthy (a call failure or a contract violation), so its emptiness cannot be asserted; those failures already gate the run",
			q.ID)
	case len(pools.nodes.RowVerdicts) > 0 || len(pools.facts.RowVerdicts) > 0:
		obs.Verdict = VerdictFlagged
		obs.Reason = fmt.Sprintf(
			"query %s expects no result at all, but the round returned rows for it; inspect the query text and the row_clusters recorded for both pools",
			q.ID)
	}
	addRoundObservation(r, obs)
}

// emptinessPoolKind names the pool whose stored content an empty envelope
// must be classified against. The retrieval round only builds pools from the
// two search tools, so anything other than the nodes tool reads the facts
// pool.
func emptinessPoolKind(tool string) PoolKind {
	if tool == graphtools.ToolNameSearchNodes {
		return PoolNodes
	}
	return PoolFacts
}

// observeEmptiness disambiguates an empty pool for a topical query. The
// empty_class value is the per-query trace of the extraction-loss trail (E28):
// extraction loss must never be visible only as a not-applicable count.
func observeEmptiness(r *run, q queryRow, pool *poolResult, view ingestionView) {
	obs := poolObservation(q, pool, "emptiness", TierOf(CheckQueryEmptiness))
	switch {
	case !view.gateRan:
		obs.Verdict = VerdictNotApplicable
		obs.Reason = fmt.Sprintf(
			"the %s pool returned no row for query %s (expected cluster %q), and the extraction gate never ran in this invocation, so the empty answer cannot be disambiguated; no empty_class is recorded without extraction evidence",
			pool.Tool, q.ID, q.Expect)
	case ClassifyEmptiness(emptinessPoolKind(pool.Tool), view.topicStored[q.Expect]) == EmptinessExtractionMissing:
		obs.Verdict = VerdictNotApplicable
		obs.Values["empty_class"] = "EXTRACTION-MISSING"
		obs.Reason = fmt.Sprintf(
			"cluster %q stored no content of the kind the %s pool reads at the extraction gate, so the empty %s pool for query %s is EXTRACTION-MISSING and excluded from relevance scoring; it is reported separately here and in the gate record",
			q.Expect, pool.Tool, pool.Tool, q.ID)
	default:
		obs.Verdict = VerdictFlagged
		obs.Values["empty_class"] = "RETRIEVAL-EMPTY"
		obs.Reason = fmt.Sprintf(
			"the %s pool has stored content of the kind it reads for cluster %q but returned nothing for query %s: this is a failed relevance expectation. LIMIT: partial extraction loss still classifies here - some cluster content of that kind is stored while the queried item may be among what was lost, so this proves only that the pool's kind stored something",
			pool.Tool, q.Expect, q.ID)
	}
	addRoundObservation(r, obs)
}

// observeRankGap records the envelope-derived rank distance between the best
// expected-cluster row and the best wrong-cluster row. Recorded, never
// thresholded and never flagged.
func observeRankGap(r *run, q queryRow, pool *poolResult) {
	gap := ComputeRankGap(pool.RowVerdicts)
	obs := poolObservation(q, pool, "rank-gap", TierRelevance)
	obs.Values["best_expected_rank"] = strconv.Itoa(gap.BestExpectedRank)
	obs.Values["best_wrong_rank"] = strconv.Itoa(gap.BestWrongRank)
	obs.Values["gap"] = strconv.Itoa(gap.Gap)
	obs.Values["defined"] = strconv.FormatBool(gap.Defined)
	addRoundObservation(r, obs)
}

// observeRowSummary records Decision 6's per-row deciding key plus the row
// verdict counts, in rank order. An unclusterable row reports the "none" key
// and the "-" cluster and is never guessed into a topic.
func observeRowSummary(r *run, q queryRow, pool *poolResult) {
	expected, wrong, unclusterable := 0, 0, 0
	clusters := make([]string, len(pool.Assignments))
	keys := make([]string, len(pool.Assignments))
	for i, verdict := range pool.RowVerdicts {
		switch verdict {
		case RowExpected:
			expected++
		case RowWrong:
			wrong++
		default:
			unclusterable++
		}
		assignment := pool.Assignments[i]
		clusters[i] = cmp.Or(assignment.Topic, "-")
		keys[i] = clusterKeyName(assignment.Key)
	}
	obs := poolObservation(q, pool, "rows", TierOf(CheckRowCluster))
	obs.Values["expected_rows"] = strconv.Itoa(expected)
	obs.Values["wrong_rows"] = strconv.Itoa(wrong)
	obs.Values["unclusterable_rows"] = strconv.Itoa(unclusterable)
	obs.Values["row_clusters"] = cmp.Or(strings.Join(clusters, ","), "-")
	obs.Values["row_keys"] = cmp.Or(strings.Join(keys, ","), "-")
	addRoundObservation(r, obs)
}

// observeScores records one observation per captured score row. A score is a
// measurement, never an expectation: no threshold exists to compare it against,
// and no absolute value is asserted anywhere in this file.
func observeScores(r *run, q queryRow, pool *poolResult) {
	for _, row := range pool.Scores {
		obs := poolObservation(q, pool, "scores", TierRelevance)
		obs.Values["channel"] = fmt.Sprintf("%s_%s", row.Tool, row.Method)
		obs.Values["candidate_count"] = strconv.Itoa(row.Count)
		obs.Values["score_min"] = strconv.FormatFloat(row.Min, 'g', -1, 64)
		obs.Values["score_max"] = strconv.FormatFloat(row.Max, 'g', -1, 64)
		obs.Values["cosine_converted"] = strconv.FormatBool(row.CosineConverted)
		obs.Values["has_threshold"] = strconv.FormatBool(row.HasThreshold)
		addRoundObservation(r, obs)
	}
}

// observeDuration records the sink-measured call duration. Search makes no model
// call, so this reflects the embedder and reranker only (FR-5); it carries no
// acceptance bound.
func observeDuration(r *run, q queryRow, pool *poolResult) {
	obs := poolObservation(q, pool, "duration", TierRelevance)
	obs.Values["duration_ms"] = strconv.FormatInt(pool.DurationMS, 10)
	addRoundObservation(r, obs)
}

// recordPoolMargin pairs one pool's recorded reranker exchanges with TASK-015's
// derivation: zero exchanges short-circuit (an empty candidate list makes no
// HTTP call), one derives, and more than one is an association ambiguity that
// must never be guessed at.
func recordPoolMargin(r *run, q queryRow, pool *poolResult, exchanges []trafficEntry, protocol string, anchors map[string][]string) {
	switch len(exchanges) {
	case 0:
		derivePoolMargin(r, q, pool, 0, nil, nil, protocol, anchors)
	case 1:
		derivePoolMargin(r, q, pool, 1,
			[]byte(exchanges[0].RequestBody), []byte(exchanges[0].ResponseBody), protocol, anchors)
	default:
		derivePoolMargin(r, q, pool, len(exchanges), nil, nil, protocol, anchors)
	}
}

// derivePoolMargin records the traffic-derived margin for one pool. The bodies
// come from ONE recorded exchange of the in-memory traffic log; error entries
// were already dropped by the caller.
//
// REASON CAVEAT: a derivation error reads as "could not derive" and is flagged
// as a finding (E20: dialect mismatch, coverage violation, or parse failure),
// never as a derived-and-unfavorable margin; a reader must not misread a parse
// failure as a relevance regression. A defined unfavorable gap is recorded
// evidence and carries no flag.
func derivePoolMargin(r *run, q queryRow, pool *poolResult, exchangeCount int, requestBody, responseBody []byte, protocol string, anchors map[string][]string) {
	obs := poolObservation(q, pool, "traffic-margin", TierRelevance)
	switch exchangeCount {
	case 0:
		pool.MarginNote = "no-rerank-candidates"
		obs.Verdict = VerdictNotApplicable
		obs.Reason = fmt.Sprintf(
			"the %s call for query %s recorded no reranker exchange: an empty candidate list short-circuits before any HTTP request, so there is no exchange to derive a margin from",
			pool.Tool, q.ID)
	case 1:
		if margin, err := DeriveTrafficMargin(protocol, requestBody, responseBody, q.Expect, anchors); err != nil {
			pool.MarginNote = "derivation-failed"
			obs.Verdict = VerdictFlagged
			obs.Reason = fmt.Sprintf(
				"could not derive the traffic-derived margin for query %s from the recorded %s exchange: %v; this is a derivation finding, not a measured relevance regression",
				q.ID, pool.Tool, err)
		} else {
			pool.Margin = &margin
			pool.MarginNote = "derived"
			obs.Values["dialect"] = string(margin.Dialect)
			obs.Values["defined"] = strconv.FormatBool(margin.Defined)
			if margin.Defined {
				obs.Values["best_expected"] = strconv.FormatFloat(margin.BestExpectedScore, 'g', -1, 64)
				obs.Values["best_wrong"] = strconv.FormatFloat(margin.BestWrongScore, 'g', -1, 64)
				obs.Values["margin_gap"] = strconv.FormatFloat(margin.Gap, 'g', -1, 64)
			}
		}
	default:
		pool.MarginNote = fmt.Sprintf("association-ambiguous:%d", exchangeCount)
		obs.Verdict = VerdictFlagged
		obs.Values["exchange_count"] = strconv.Itoa(exchangeCount)
		obs.Reason = fmt.Sprintf(
			"the %s call for query %s recorded %d reranker exchanges where at most one is expected, so the call-to-exchange association is ambiguous and no margin is derived; inspect the recorded reranker traffic",
			pool.Tool, q.ID, exchangeCount)
	}
	addRoundObservation(r, obs)
}

// scenarioSearchNonEmptiness evaluates the per-tool and union invariants
// (FR-22). CONTRACT tier: a tool that returned nothing all round fails even when
// the union is non-empty, because a union alone lets one live tool mask a dead
// one. A round that never ran is recorded not applicable.
func scenarioSearchNonEmptiness(ctx context.Context, r *run) error {
	if r.searchRound == nil || !r.searchRound.Ran {
		addRoundObservation(r, Observation{
			Scenario: scenarioNameSearchNonEmptiness,
			Tier:     TierOf(CheckNonEmptyUnion),
			Verdict:  VerdictNotApplicable,
			Reason:   "the retrieval round did not run in this invocation, so the non-emptiness invariants have no round to evaluate",
		})
		return nil
	}

	counts := RoundCounts{NodeRows: r.searchRound.NodeRows, FactRows: r.searchRound.FactRows}
	result := CheckNonEmptiness(counts)
	var failures []string
	for _, check := range []struct {
		pool   string
		kind   CheckKind
		passed bool
		rows   int
	}{
		{pool: "nodes", kind: CheckNonEmptyPerTool, passed: result.NodesNonEmpty, rows: counts.NodeRows},
		{pool: "facts", kind: CheckNonEmptyPerTool, passed: result.FactsNonEmpty, rows: counts.FactRows},
		{pool: "union", kind: CheckNonEmptyUnion, passed: result.UnionNonEmpty, rows: counts.NodeRows + counts.FactRows},
	} {
		obs := Observation{
			Scenario: scenarioNameSearchNonEmptiness,
			Tier:     TierOf(check.kind),
			Verdict:  VerdictPass,
			Values: map[string]string{
				"pool": check.pool,
				"rows": strconv.Itoa(check.rows),
			},
		}
		if !check.passed {
			obs.Verdict = VerdictFail
			obs.Reason = fmt.Sprintf(
				"the %s invariant failed: the round returned %d row(s) for it; a totally broken read path produces valid empty envelopes that every per-envelope check accepts, so inspect the recorded pools and the search wiring",
				check.pool, check.rows)
			failures = append(failures, check.pool)
		}
		addRoundObservation(r, obs)
	}
	if len(failures) > 0 {
		return fmt.Errorf(
			"search-non-emptiness: the retrieval round failed the %s invariant(s); each empty tool masks total retrieval loss behind valid envelopes, inspect the recorded pools and the search wiring, then rerun",
			strings.Join(failures, ","))
	}
	return nil
}

// scenarioSearchQueryDivergence evaluates FR-24 over the per-query row-UUID
// unions. CONTRACT tier: if the query argument stops reaching the seam, every
// query returns the same recency-ordered top-N while shape, cap, budget, and
// non-emptiness checks all pass. No qualifying differing-cluster pair (an
// all-empty round) is recorded not applicable rather than failed.
func scenarioSearchQueryDivergence(ctx context.Context, r *run) error {
	if r.searchRound == nil || !r.searchRound.Ran {
		addRoundObservation(r, Observation{
			Scenario: scenarioNameSearchDivergence,
			Tier:     TierOf(CheckQueryDivergenceKind),
			Verdict:  VerdictNotApplicable,
			Reason:   "the retrieval round did not run in this invocation, so query divergence has no round to evaluate",
		})
		return nil
	}

	obs := Observation{
		Scenario: scenarioNameSearchDivergence,
		Tier:     TierOf(CheckQueryDivergenceKind),
		Verdict:  VerdictPass,
		Values:   map[string]string{"queries": strconv.Itoa(len(r.searchRound.QuerySets))},
	}
	var err error
	switch CheckQueryDivergence(r.searchRound.QuerySets) {
	case DivergencePass:
		// A differing-cluster pair returned differing row-UUID sets.
	case DivergenceFail:
		obs.Verdict = VerdictFail
		obs.Reason = "differing-cluster queries returned identical non-empty row-UUID sets: the query argument is not reaching the retrieval seam, so the same recency-ordered results come back for every query; inspect the search wiring and rerun"
		err = fmt.Errorf("search-query-divergence: %s", obs.Reason)
	default:
		obs.Verdict = VerdictNotApplicable
		obs.Reason = "no qualifying pair of queries with differing expected clusters exists in this round (an all-empty round carries no divergence evidence), so divergence is not applicable"
	}
	addRoundObservation(r, obs)
	return err
}

// addRoundObservation appends one round observation through the frozen seam.
// A validation failure is reported on the record line and the round continues:
// every value here is built from single-token measurements, so a rejection is a
// harness defect, and aborting the whole round over one record would hide the
// rest of the evidence.
func addRoundObservation(r *run, o Observation) {
	if err := r.addObservation(o); err != nil {
		fmt.Printf("FAIL %s: could not record the round observation: %v\n", o.Scenario, err)
	}
}

// poolObservation starts one per-pool observation. The query, tool, and check
// values are what make a 32-pool record readable and re-derivable.
func poolObservation(q queryRow, pool *poolResult, check string, tier Tier) Observation {
	return Observation{
		Scenario: scenarioNameSearchRetrieval,
		Tier:     tier,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"query": q.ID,
			"tool":  pool.Tool,
			"check": check,
		},
	}
}

// clusterKeyName names the evidence that decided a row's cluster. An
// unclusterable row reports "none" and is never guessed into a topic.
func clusterKeyName(key ClusterKey) string {
	switch key {
	case KeyProvenance:
		return "provenance"
	case KeyAnchors:
		return "anchors"
	default:
		return "none"
	}
}

// classifyNodeRows resolves each node row's cluster from anchors in name and
// summary, in rank order: node results carry no episode provenance.
func classifyNodeRows(rows []envelope.NodeResult, expectedTopic string, anchors map[string][]string) []pooledRow {
	out := make([]pooledRow, len(rows))
	for i, row := range rows {
		assignment := KeyNodeRow(row, anchors)
		out[i] = pooledRow{UUID: row.UUID, Assignment: assignment, Verdict: ClassifyRow(assignment, expectedTopic)}
	}
	return out
}

// classifyFactRows resolves each fact row's cluster in rank order: episode
// provenance decides first, and anchors in the fact text and both endpoint
// names are the fallback TASK-012 owns.
func classifyFactRows(rows []envelope.FactResult, expectedTopic string, provenance map[string]string, anchors map[string][]string) []pooledRow {
	out := make([]pooledRow, len(rows))
	for i, row := range rows {
		assignment := KeyFactRow(row, provenance, anchors)
		out[i] = pooledRow{UUID: row.UUID, Assignment: assignment, Verdict: ClassifyRow(assignment, expectedTopic)}
	}
	return out
}

// appendedTail returns the elements both sources gained since the snapshot taken
// at len(before). The envelope sink and the score capture are append-only, so
// per-call association is the delta's tail and never a positional zip of two
// independent lists (INDEX R7).
func appendedTail[T any](before, after []T) []T {
	if len(after) <= len(before) {
		return nil
	}
	return after[len(before):]
}

// rerankExchanges filters a traffic-log delta down to the reranker exchanges one
// search call can be joined against. Error entries are skipped: they carry
// Status 0 and no response body, so there is no score set to parse.
func rerankExchanges(delta []trafficEntry) []trafficEntry {
	out := make([]trafficEntry, 0, len(delta))
	for _, entry := range delta {
		if entry.Direction != directionReranker {
			continue
		}
		if entry.Status == 0 || entry.ResponseBody == "" {
			continue
		}
		out = append(out, entry)
	}
	return out
}

// uuidUnion merges the two pools' row UUIDs into one identity set. Node and
// fact UUIDs are distinct populations, so the union is the query's row identity
// for the divergence check.
func uuidUnion(sets ...[]string) map[string]struct{} {
	out := make(map[string]struct{})
	for _, set := range sets {
		for _, uuid := range set {
			out[uuid] = struct{}{}
		}
	}
	return out
}

// ---------------------------------------------------------------------------
// Liveness proof (TASK-019): the injection override and the roster pin.
// ---------------------------------------------------------------------------

// impossibleCluster is the injected expected-cluster value. It is deliberately
// neither a topic key nor NONE, so no returned row can ever be keyed to it and
// every assigned row classifies as RowWrong.
const impossibleCluster = "injected-impossible-cluster"

// topicalQueryPrefix is the id prefix of the twelve topical fixture rows
// (q01..q12). The c1/c2 off-topic controls and the p1/p2 probes carry other
// prefixes, which is the shape that keeps them out of the eligible set.
const topicalQueryPrefix = "q"

// eligibleInjectionIDs lists the fixture query IDs a relevance demonstration may
// target. Only a TOPICAL query that normally returns correct-cluster rows
// qualifies, because only there does overriding the expectation produce a
// genuine relevance failure instead of a restatement of a designed-in empty
// answer:
//
//   - the c1/c2 controls expect NONE and return nothing by design;
//   - the p1/p2 probes are single-token smoke checks, not retrieval questions;
//   - q05/q11 are conditionally chain-wear-exempt, and while the anchor is
//     ABSENT their exemption is active: the round skips them, so injecting one
//     would yield no flagged row and prove nothing.
func eligibleInjectionIDs(queries []queryRow, chainWearPresent bool) []string {
	ids := make([]string, 0, len(queries))
	for _, q := range queries {
		if q.Expect == clusterNone {
			continue
		}
		if !strings.HasPrefix(q.ID, topicalQueryPrefix) {
			continue
		}
		if q.ChainWearExempt && !chainWearPresent {
			continue
		}
		ids = append(ids, q.ID)
	}
	return ids
}

// resolveInjectedExpectation returns the expected cluster for one query,
// honoring the injection option. An ineligible injection target is a loud
// contract error naming the option, the offending value, the eligible IDs, and
// the recovery; a silently ignored injection would make the demonstration
// vacuous. TASK-001 validated the single-token shape and delegated unknown-ID
// rejection here.
//
// The returned value is applied by the caller to a COPY of the query row used
// for verdict computation; it is never written back into the loaded fixture, so
// the corpus fingerprint stays stable across an injected run.
func resolveInjectedExpectation(queryID, labeledCluster, injectFailure string, eligibleIDs []string) (string, error) {
	if injectFailure == "" {
		return labeledCluster, nil
	}
	if !slices.Contains(eligibleIDs, injectFailure) {
		eligible := "none are eligible in this fixture"
		if len(eligibleIDs) > 0 {
			eligible = strings.Join(eligibleIDs, ",")
		}
		return "", fmt.Errorf(
			"--inject-failure %q is not an eligible injection target; eligible targets are: %s. Only a topical query that expects a real cluster and is not skipped by the active chain-wear exemption qualifies: the c1/c2 off-topic controls return nothing by design, the p1/p2 probes are single-token smoke checks, and q05/q11 are ineligible while the bike chain-wear fact is absent from the extraction gate. Pass one of the eligible IDs or clear the option, then rerun",
			injectFailure, eligible)
	}
	if injectFailure == queryID {
		return impossibleCluster, nil
	}
	return labeledCluster, nil
}

// rosterHeading is the fixed runbook heading the roster pin parses. The roster
// literal is HAND-AUTHORED in the runbook, never generated from the scenario
// table: a roster derived from the printing slice cannot fail and would make the
// pin vacuous.
const rosterHeading = "## Scenario roster"

// runbookRosterPath is the committed runbook, resolved from the repository root,
// which is the command's working directory.
const runbookRosterPath = "tests/graphtools-e2e/README.md"

// rosterRecovery is the recovery clause every roster-pin failure carries.
const rosterRecovery = "restore the ## Scenario roster table in tests/graphtools-e2e/README.md and run the command from the repository root"

// parseRunbookRoster extracts the Scenario column of the runbook's roster table,
// in order. It is pure given the file bytes, so the offline test parses the REAL
// committed literal. Every defect (missing heading, no table, no Scenario
// column, no rows) is an error with a recovery clause, never an empty roster: a
// parser that returned nothing on a broken runbook would turn the pin into a
// silent pass.
func parseRunbookRoster(content []byte) ([]string, error) {
	lines := strings.Split(string(content), "\n")

	start := -1
	for i, line := range lines {
		if strings.TrimSpace(line) == rosterHeading {
			start = i + 1
			break
		}
	}
	if start < 0 {
		return nil, fmt.Errorf(
			"the runbook has no %q heading, so the committed roster cannot be read; %s and rerun",
			rosterHeading, rosterRecovery)
	}

	// The heading is followed by a blank line and an HTML comment before the
	// table, so skip both rather than stopping at the first blank line.
	header := -1
	inComment := false
	for i := start; i < len(lines); i++ {
		trimmed := strings.TrimSpace(lines[i])
		if inComment {
			inComment = !strings.Contains(trimmed, "-->")
			continue
		}
		switch {
		case trimmed == "":
			continue
		case strings.HasPrefix(trimmed, "<!--"):
			inComment = !strings.Contains(trimmed, "-->")
			continue
		case strings.HasPrefix(trimmed, "|"):
			header = i
		}
		break
	}
	if header < 0 {
		return nil, fmt.Errorf(
			"the %q heading is not followed by a markdown table, so the committed roster cannot be read; %s and rerun",
			rosterHeading, rosterRecovery)
	}

	// Parse BY HEADER NAME: the literal's first column is the row number, so a
	// positional read would return "1", "2", ... instead of scenario names.
	column := -1
	for i, cell := range tableCells(lines[header]) {
		if cell == "Scenario" {
			column = i
			break
		}
	}
	if column < 0 {
		return nil, fmt.Errorf(
			"the first table row under %q has no Scenario column (cells: %s); %s and rerun",
			rosterHeading, strings.Join(tableCells(lines[header]), ","), rosterRecovery)
	}

	names := make([]string, 0, len(lines)-header)
	for i := header + 1; i < len(lines); i++ {
		if !strings.HasPrefix(strings.TrimSpace(lines[i]), "|") {
			// The table body ended; anything after it belongs to another section.
			break
		}
		row := tableCells(lines[i])
		if isSeparatorRow(row) {
			continue
		}
		if column >= len(row) || row[column] == "" {
			return nil, fmt.Errorf(
				"runbook line %d has %d cell(s) and no value in the Scenario column %d; %s and rerun",
				i+1, len(row), column, rosterRecovery)
		}
		names = append(names, row[column])
	}
	if len(names) == 0 {
		return nil, fmt.Errorf(
			"the %q table has no scenario rows, and pinning an empty roster would compare nothing; %s and rerun",
			rosterHeading, rosterRecovery)
	}
	return names, nil
}

// tableCells splits one markdown table row into its trimmed cells.
func tableCells(line string) []string {
	trimmed := strings.TrimSpace(line)
	trimmed = strings.TrimPrefix(trimmed, "|")
	trimmed = strings.TrimSuffix(trimmed, "|")
	cells := strings.Split(trimmed, "|")
	for i, cell := range cells {
		cells[i] = strings.TrimSpace(cell)
	}
	return cells
}

// isSeparatorRow reports whether a row is the |---|---| separator: every cell is
// dashes with optional alignment colons.
func isSeparatorRow(cells []string) bool {
	for _, cell := range cells {
		if cell == "" || strings.Trim(cell, "-:") != "" {
			return false
		}
	}
	return len(cells) > 0
}

// compareRoster compares the committed literal against the table that drives
// printing. Count, order, and names must all agree; any difference is a contract
// failure listing what is missing from each side and where the order diverges.
// Two empty rosters are drift, not agreement: a comparison that passes on empty
// is exactly the vacuous pass the pin exists to prevent.
func compareRoster(expected, observed []string) error {
	if len(expected) == 0 || len(observed) == 0 {
		return fmt.Errorf(
			"the roster comparison got an empty roster (literal %d name(s), table %d), so it would prove nothing; %s and rerun",
			len(expected), len(observed), rosterRecovery)
	}

	inExpected := make(map[string]bool, len(expected))
	for _, name := range expected {
		inExpected[name] = true
	}
	inObserved := make(map[string]bool, len(observed))
	for _, name := range observed {
		inObserved[name] = true
	}

	missingFromTable := make([]string, 0, len(expected))
	for _, name := range expected {
		if !inObserved[name] {
			missingFromTable = append(missingFromTable, name)
		}
	}
	missingFromLiteral := make([]string, 0, len(observed))
	for _, name := range observed {
		if !inExpected[name] {
			missingFromLiteral = append(missingFromLiteral, name)
		}
	}
	firstOrderDiff := -1
	for i := range min(len(expected), len(observed)) {
		if expected[i] != observed[i] {
			firstOrderDiff = i
			break
		}
	}
	if len(missingFromTable) == 0 && len(missingFromLiteral) == 0 && firstOrderDiff < 0 {
		return nil
	}

	// A pure reordering has no missing name on either side, so name the first
	// divergent position instead of leaving the operator to diff by hand.
	orderNote := ""
	if firstOrderDiff >= 0 {
		orderNote = fmt.Sprintf(
			"first order difference at position %d (literal %q, table %q); ",
			firstOrderDiff, expected[firstOrderDiff], observed[firstOrderDiff])
	}
	return fmt.Errorf(
		"the runbook roster does not match the scenario table (literal %d name(s), table %d); in the table but not in the literal: [%s]; in the literal but not in the table: [%s]; %supdate the %q table so it reproduces the scenario table exactly, then rerun",
		len(expected), len(observed),
		strings.Join(missingFromLiteral, ","), strings.Join(missingFromTable, ","),
		orderNote, rosterHeading)
}

// scenarioRosterPin compares the scenario table that drives printing against the
// independent committed literal in the runbook. It is the LAST table entry, so
// it always observes the complete roster.
//
// FILTER EXEMPTION: r.filtered (set once in main Step 8) decides WHETHER the pin
// compares; it must never change WHAT it compares. On a filtered run the
// comparison is skipped and recorded not-applicable. The observed side is always
// the full scenario table, never the selected subset: comparing a subset against
// the full literal would fail every filtered run for a reason that has nothing
// to do with roster drift.
func scenarioRosterPin(ctx context.Context, r *run) error {
	if r.filtered {
		return r.addObservation(Observation{
			Scenario: scenarioNameRosterPin,
			Tier:     TierContract,
			Verdict:  VerdictNotApplicable,
			Reason:   "filtered run; roster pin applies to unfiltered runs only",
		})
	}

	content, err := os.ReadFile(runbookRosterPath)
	if err != nil {
		return fmt.Errorf(
			"cannot read the runbook %q: %v; the pin reads the committed roster from the repository root, so run the command from there and rerun",
			runbookRosterPath, err)
	}
	expected, err := parseRunbookRoster(content)
	if err != nil {
		return err
	}

	table := scenarioTable(r)
	observed := make([]string, 0, len(table))
	for _, sc := range table {
		observed = append(observed, sc.name)
	}
	if err := compareRoster(expected, observed); err != nil {
		return err
	}
	return r.addObservation(Observation{
		Scenario: scenarioNameRosterPin,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values:   map[string]string{"count": strconv.Itoa(len(observed))},
	})
}
