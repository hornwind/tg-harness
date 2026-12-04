// Mutation scenarios (TASK-016): the write/delete verification phase. Six
// scenarios drive add_triplet, delete_entity_edge, delete_entity_node,
// delete_episode, and the get_episodes limit handling through their real Call
// entry point, then assert the resulting graph state directly on TASK-008's
// verification connection and, where a tool can surface it, at the tool
// surface. Every mutation seam is synchronous, so the permanent scheduling
// stop taken after ingestion does not affect this phase.
//
// Two source-verified corrections drive the expectations here:
//   - A removal with ZERO surviving nodes reports summary_refresh=complete
//     (there is no summary leg to run), while a survivor that keeps a prior
//     summary reports stale-kept. The harness therefore derives the expected
//     state from the MEASURED survivor structure instead of assuming which
//     branch a removal takes.
//   - add_triplet writes an EPISODE-LESS fact. get_episode_entities keys on
//     episode UUIDs, so it cannot return that fact no matter what is asked;
//     the triplet's tool-surface visibility is checked through
//     search_memory_facts, and its existence is asserted directly in the
//     database (edge plus endpoints, group-scoped Cypher).
//
// The E26 envelope sink (envelopeSink/envelopeRecord/callTool) is CONSUMED
// from scenarios_contract.go; nothing here redefines or bypasses it.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/neo4j/neo4j-go-driver/v5/neo4j"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/graphmemory"
)

// Scenario names. They are part of the stable roster the independent roster
// pin compares, so each is declared once and referenced by the scenario table.
const (
	scenarioNameMutateTriplet          = "mutate-triplet"
	scenarioNameMutateEdgeDelete       = "mutate-edge-delete"
	scenarioNameMutateNodeDelete       = "mutate-node-delete"
	scenarioNameMutateEpisodeDelete    = "mutate-episode-delete"
	scenarioNameMutateEpisodeLimits    = "mutate-episode-limits"
	scenarioNameMutatePostDeleteSearch = "mutate-post-delete-search"
)

// Mutation fixture names. Deliberately synthetic and disjoint from the corpus
// topics so the triplet can never merge with an extracted entity (SEC-7).
const (
	tripletSourceName = "Zephyr Probe"
	tripletTargetName = "Halcyon Relay"
	tripletEdgeName   = "calibrates"
	tripletFactText   = "Zephyr Probe calibrates Halcyon Relay during the verification run"
	// anchorEdgeName/anchorFactText/anchorTargetName name the SECOND triplet,
	// which anchors one node of the kept-prior episode so that node survives
	// its deletion on the retained RELATES_TO edge.
	anchorEdgeName   = "anchors"
	anchorFactText   = "The anchored entity participates in the verification anchor fact"
	anchorTargetName = "Meridian Keystone"
)

// episodeLimitOmitted is the pure limit-window helper's sentinel for an
// omitted limit. It is never a value the tool accepts: the tool rejects any
// present limit below one before the shaper sees it.
const episodeLimitOmitted = -1

// mutateState carries the mutation phase's working set between scenarios. It
// lives on run as the additive field r.mutationState and is initialized before
// the scenario table, so a filtered run never sees a nil pointer here.
type mutateState struct {
	tripletEdgeUUID   string // retained edge_uuid from the disposable add_triplet
	tripletSourceUUID string // support-free after the edge deletion -> deletable
	tripletTargetUUID string // still exists at node-delete time -> cross-scope probe
	anchorEdgeUUID    string // the kept-prior anchor fact (NEVER deleted here)
	anchorNodeUUID    string // the kept-episode node the anchor retains
	anchorNodeName    string // its stored name, passed back as source_node_name
	anchorTargetUUID  string // the anchor fact's fresh target -> fact-supported refusal
	anchorSummary     string // anchor node's prior summary, read before deletion
	soloEpisodeUUID   string // deleted with zero survivors in the common case
	keptEpisodeUUID   string // deleted with the anchored survivor -> stale-kept
	soloNodeUUIDs     []string
	keptNodeUUIDs     []string
	deletedFactUUIDs  []string // solely-supported facts of the deleted episodes
	deletedNodeUUIDs  []string // nodes of the deleted episodes that are now gone
}

// survivorFacts is one survivor's DB-OBSERVABLE structure. There is
// deliberately no rebuild-failure field: whether a model rebuild failed is not
// observable from the database, and back-filling it from the returned
// summary_refresh state would derive the expectation from the value being
// asserted. For a survivor with RemainingMentioners > 0 the rebuild outcome is
// UNKNOWN.
type survivorFacts struct {
	RemainingMentioners int  // distinct episodes still mentioning the survivor
	PriorSummaryEmpty   bool // the survivor's stored summary is empty
}

// refreshExpectation separates what the harness can ASSERT from what is a
// recorded FINDING. Assertable is the state required when no rebuild failed.
// IncompleteIsFinding is true when a mentioner>0 survivor exists: its rebuild
// may fail unobservably, so the matching incomplete-family state is a flagged
// finding, not a contract failure.
type refreshExpectation struct {
	Assertable          string
	IncompleteIsFinding bool
}

// expectedRefreshState derives the expectation from the measured survivor
// structure. Pure: no I/O.
//
//	zero survivors            -> complete, no finding
//	kept-prior, no rebuild    -> stale-kept, no finding (no model call runs)
//	kept-prior plus a rebuild -> stale-kept, rebuild may leave a finding
//	no kept-prior, a rebuild  -> complete, rebuild may leave a finding
//	no kept-prior, no rebuild -> complete, no finding
func expectedRefreshState(survivors []survivorFacts) refreshExpectation {
	keptPrior := false
	hasRebuild := false
	for _, survivor := range survivors {
		if survivor.RemainingMentioners > 0 {
			hasRebuild = true
			continue
		}
		if !survivor.PriorSummaryEmpty {
			keptPrior = true
		}
	}
	if keptPrior {
		return refreshExpectation{
			Assertable:          string(graphmemory.SummaryRefreshStaleKept),
			IncompleteIsFinding: hasRebuild,
		}
	}
	return refreshExpectation{
		Assertable:          string(graphmemory.SummaryRefreshComplete),
		IncompleteIsFinding: hasRebuild,
	}
}

// incompleteFamilyState is the incomplete-family state that may legitimately
// accompany the assertable state: stale-and-incomplete pairs with stale-kept,
// incomplete-or-unknown pairs with complete.
func (e refreshExpectation) incompleteFamilyState() string {
	if e.Assertable == string(graphmemory.SummaryRefreshStaleKept) {
		return string(graphmemory.SummaryRefreshStaleAndIncomplete)
	}
	return string(graphmemory.SummaryRefreshIncompleteOrUnknown)
}

// expectedOutcomeForRefresh is the delete_episode outcome pairing: completed
// exactly when the refresh is complete, completed-with-warning otherwise. The
// two envelope fields are separate and are never conflated.
func expectedOutcomeForRefresh(state string) string {
	if state == string(graphmemory.SummaryRefreshComplete) {
		return string(graphmemory.OutcomeCompleted)
	}
	return string(graphmemory.OutcomeCompletedWithWarning)
}

// limitListingArgs builds a get_episodes limit argument object, adding the
// corpus's covering upper bound when it declares one. Without a declared bound
// the object is the exact literal the scenario has always sent, so an undated
// corpus sees byte-identical calls.
func limitListingArgs(limit *int, before string) string {
	switch {
	case limit == nil && before == "":
		return "{}"
	case limit == nil:
		return fmt.Sprintf(`{"before":%q}`, before)
	case before == "":
		return fmt.Sprintf(`{"limit":%d}`, *limit)
	default:
		return fmt.Sprintf(`{"limit":%d,"before":%q}`, *limit, before)
	}
}

// expectedEpisodeWindow computes the get_episodes expectations from the
// INDEPENDENTLY counted present episode set and the effective configuration.
// It mirrors the shaping layer: an omitted limit uses the configured default,
// a present limit is clamped to the hard cap, and truncation reports a request
// the clamp shortened. Invalid limits (zero, negative) are rejected by the
// tool before this computation and never reach it.
func expectedEpisodeWindow(present, defaultLimit, maxLimit, requested int) (count int, truncated bool) {
	window := defaultLimit
	want := requested
	switch {
	case requested == episodeLimitOmitted:
		want = window
	case requested > 0:
		window = min(requested, maxLimit)
	}
	return min(present, window), want > window
}

// scenarioMutateTriplet covers the triplet write and its tool-surface
// visibility, and constructs the anchor triplet the episode-delete scenario
// needs. Both triplets are created here because the node-delete scenario runs
// before episode-delete and already needs the anchor edge for its
// fact-supported refusal.
func scenarioMutateTriplet(ctx context.Context, r *run) error {
	const scenario = scenarioNameMutateTriplet
	if r.ingest == nil || len(r.ingest.order) == 0 {
		return noSubmittedEpisodesError(scenario)
	}
	primary := r.fixture.RunChats.Primary
	pctx := scopeContext(ctx, primary)
	group := groupKey(primary)
	driver, database := r.stack.verifyDriver, r.stack.verifyDatabase
	m := r.mutationState

	solo, kept, err := selectDeletionEpisodes(r)
	if err != nil {
		return fmt.Errorf("%s cannot select the two deletion episodes: %v; the episode-delete scenario needs two episodes that produced entity nodes — inspect the extraction gate observations and rerun", scenario, err)
	}
	soloView, err := readEpisodeEntities(pctx, r, solo)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	keptView, err := readEpisodeEntities(pctx, r, kept)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	m.soloEpisodeUUID = solo
	m.keptEpisodeUUID = kept
	m.soloNodeUUIDs = uniqueUUIDs(nodeUUIDsOf(soloView))
	m.keptNodeUUIDs = uniqueUUIDs(nodeUUIDsOf(keptView))
	if len(m.soloNodeUUIDs) == 0 || len(m.keptNodeUUIDs) == 0 {
		return fmt.Errorf(
			"%s: episode %s produced %d node(s) and episode %s produced %d node(s) through get_episode_entities, but the deletion scenarios need at least one node from each; extraction reported nodes for both, so the association read and the extraction gate disagree — inspect both replies and rerun",
			scenario, solo, len(m.soloNodeUUIDs), kept, len(m.keptNodeUUIDs))
	}
	anchor, err := selectAnchorNode(keptView)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	m.anchorNodeUUID = anchor.UUID
	m.anchorNodeName = anchor.Name
	m.anchorSummary = anchor.Summary

	tripletArgs := tripletCallArgs{
		SourceNodeName: tripletSourceName,
		EdgeName:       tripletEdgeName,
		Fact:           tripletFactText,
		TargetNodeName: tripletTargetName,
	}
	first, err := callTriplet(pctx, r, tripletArgs, "disposable")
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if err := requireCompletedTriplet(first, "disposable"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	m.tripletEdgeUUID = first.EdgeUUID
	m.tripletSourceUUID = first.SourceNodeUUID
	m.tripletTargetUUID = first.TargetNodeUUID
	if m.tripletSourceUUID == "" || m.tripletTargetUUID == "" {
		return fmt.Errorf(
			"%s: the disposable triplet envelope reports source_node_uuid=%q and target_node_uuid=%q, but both must name the resolved entities; without them the node-deletion scenario cannot probe the permitted and cross-scope paths — inspect the envelope and rerun",
			scenario, m.tripletSourceUUID, m.tripletTargetUUID)
	}
	if m.tripletSourceUUID == m.tripletTargetUUID {
		return fmt.Errorf(
			"%s: add_triplet resolved the source and the target to the same entity %s; the disposable triplet must join two distinct entities or every later node-deletion assertion is meaningless — inspect entity resolution and rerun",
			scenario, m.tripletSourceUUID)
	}

	if err := requireEdgePresent(ctx, driver, database, group, m.tripletEdgeUUID, "the disposable triplet acknowledged a retained edge"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if err := requireNodePresent(ctx, driver, database, group, m.tripletSourceUUID, "the disposable triplet acknowledged its source endpoint"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if err := requireNodePresent(ctx, driver, database, group, m.tripletTargetUUID, "the disposable triplet acknowledged its target endpoint"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}

	// The repeat assertion is the direct evidence that model-backed
	// deduplication resolved to the retained fact instead of storing a second
	// edge. It applies only because the first call completed: a retry after an
	// unknown outcome is explicitly not idempotent.
	repeat, err := callTriplet(pctx, r, tripletArgs, "repeated")
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if err := requireCompletedTriplet(repeat, "repeated"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if repeat.EdgeUUID != first.EdgeUUID {
		return fmt.Errorf(
			"%s: repeating the identical add_triplet call returned edge_uuid %s where the first call returned %s; deduplication created a second fact instead of resolving to the retained one — inspect the fact-dedup path and rerun",
			scenario, repeat.EdgeUUID, first.EdgeUUID)
	}

	anchorTriplet, err := callTriplet(pctx, r, tripletCallArgs{
		SourceNodeName: m.anchorNodeName,
		EdgeName:       anchorEdgeName,
		Fact:           anchorFactText,
		TargetNodeName: anchorTargetName,
		SourceNodeUUID: m.anchorNodeUUID,
	}, "anchor")
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if err := requireCompletedTriplet(anchorTriplet, "anchor"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if anchorTriplet.SourceNodeUUID != m.anchorNodeUUID {
		return fmt.Errorf(
			"%s: the anchor triplet resolved its source to %s where %s was supplied; the anchor must retain the kept episode's node or it cannot carry that node through the deletion — inspect entity resolution and rerun",
			scenario, anchorTriplet.SourceNodeUUID, m.anchorNodeUUID)
	}
	m.anchorEdgeUUID = anchorTriplet.EdgeUUID
	m.anchorTargetUUID = anchorTriplet.TargetNodeUUID
	if m.anchorTargetUUID == "" {
		return fmt.Errorf(
			"%s: the anchor triplet envelope carries no target_node_uuid, so the fact-supported refusal has no probe; inspect the envelope and rerun",
			scenario)
	}

	// The triplet fact is EPISODE-LESS by construction, so episode-keyed reads
	// cannot surface it. The fact search is the only tool that can, and its
	// rows are the tool-surface visibility evidence; the database assertion
	// above is the existence proof.
	visibleRaw, err := searchWithTool(pctx, r, graphtools.ToolNameSearchMemoryFacts, tripletFactText)
	if err != nil {
		return fmt.Errorf("%s: the triplet visibility search failed: %v; the relationship cannot be confirmed visible at the tool surface — inspect the search path and rerun", scenario, err)
	}
	visibleRows, err := CheckAndDecodeFacts(visibleRaw, envelopeCapsFromSearch(r.cfg.GetGraphMemoryConfig().Search))
	if err != nil {
		return fmt.Errorf("%s: the triplet visibility search returned an envelope that violates the fact contract: %v; inspect the verbatim envelope in the evidence record and rerun", scenario, err)
	}
	visible := slices.ContainsFunc(visibleRows, func(row envelope.FactResult) bool {
		return row.UUID == m.tripletEdgeUUID
	})
	if !visible {
		var visibleEnvelope envelope.FactEnvelope
		visibleTruncated := json.Unmarshal([]byte(visibleRaw), &visibleEnvelope) == nil && visibleEnvelope.Truncated
		return fmt.Errorf(
			"%s: the retained triplet edge %s is absent from the %d fact rows returned for its own text; the fact exists in the database but is not surfaceable through search_memory_facts (truncated=%t) — inspect the retrieval path and rerun",
			scenario, m.tripletEdgeUUID, len(visibleRows), visibleTruncated)
	}

	return recordMutationObservation(r, Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"edge_uuid":            m.tripletEdgeUUID,
			"repeat_stable":        "true",
			"nodes_saved":          strconv.Itoa(first.Affected.NodesSaved),
			"edges_saved":          strconv.Itoa(first.Affected.EdgesSaved),
			"anchor_edge_uuid":     m.anchorEdgeUUID,
			"anchor_node_uuid":     m.anchorNodeUUID,
			"anchor_prior_summary": summaryPresence(m.anchorSummary),
			"fact_visible":         "true",
			"solo_episode":         solo,
			"kept_episode":         kept,
			"truncated":            strconv.FormatBool(first.Truncated || anchorTriplet.Truncated),
		},
	})
}

// scenarioMutateEdgeDelete covers edge deletion: the cross-scope probe runs
// FIRST, while the row still exists, so a zero count is evidence rather than a
// tautology.
func scenarioMutateEdgeDelete(ctx context.Context, r *run) error {
	const scenario = scenarioNameMutateEdgeDelete
	m := r.mutationState
	if m.tripletEdgeUUID == "" {
		return mutationPreconditionError(scenario, "the disposable triplet edge UUID")
	}
	primary := r.fixture.RunChats.Primary
	pctx := scopeContext(ctx, primary)
	secondaryCtx := scopeContext(ctx, r.fixture.RunChats.Secondary)
	group := groupKey(primary)
	driver, database := r.stack.verifyDriver, r.stack.verifyDatabase

	before, err := cypherCountValue(ctx, driver, database, "RELATES_TO-edge", relatesToCountCypher, map[string]any{"group": group})
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	survivingEdge, err := cypherAnyRelatesToUUID(ctx, driver, database, group, m.tripletEdgeUUID)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	edgePayload, err := json.Marshal(edgeDeleteCallArgs{EdgeUUID: m.tripletEdgeUUID})
	if err != nil {
		return fmt.Errorf("%s: the delete_entity_edge arguments could not be encoded: %v; this is a harness defect, inspect the call site and rerun", scenario, err)
	}
	args := string(edgePayload)

	crossRaw, err := callTool(secondaryCtx, r, graphtools.ToolNameDeleteEntityEdge, args)
	if err != nil {
		return fmt.Errorf("%s: the cross-scope delete_entity_edge call failed under the secondary chat %d: %v; a successful zero-deletion reply is the isolation evidence and a failed call is not — inspect the failure and rerun", scenario, r.fixture.RunChats.Secondary, err)
	}
	crossCount, err := decodeDeleteCount(crossRaw)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if crossCount != 0 {
		return fmt.Errorf(
			"%s: deleting the primary group's edge %s under the secondary chat %d reported %d deletion(s), want zero; the deletion seam must be group-scoped — inspect how the tool derives the group and rerun",
			scenario, m.tripletEdgeUUID, r.fixture.RunChats.Secondary, crossCount)
	}
	if err := requireEdgePresent(ctx, driver, database, group, m.tripletEdgeUUID, "the cross-scope probe must leave the primary group's row intact"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}

	primaryRaw, err := callTool(pctx, r, graphtools.ToolNameDeleteEntityEdge, args)
	if err != nil {
		return fmt.Errorf("%s: the primary delete_entity_edge call failed: %v; inspect the failure and rerun", scenario, err)
	}
	primaryCount, err := decodeDeleteCount(primaryRaw)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if primaryCount != 1 {
		return fmt.Errorf(
			"%s: deleting the existing edge %s under its own group reported %d deletion(s), want exactly one; an existing row must delete once — inspect the deletion seam and rerun",
			scenario, m.tripletEdgeUUID, primaryCount)
	}
	repeatRaw, err := callTool(pctx, r, graphtools.ToolNameDeleteEntityEdge, args)
	if err != nil {
		return fmt.Errorf("%s: the repeated delete_entity_edge call failed: %v; the retry is idempotent and must answer with a count, so a failed call is a defect — inspect it and rerun", scenario, err)
	}
	repeatCount, err := decodeDeleteCount(repeatRaw)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if repeatCount != 0 {
		return fmt.Errorf(
			"%s: repeating the delete of edge %s reported %d deletion(s), want zero; the operation is idempotent and a repeated deletion proves it removed more than one row — inspect the deletion seam and rerun",
			scenario, m.tripletEdgeUUID, repeatCount)
	}
	if err := requireEdgeAbsent(ctx, driver, database, group, m.tripletEdgeUUID, "the deletion acknowledged the edge's removal"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if err := requireEdgePresent(ctx, driver, database, group, survivingEdge, "the deletion must remove exactly one row"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	after, err := cypherCountValue(ctx, driver, database, "RELATES_TO-edge", relatesToCountCypher, map[string]any{"group": group})
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if after != before-1 {
		return fmt.Errorf(
			"%s: the group held %d RELATES_TO edge(s) before the deletion and %d after, want exactly one fewer; the deletion removed %d row(s) instead of one — inspect the deletion seam and rerun",
			scenario, before, after, before-after)
	}

	return recordMutationObservation(r, Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"edge_uuid":         m.tripletEdgeUUID,
			"cross_scope_count": strconv.Itoa(crossCount),
			"primary_count":     strconv.Itoa(primaryCount),
			"repeat_count":      strconv.Itoa(repeatCount),
			"relates_before":    strconv.FormatInt(before, 10),
			"relates_after":     strconv.FormatInt(after, 10),
			"surviving_edge":    survivingEdge,
		},
	})
}

// scenarioMutateNodeDelete covers node deletion: both support refusals, the
// permitted deletion of the now support-free triplet source, the idempotent
// repeat, and the cross-scope probe against a row that still exists.
func scenarioMutateNodeDelete(ctx context.Context, r *run) error {
	const scenario = scenarioNameMutateNodeDelete
	m := r.mutationState
	if m.anchorTargetUUID == "" || m.tripletSourceUUID == "" || m.tripletTargetUUID == "" {
		return mutationPreconditionError(scenario, "the anchor target and the disposable triplet endpoints")
	}
	primary := r.fixture.RunChats.Primary
	pctx := scopeContext(ctx, primary)
	group := groupKey(primary)
	driver, database := r.stack.verifyDriver, r.stack.verifyDatabase

	// Fact-supported refusal: the anchor fact still touches this endpoint, and
	// the endpoint carries no episode attribution, so the RELATES_TO support is
	// the blocking condition.
	factArgs, err := marshalNodeUUIDArg(m.anchorTargetUUID)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	_, factRefusal := callTool(pctx, r, graphtools.ToolNameDeleteEntityNode, factArgs)
	if factRefusal == nil {
		return fmt.Errorf(
			"%s: deleting node %s succeeded, but the anchor RELATES_TO edge still touches it, so the fact-support refusal did not fire — inspect the node-removal support check and rerun",
			scenario, m.anchorTargetUUID)
	}
	if err := assertRefusalCause(factRefusal, m.anchorTargetUUID, "delete those facts first and retry", "RELATES_TO support", "RELATES_TO fact relationship"); err != nil {
		return fmt.Errorf("%s: the fact-supported refusal %v", scenario, err)
	}
	if err := requireNodePresent(ctx, driver, database, group, m.anchorTargetUUID, "a refused node deletion must leave the node untouched"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}

	attributedNode, err := nodeOfSurvivingEpisode(pctx, r)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	attributedArgs, err := marshalNodeUUIDArg(attributedNode)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	_, attributedRefusal := callTool(pctx, r, graphtools.ToolNameDeleteEntityNode, attributedArgs)
	if attributedRefusal == nil {
		return fmt.Errorf(
			"%s: deleting node %s succeeded, but a stored episode still mentions it, so the episode-attribution refusal did not fire — inspect the node-removal support check and rerun",
			scenario, attributedNode)
	}
	if err := assertRefusalCause(attributedRefusal, attributedNode, "delete the episodes that mention it first and retry", "episode-mention", "stored episode still mentions it"); err != nil {
		return fmt.Errorf("%s: the episode-attributed refusal %v", scenario, err)
	}
	if err := requireNodePresent(ctx, driver, database, group, attributedNode, "a refused node deletion must leave the node untouched"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}

	// Permitted deletion: the edge-deletion scenario already removed the only
	// edge touching the triplet source, and add_triplet stores no episode, so
	// the node is support-free.
	sourceArgs, err := marshalNodeUUIDArg(m.tripletSourceUUID)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	deletedRaw, err := callTool(pctx, r, graphtools.ToolNameDeleteEntityNode, sourceArgs)
	if err != nil {
		return fmt.Errorf("%s: deleting the support-free triplet source %s failed: %v; the node has no remaining support, so a failure means the support check over-refuses — inspect it and rerun", scenario, m.tripletSourceUUID, err)
	}
	deletedCount, err := decodeDeleteCount(deletedRaw)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if deletedCount != 1 {
		return fmt.Errorf(
			"%s: deleting the support-free node %s reported %d deletion(s), want exactly one; an existing support-free row must delete once — inspect the deletion seam and rerun",
			scenario, m.tripletSourceUUID, deletedCount)
	}
	if err := requireNodeAbsent(ctx, driver, database, group, m.tripletSourceUUID, "the deletion acknowledged the node's removal"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	repeatRaw, err := callTool(pctx, r, graphtools.ToolNameDeleteEntityNode, sourceArgs)
	if err != nil {
		return fmt.Errorf("%s: the repeated delete_entity_node call for node %s failed: %v; the operation is idempotent, so an error on the retry is a defect — inspect it and rerun", scenario, m.tripletSourceUUID, err)
	}
	repeatCount, err := decodeDeleteCount(repeatRaw)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if repeatCount != 0 {
		return fmt.Errorf(
			"%s: repeating the delete of node %s reported %d deletion(s), want zero; the operation is idempotent — inspect the deletion seam and rerun",
			scenario, m.tripletSourceUUID, repeatCount)
	}

	// Cross-scope probe against the still-existing target node.
	secondaryCtx := scopeContext(ctx, r.fixture.RunChats.Secondary)
	crossArgs, err := marshalNodeUUIDArg(m.tripletTargetUUID)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	crossRaw, err := callTool(secondaryCtx, r, graphtools.ToolNameDeleteEntityNode, crossArgs)
	if err != nil {
		return fmt.Errorf("%s: the cross-scope delete_entity_node call failed under the secondary chat %d: %v; a successful zero-deletion reply is the isolation evidence and a failed call is not — inspect the failure and rerun", scenario, r.fixture.RunChats.Secondary, err)
	}
	crossCount, err := decodeDeleteCount(crossRaw)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if crossCount != 0 {
		return fmt.Errorf(
			"%s: deleting the primary group's node %s under the secondary chat %d reported %d deletion(s), want zero; the deletion seam must be group-scoped — inspect how the tool derives the group and rerun",
			scenario, m.tripletTargetUUID, r.fixture.RunChats.Secondary, crossCount)
	}
	if err := requireNodePresent(ctx, driver, database, group, m.tripletTargetUUID, "the cross-scope probe must leave the primary group's node intact"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}

	return recordMutationObservation(r, Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"fact_supported_refusal":     "true",
			"episode_attributed_refusal": "true",
			"deleted":                    strconv.Itoa(deletedCount),
			"repeat_deleted":             strconv.Itoa(repeatCount),
			"cross_scope_deleted":        strconv.Itoa(crossCount),
			"deleted_node":               m.tripletSourceUUID,
			"surviving_node":             m.tripletTargetUUID,
		},
	})
}

// scenarioMutateEpisodeDelete covers the two constructible summary-refresh
// branches and the provenance and structural cleanup. The expected state is
// always derived from the MEASURED survivor structure: a removal with zero
// survivors is complete because there is no summary leg; a survivor with zero
// remaining mentioning episodes and a non-empty prior summary keeps that
// summary and yields stale-kept, with no model call on that path.
func scenarioMutateEpisodeDelete(ctx context.Context, r *run) error {
	const scenario = scenarioNameMutateEpisodeDelete
	m := r.mutationState
	if m.soloEpisodeUUID == "" || m.keptEpisodeUUID == "" || m.anchorEdgeUUID == "" {
		return mutationPreconditionError(scenario, "the two deletion episodes and the anchor edge")
	}
	primary := r.fixture.RunChats.Primary
	pctx := scopeContext(ctx, primary)
	group := groupKey(primary)
	driver, database := r.stack.verifyDriver, r.stack.verifyDatabase
	caps := envelopeCapsFromSearch(r.cfg.GetGraphMemoryConfig().Search)

	// Capture the solely-supported facts BEFORE either deletion: the deletion
	// envelope carries counts only, and after the removal the episode-keyed read
	// can no longer enumerate them. Reconstructing the list from counts would
	// leave the post-delete absence assertion vacuous.
	soloCapture, err := captureSolelySupportedFacts(pctx, r, m.soloEpisodeUUID)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	keptCapture, err := captureSolelySupportedFacts(pctx, r, m.keptEpisodeUUID)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	m.deletedFactUUIDs = uniqueUUIDs(slices.Concat(soloCapture.FactUUIDs, keptCapture.FactUUIDs))

	soloEnv, err := callDeleteEpisode(pctx, r, m.soloEpisodeUUID, "solo")
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if soloEnv.Deleted != 1 {
		return fmt.Errorf(
			"%s: deleting episode %s reported %d deletion(s), want exactly one; the episode was accepted and drained, so an existing row must delete once — inspect the deletion seam and rerun",
			scenario, m.soloEpisodeUUID, soloEnv.Deleted)
	}
	soloSurviving, soloFacts, err := measureSurvivors(ctx, driver, database, group, m.soloNodeUUIDs)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if err := assertRefreshState(r, scenario, "solo", soloEnv, expectedRefreshState(survivorSlice(soloSurviving, soloFacts)), len(soloSurviving)); err != nil {
		return err
	}
	if err := observeDeletionWarnings(r, scenario, "solo", soloEnv); err != nil {
		return err
	}

	keptEnv, err := callDeleteEpisode(pctx, r, m.keptEpisodeUUID, "kept")
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if keptEnv.Deleted != 1 {
		return fmt.Errorf(
			"%s: deleting episode %s reported %d deletion(s), want exactly one; the episode was accepted and drained, so an existing row must delete once — inspect the deletion seam and rerun",
			scenario, m.keptEpisodeUUID, keptEnv.Deleted)
	}
	if err := requireNodePresent(ctx, driver, database, group, m.anchorNodeUUID, "the anchor fact must carry the anchored node through the kept-episode deletion"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if err := requireEdgePresent(ctx, driver, database, group, m.anchorEdgeUUID, "the anchor fact is episode-less and must survive the episode deletion"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	keptSurviving, keptFacts, err := measureSurvivors(ctx, driver, database, group, m.keptNodeUUIDs)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	keptExpectation := expectedRefreshState(survivorSlice(keptSurviving, keptFacts))
	if err := assertRefreshState(r, scenario, "kept", keptEnv, keptExpectation, len(keptSurviving)); err != nil {
		return err
	}
	if err := observeDeletionWarnings(r, scenario, "kept", keptEnv); err != nil {
		return err
	}

	// The anchor's prior summary is the kept-prior input. A survivor rebuilt
	// from remaining episodes may legitimately change its summary, so the
	// envelope/DB agreement is checked only when the anchor has no rebuild leg
	// and the association envelope was not clipped.
	anchorFacts, anchorSurvived := keptFacts[m.anchorNodeUUID]
	if !anchorSurvived {
		return fmt.Errorf(
			"%s: the anchor node %s is missing from the measured survivor set although the deletion left it in place; the survivor measurement and the existence assertion disagree — inspect the node reads and rerun",
			scenario, m.anchorNodeUUID)
	}
	if !keptCapture.Truncated && anchorFacts.RemainingMentioners == 0 {
		if priorSummaryEmpty(m.anchorSummary) != anchorFacts.PriorSummaryEmpty {
			return fmt.Errorf(
				"%s: the anchor node's summary read as %s through get_episode_entities before the deletion but as %s in the database after it; the pre-deletion summary is the kept-prior input, so the two reads must agree — inspect the node row and rerun",
				scenario, summaryPresence(m.anchorSummary), summaryStateToken(anchorFacts.PriorSummaryEmpty))
		}
	}

	// Provenance absence: no returned fact may still list a deleted episode,
	// and no edge in the group may still carry one in its episodes property.
	// The database check is the authoritative proof; the envelope check is the
	// tool-surface one.
	for _, episodeUUID := range []string{m.soloEpisodeUUID, m.keptEpisodeUUID} {
		query, err := episodeTopic(r, episodeUUID)
		if err != nil {
			return fmt.Errorf("%s: %v", scenario, err)
		}
		raw, err := searchWithTool(pctx, r, graphtools.ToolNameSearchMemoryFacts, query)
		if err != nil {
			return fmt.Errorf("%s: the provenance search for the deleted episode %s failed: %v; the absence of its UUID in later facts cannot be checked without this read — inspect the search path and rerun", scenario, episodeUUID, err)
		}
		rows, err := CheckAndDecodeFacts(raw, caps)
		if err != nil {
			return fmt.Errorf("%s: the provenance search for the deleted episode %s returned an envelope that violates the fact contract: %v; inspect the verbatim envelope in the evidence record and rerun", scenario, episodeUUID, err)
		}
		for _, row := range rows {
			if slices.Contains(row.Episodes, m.soloEpisodeUUID) || slices.Contains(row.Episodes, m.keptEpisodeUUID) {
				return fmt.Errorf(
					"%s: fact %s still lists a deleted episode in its provenance (episodes=%v); the deletion must drop its support from every fact it no longer supports — inspect the support cleanup and rerun",
					scenario, row.UUID, row.Episodes)
			}
		}
		clean, err := cypherNoEpisodeInEdgeProvenance(ctx, driver, database, group, episodeUUID)
		if err != nil {
			return fmt.Errorf("%s: %v", scenario, err)
		}
		if !clean {
			return fmt.Errorf(
				"%s: at least one RELATES_TO edge in group %s still lists the deleted episode %s in its episodes property; the database-side provenance cleanup is incomplete — inspect the edge support update and rerun",
				scenario, group, episodeUUID)
		}
	}

	// Structural cleanup: both Episodic nodes and their MENTIONS edges are
	// gone; the anchor and a node of a surviving episode remain.
	for _, episodeUUID := range []string{m.soloEpisodeUUID, m.keptEpisodeUUID} {
		exists, err := cypherEpisodeExists(ctx, driver, database, group, episodeUUID)
		if err != nil {
			return fmt.Errorf("%s: %v", scenario, err)
		}
		if exists {
			return fmt.Errorf(
				"%s: the deleted episode %s still has an Episodic node in group %s; the episode delete did not remove its row — inspect the deletion seam and rerun",
				scenario, episodeUUID, group)
		}
		mentions, err := cypherMentionsCount(ctx, driver, database, group, episodeUUID)
		if err != nil {
			return fmt.Errorf("%s: %v", scenario, err)
		}
		if mentions != 0 {
			return fmt.Errorf(
				"%s: %d MENTIONS edge(s) from the deleted episode %s survive in group %s; the episode's detach delete must remove all of them — inspect the edge cleanup and rerun",
				scenario, mentions, episodeUUID, group)
		}
	}
	survivingEpisodeNode, err := nodeOfSurvivingEpisode(pctx, r)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	if err := requireNodePresent(ctx, driver, database, group, survivingEpisodeNode, "a node of a surviving episode must outlive the two deletions"); err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}

	// The pre-delete capture must account for exactly the facts the envelope
	// reports as deleted; the UUID list feeds the post-delete absence check.
	if err := checkCapturedFactCount(scenario, "solo", m.soloEpisodeUUID, soloCapture, soloEnv); err != nil {
		return err
	}
	if err := checkCapturedFactCount(scenario, "kept", m.keptEpisodeUUID, keptCapture, keptEnv); err != nil {
		return err
	}

	// Measure which nodes are actually gone, for the post-delete absence check.
	candidates := uniqueUUIDs(slices.Concat(m.soloNodeUUIDs, m.keptNodeUUIDs))
	remaining, err := cypherSurvivingNodeUUIDs(ctx, driver, database, group, candidates)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	alive := make(map[string]struct{}, len(remaining))
	for _, nodeUUID := range remaining {
		alive[nodeUUID] = struct{}{}
	}
	m.deletedNodeUUIDs = make([]string, 0, len(candidates))
	for _, nodeUUID := range candidates {
		if _, ok := alive[nodeUUID]; !ok {
			m.deletedNodeUUIDs = append(m.deletedNodeUUIDs, nodeUUID)
		}
	}

	if err := recordMutationObservation(r, Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Reason:   fmt.Sprintf("solo removal measured %d surviving node(s); kept removal measured %d surviving node(s)", len(soloSurviving), len(keptSurviving)),
		Values: map[string]string{
			"phase":             "solo",
			"summary_refresh":   soloEnv.SummaryRefresh,
			"outcome":           soloEnv.Outcome,
			"survivors":         strconv.Itoa(len(soloSurviving)),
			"facts_deleted":     strconv.Itoa(soloEnv.Affected.FactsDeleted),
			"facts_updated":     strconv.Itoa(soloEnv.Affected.FactsUpdated),
			"entities_deleted":  strconv.Itoa(soloEnv.Affected.EntitiesDeleted),
			"captured_facts":    strconv.Itoa(len(soloCapture.FactUUIDs)),
			"capture_truncated": strconv.FormatBool(soloCapture.Truncated),
			"truncated":         strconv.FormatBool(soloEnv.Truncated),
		},
	}); err != nil {
		return err
	}
	if err := recordMutationObservation(r, Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"phase":                "kept",
			"summary_refresh":      keptEnv.SummaryRefresh,
			"expected_refresh":     keptExpectation.Assertable,
			"outcome":              keptEnv.Outcome,
			"survivors":            strconv.Itoa(len(keptSurviving)),
			"facts_deleted":        strconv.Itoa(keptEnv.Affected.FactsDeleted),
			"facts_updated":        strconv.Itoa(keptEnv.Affected.FactsUpdated),
			"entities_deleted":     strconv.Itoa(keptEnv.Affected.EntitiesDeleted),
			"captured_facts":       strconv.Itoa(len(keptCapture.FactUUIDs)),
			"anchor_survived":      "true",
			"anchor_mentioners":    strconv.Itoa(anchorFacts.RemainingMentioners),
			"anchor_prior_summary": summaryStateToken(anchorFacts.PriorSummaryEmpty),
			"truncated":            strconv.FormatBool(keptEnv.Truncated),
		},
	}); err != nil {
		return err
	}
	return recordMutationObservation(r, Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"phase":               "structure",
			"deleted_facts":       strconv.Itoa(len(m.deletedFactUUIDs)),
			"deleted_nodes":       strconv.Itoa(len(m.deletedNodeUUIDs)),
			"provenance_clean":    "true",
			"episodes_removed":    "2",
			"surviving_node_kept": survivingEpisodeNode,
		},
	})
}

// scenarioMutateEpisodeLimits covers the get_episodes limit contract: the
// configured default, the validation errors, the newest-first order, and the
// clamp. Corpus-size caveat: the present count is far below the cap, so the
// returned COUNT cannot distinguish clamped from unclamped; the truncated flag
// is the discriminating observable.
//
// When the corpus declares a covering upper bound, every limit call carries it
// verbatim. A default window closes at the current moment, so a stored episode
// referenced later than now would otherwise be absent and the independently
// counted store would no longer be the listing population the limit clamps.
func scenarioMutateEpisodeLimits(ctx context.Context, r *run) error {
	const scenario = scenarioNameMutateEpisodeLimits
	search := r.cfg.GetGraphMemoryConfig().Search
	defaultLimit := search.EpisodesDefaultLimit
	maxLimit := search.EpisodesMaxLimit
	if defaultLimit <= 0 || maxLimit <= 0 || defaultLimit > maxLimit {
		return fmt.Errorf(
			"%s: the effective get_episodes limits are default=%d and max=%d, which cannot both hold; fix graph_memory.search.episodes_default_limit and episodes_max_limit in the deployed configuration and rerun",
			scenario, defaultLimit, maxLimit)
	}
	primary := r.fixture.RunChats.Primary
	pctx := scopeContext(ctx, primary)
	group := groupKey(primary)
	presentCount, err := cypherCountEpisodes(ctx, r.stack.verifyDriver, r.stack.verifyDatabase, group)
	if err != nil {
		return fmt.Errorf("%s: %v", scenario, err)
	}
	present := int(presentCount)
	if present == 0 {
		return fmt.Errorf(
			"%s: the database holds no Episodic node in group %s, so every limit expectation would be vacuous; the ingested episodes must still be present at this point — inspect the earlier deletion outcomes and rerun",
			scenario, group)
	}

	cover := r.fixture.ListingCoverBefore
	omitted, err := callListEpisodes(pctx, r, limitListingArgs(nil, cover))
	if err != nil {
		return fmt.Errorf("%s: the omitted-limit get_episodes call failed: %v; inspect the failure and rerun", scenario, err)
	}
	wantOmitted, wantOmittedTruncated := expectedEpisodeWindow(present, defaultLimit, maxLimit, episodeLimitOmitted)
	if len(omitted.Results) != wantOmitted || omitted.Truncated != wantOmittedTruncated {
		return fmt.Errorf(
			"%s: the omitted-limit listing returned %d row(s) with truncated=%t, want %d row(s) with truncated=%t from the independently counted %d present episode(s) and the configured default %d; the shaper's default must resolve before the clamp — inspect the listing path and rerun",
			scenario, len(omitted.Results), omitted.Truncated, wantOmitted, wantOmittedTruncated, present, defaultLimit)
	}

	invalid := []struct {
		args        string
		wantText    string
		wantNotText string
	}{
		{args: `{"limit":null}`, wantText: "limit must be a positive integer, not null", wantNotText: ""},
		{args: `{"limit":0}`, wantText: "limit must be a positive integer", wantNotText: "not null"},
		{args: `{"limit":-1}`, wantText: "limit must be a positive integer", wantNotText: "not null"},
	}
	for _, testCase := range invalid {
		_, err := callTool(pctx, r, graphtools.ToolNameGetEpisodes, testCase.args)
		if err == nil {
			return fmt.Errorf(
				"%s: get_episodes accepted the invalid limit in %s and returned a listing; a present non-positive limit is a validation error, never a defaulted success — inspect the argument validation and rerun",
				scenario, testCase.args)
		}
		if partErr := assertErrorParts(err, graphtools.ToolNameGetEpisodes, "limit", "omit it to use the configured default"); partErr != nil {
			return fmt.Errorf("%s: the invalid-limit rejection %v", scenario, partErr)
		}
		if !strings.Contains(err.Error(), testCase.wantText) {
			return fmt.Errorf(
				"%s: the rejection for %s does not contain %q; the rejection text was: %s. The null and non-positive branches must stay distinguishable — inspect the validation wording and rerun",
				scenario, testCase.args, testCase.wantText, err.Error())
		}
		if testCase.wantNotText != "" && strings.Contains(err.Error(), testCase.wantNotText) {
			return fmt.Errorf(
				"%s: the rejection for %s contains %q, which belongs to the null branch only; the rejection text was: %s — inspect the validation wording and rerun",
				scenario, testCase.args, testCase.wantNotText, err.Error())
		}
	}

	explicitOne, err := callListEpisodes(pctx, r, limitListingArgs(new(1), cover))
	if err != nil {
		return fmt.Errorf("%s: the limit=1 get_episodes call failed: %v; inspect the failure and rerun", scenario, err)
	}
	wantOne, wantOneTruncated := expectedEpisodeWindow(present, defaultLimit, maxLimit, 1)
	if len(explicitOne.Results) != wantOne || explicitOne.Truncated != wantOneTruncated {
		return fmt.Errorf(
			"%s: the limit=1 listing returned %d row(s) with truncated=%t, want %d with truncated=%t; a positive limit below the cap must be honored exactly",
			scenario, len(explicitOne.Results), explicitOne.Truncated, wantOne, wantOneTruncated)
	}
	if len(omitted.Results) == 0 || explicitOne.Results[0].CreatedAt != omitted.Results[0].CreatedAt {
		return fmt.Errorf(
			"%s: the limit=1 listing's newest episode does not match the omitted listing's first row (%d omitted row(s) returned); the shaper presents episodes newest-first, so the orderings must agree — inspect the listing order and rerun",
			scenario, len(omitted.Results))
	}

	atMax, err := callListEpisodes(pctx, r, limitListingArgs(new(maxLimit), cover))
	if err != nil {
		return fmt.Errorf("%s: the limit=max get_episodes call failed: %v; inspect the failure and rerun", scenario, err)
	}
	wantMax, wantMaxTruncated := expectedEpisodeWindow(present, defaultLimit, maxLimit, maxLimit)
	if len(atMax.Results) != wantMax || atMax.Truncated != wantMaxTruncated {
		return fmt.Errorf(
			"%s: the limit=max (%d) listing returned %d row(s) with truncated=%t, want %d with truncated=%t; the request does not exceed the cap, so nothing is clamped",
			scenario, maxLimit, len(atMax.Results), atMax.Truncated, wantMax, wantMaxTruncated)
	}

	overMax, err := callListEpisodes(pctx, r, limitListingArgs(new(maxLimit+1), cover))
	if err != nil {
		return fmt.Errorf("%s: the limit=max+1 get_episodes call failed: %v; inspect the failure and rerun", scenario, err)
	}
	wantOver, wantOverTruncated := expectedEpisodeWindow(present, defaultLimit, maxLimit, maxLimit+1)
	if len(overMax.Results) != wantOver || overMax.Truncated != wantOverTruncated {
		return fmt.Errorf(
			"%s: the limit=max+1 (%d) listing returned %d row(s) with truncated=%t, want %d with truncated=%t; the clamp must set the truncated flag while the returned count stays at the cap window",
			scenario, maxLimit+1, len(overMax.Results), overMax.Truncated, wantOver, wantOverTruncated)
	}
	if len(overMax.Results) != len(atMax.Results) {
		return fmt.Errorf(
			"%s: the limit=max listing returned %d row(s) and the limit=max+1 listing returned %d, want the same count; the flag is the only observable the clamp may change",
			scenario, len(atMax.Results), len(overMax.Results))
	}

	if err := assertEpisodeWindowRows(r, pctx, scenario); err != nil {
		return err
	}

	return recordMutationObservation(r, Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"present":            strconv.Itoa(present),
			"default_limit":      strconv.Itoa(defaultLimit),
			"max_limit":          strconv.Itoa(maxLimit),
			"omitted_count":      strconv.Itoa(len(omitted.Results)),
			"limit_one_count":    strconv.Itoa(len(explicitOne.Results)),
			"limit_max_count":    strconv.Itoa(len(atMax.Results)),
			"limit_over_count":   strconv.Itoa(len(overMax.Results)),
			"over_max_truncated": strconv.FormatBool(overMax.Truncated),
			"newest_match":       "true",
			"invalid_limits":     strconv.Itoa(len(invalid)),
		},
	})
}

// scenarioMutatePostDeleteSearch covers the post-delete presence checks. These
// are absence assertions only: a surviving shared row may legitimately appear,
// so nothing here asserts relevance, rank, or emptiness.
func scenarioMutatePostDeleteSearch(ctx context.Context, r *run) error {
	const scenario = scenarioNameMutatePostDeleteSearch
	m := r.mutationState
	if m.soloEpisodeUUID == "" || m.keptEpisodeUUID == "" {
		return mutationPreconditionError(scenario, "the two deleted episode UUIDs")
	}
	pctx := scopeContext(ctx, r.fixture.RunChats.Primary)
	caps := envelopeCapsFromSearch(r.cfg.GetGraphMemoryConfig().Search)

	for _, episodeUUID := range []string{m.soloEpisodeUUID, m.keptEpisodeUUID} {
		query, err := episodeTopic(r, episodeUUID)
		if err != nil {
			return fmt.Errorf("%s: %v", scenario, err)
		}
		factsRaw, err := searchWithTool(pctx, r, graphtools.ToolNameSearchMemoryFacts, query)
		if err != nil {
			return fmt.Errorf("%s: the post-delete fact search for the deleted episode %s failed: %v; the absence of its content cannot be checked without this read — inspect the search path and rerun", scenario, episodeUUID, err)
		}
		facts, err := CheckAndDecodeFacts(factsRaw, caps)
		if err != nil {
			return fmt.Errorf("%s: the post-delete fact search for the deleted episode %s returned an envelope that violates the fact contract: %v; inspect the verbatim envelope in the evidence record and rerun", scenario, episodeUUID, err)
		}
		for _, row := range facts {
			if slices.Contains(row.Episodes, m.soloEpisodeUUID) || slices.Contains(row.Episodes, m.keptEpisodeUUID) {
				return fmt.Errorf(
					"%s: the post-delete fact search returned %s with a deleted episode still in its provenance (episodes=%v); a deleted episode must no longer support any fact — inspect the support cleanup and rerun",
					scenario, row.UUID, row.Episodes)
			}
			if slices.Contains(m.deletedFactUUIDs, row.UUID) {
				return fmt.Errorf(
					"%s: the post-delete fact search returned %s, which the deletion reported as removed (solely supported by a deleted episode); a removed fact must not resurface — inspect the deletion and the search index and rerun",
					scenario, row.UUID)
			}
		}

		nodesRaw, err := searchWithTool(pctx, r, graphtools.ToolNameSearchNodes, query)
		if err != nil {
			return fmt.Errorf("%s: the post-delete node search for the deleted episode %s failed: %v; the absence of its entities cannot be checked without this read — inspect the search path and rerun", scenario, episodeUUID, err)
		}
		nodes, err := CheckAndDecodeNodes(nodesRaw, caps)
		if err != nil {
			return fmt.Errorf("%s: the post-delete node search for the deleted episode %s returned an envelope that violates the node contract: %v; inspect the verbatim envelope in the evidence record and rerun", scenario, episodeUUID, err)
		}
		for _, row := range nodes {
			if slices.Contains(m.deletedNodeUUIDs, row.UUID) {
				return fmt.Errorf(
					"%s: the post-delete node search returned %s, which the deletion removed; a removed entity must not resurface through search_nodes — inspect the deletion and the search index and rerun",
					scenario, row.UUID)
			}
		}

		if err := recordMutationObservation(r, Observation{
			Scenario: scenario,
			Tier:     TierContract,
			Verdict:  VerdictPass,
			Values: map[string]string{
				"episode":        episodeUUID,
				"topic":          query,
				"fact_rows":      strconv.Itoa(len(facts)),
				"node_rows":      strconv.Itoa(len(nodes)),
				"deleted_facts":  strconv.Itoa(len(m.deletedFactUUIDs)),
				"deleted_nodes":  strconv.Itoa(len(m.deletedNodeUUIDs)),
				"provenance_hit": "0",
			},
		}); err != nil {
			return err
		}
	}
	return nil
}

// --- Scenario support

// selectDeletionEpisodes picks the two episodes the deletion scenarios use, in
// fixture order, among those whose extraction produced entity nodes. Fewer
// than two is a contract failure, never a silently skipped branch.
func selectDeletionEpisodes(r *run) (solo, kept string, err error) {
	var qualified []string
	for _, episodeUUID := range r.ingest.order {
		if r.ingest.extraction[episodeUUID].Nodes > 0 {
			qualified = append(qualified, episodeUUID)
		}
	}
	if len(qualified) < 2 {
		return "", "", fmt.Errorf(
			"only %d episode(s) produced entity nodes, want at least two; the extraction gate recorded the per-episode counts, so either extraction failed for the rest or the corpus changed — inspect the extraction observations and rerun",
			len(qualified))
	}
	return qualified[0], qualified[1], nil
}

// episodeTopic returns the fixture topic label of an accepted episode, which
// the provenance and post-delete searches use as their query anchor.
func episodeTopic(r *run, episodeUUID string) (string, error) {
	ref, ok := r.ingest.episodes[episodeUUID]
	if !ok || ref.Topic == "" {
		return "", fmt.Errorf(
			"episode %s has no recorded fixture topic on the run state, so the search has no query anchor; inspect the ingest-submit observations and rerun",
			episodeUUID)
	}
	return ref.Topic, nil
}

// selectAnchorNode prefers the first kept-episode node with a non-empty prior
// summary, which is the input the kept-prior branch needs; it falls back to the
// first node when every summary is empty, and the expectation derivation then
// yields the complete branch instead.
func selectAnchorNode(view envelope.EpisodeEntitiesEnvelope) (envelope.NodeResult, error) {
	for _, node := range view.Nodes {
		if node.UUID == "" {
			continue
		}
		if !priorSummaryEmpty(node.Summary) {
			return node, nil
		}
	}
	for _, node := range view.Nodes {
		if node.UUID != "" {
			return node, nil
		}
	}
	return envelope.NodeResult{}, fmt.Errorf(
		"the kept episode's association envelope carries no node with a UUID; the anchor cannot be chosen — inspect the get_episode_entities reply in the evidence record and rerun")
}

// assertRefusalCause checks that a non-nil node-removal refusal is
// self-contained and names the expected support condition: the operation, the
// offending node, the recovery clause, and the cause token that distinguishes
// the two support conditions. The caller captures the tool error once and
// passes it here unchanged, so the cause check always inspects the refusal
// itself rather than a re-bound error variable.
func assertRefusalCause(refusal error, nodeUUID, recovery, causeLabel, causeToken string) error {
	if err := assertErrorParts(refusal, graphtools.ToolNameDeleteEntityNode, nodeUUID, recovery); err != nil {
		return err
	}
	if !strings.Contains(refusal.Error(), causeToken) {
		return fmt.Errorf(
			"the refusal for node %s does not name the %s cause; the refusal text was: %s. The two support conditions must stay distinguishable — inspect the refusal wording and rerun",
			nodeUUID, causeLabel, refusal.Error())
	}
	return nil
}

// nodeOfSurvivingEpisode returns one entity node mentioned by an episode that
// neither deletion targets.
func nodeOfSurvivingEpisode(pctx context.Context, r *run) (string, error) {
	m := r.mutationState
	for _, episodeUUID := range r.ingest.order {
		if episodeUUID == m.soloEpisodeUUID || episodeUUID == m.keptEpisodeUUID {
			continue
		}
		if r.ingest.extraction[episodeUUID].Nodes == 0 {
			continue
		}
		view, err := readEpisodeEntities(pctx, r, episodeUUID)
		if err != nil {
			return "", err
		}
		for _, node := range view.Nodes {
			if node.UUID != "" {
				return node.UUID, nil
			}
		}
	}
	return "", fmt.Errorf(
		"no surviving ingestion episode exposed an entity node through get_episode_entities; the surviving-entity assertion cannot be made — inspect the extraction gate observations and rerun")
}

// measureSurvivors reads the DB-observable structure of the nodes that outlived
// a removal: which are still present, how many distinct episodes still mention
// each, and whether the stored summary is empty.
func measureSurvivors(ctx context.Context, driver neo4j.DriverWithContext, database, group string, nodeUUIDs []string) ([]string, map[string]survivorFacts, error) {
	surviving, err := cypherSurvivingNodeUUIDs(ctx, driver, database, group, nodeUUIDs)
	if err != nil {
		return nil, nil, err
	}
	facts := make(map[string]survivorFacts, len(surviving))
	for _, nodeUUID := range surviving {
		mentioners, err := cypherNodeMentionerCount(ctx, driver, database, group, nodeUUID)
		if err != nil {
			return nil, nil, err
		}
		summary, err := cypherNodeSummary(ctx, driver, database, group, nodeUUID)
		if err != nil {
			return nil, nil, err
		}
		facts[nodeUUID] = survivorFacts{
			RemainingMentioners: int(mentioners),
			PriorSummaryEmpty:   priorSummaryEmpty(summary),
		}
	}
	return surviving, facts, nil
}

// survivorSlice projects the measured map back into the derivation's input,
// preserving the measured order.
func survivorSlice(surviving []string, facts map[string]survivorFacts) []survivorFacts {
	out := make([]survivorFacts, 0, len(surviving))
	for _, nodeUUID := range surviving {
		out = append(out, facts[nodeUUID])
	}
	return out
}

// assertRefreshState asserts the returned state against the derivation. An
// incomplete-family state explained by an unobservable rebuild is recorded as a
// relevance-tier finding; anything inconsistent with the measured structure is
// a contract failure.
func assertRefreshState(r *run, scenario, phase string, env envelope.EpisodeDeletionEnvelope, exp refreshExpectation, survivors int) error {
	if want := expectedOutcomeForRefresh(env.SummaryRefresh); env.Outcome != want {
		return fmt.Errorf(
			"%s (%s deletion): the envelope pairs summary_refresh=%s with outcome=%s, want outcome=%s; the outcome is derived from the refresh state and the two fields must never be conflated — inspect the delete_episode envelope in the evidence record and rerun",
			scenario, phase, env.SummaryRefresh, env.Outcome, want)
	}
	if env.SummaryRefresh == exp.Assertable {
		return nil
	}
	if exp.IncompleteIsFinding && env.SummaryRefresh == exp.incompleteFamilyState() {
		return recordRebuildFinding(r, scenario, phase, env.SummaryRefresh, survivors)
	}
	return fmt.Errorf(
		"%s (%s deletion): the database measured %d surviving node(s) in the %s structure, which requires summary_refresh=%s; the envelope returned %s — the retention rule and the refresh aggregation disagree with the measured graph, inspect the deletion envelope and the surviving nodes, then rerun",
		scenario, phase, survivors, expectationNote(exp), exp.Assertable, env.SummaryRefresh)
}

// observeDeletionWarnings records the deletion's optional warning entry. The
// byte budget may clip warning entries while the refresh-state and outcome core
// stay mandatory, so the code is asserted only when an entry survived: a
// complete refresh emits no warning by contract, and a non-complete refresh
// emits exactly one summary-refresh-<state> code.
func observeDeletionWarnings(r *run, scenario, phase string, env envelope.EpisodeDeletionEnvelope) error {
	if env.SummaryRefresh == string(graphmemory.SummaryRefreshComplete) {
		return recordMutationObservation(r, Observation{
			Scenario: scenario,
			Tier:     TierContract,
			Verdict:  VerdictNotApplicable,
			Reason:   "the complete summary refresh emits no warning entry, so there is no warning code to assert",
			Values: map[string]string{
				"phase":           phase,
				"summary_refresh": env.SummaryRefresh,
				"warnings":        "0",
				"truncated":       strconv.FormatBool(env.Truncated),
			},
		})
	}
	if len(env.Warnings) == 0 {
		reason := "no warning entry is present and the envelope reports no truncation, so the optional detail is simply absent and is not asserted; the refresh state and outcome core remain the asserted record"
		if env.Truncated {
			reason = "the byte budget clipped the optional warning entries, so there is no warning code to assert; the refresh state and outcome core stay mandatory and are asserted separately"
		}
		return recordMutationObservation(r, Observation{
			Scenario: scenario,
			Tier:     TierContract,
			Verdict:  VerdictNotApplicable,
			Reason:   reason,
			Values: map[string]string{
				"phase":           phase,
				"summary_refresh": env.SummaryRefresh,
				"warnings":        "0",
				"truncated":       strconv.FormatBool(env.Truncated),
			},
		})
	}
	want := warningCodeForRefresh(env.SummaryRefresh)
	got := env.Warnings[0].Code
	if got != want {
		return fmt.Errorf(
			"%s (%s deletion): the deletion reported summary_refresh=%s with the warning code %q, want %q; the warning vocabulary is derived from the refresh state, so the two must agree — inspect the delete_episode envelope and rerun",
			scenario, phase, env.SummaryRefresh, got, want)
	}
	return recordMutationObservation(r, Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"phase":           phase,
			"summary_refresh": env.SummaryRefresh,
			"warning_code":    got,
			"warnings":        strconv.Itoa(len(env.Warnings)),
			"truncated":       strconv.FormatBool(env.Truncated),
		},
	})
}

// warningCodeForRefresh renders the warning code a non-complete refresh state
// emits.
func warningCodeForRefresh(state string) string {
	return fmt.Sprintf("summary-refresh-%s", state)
}

// recordRebuildFinding records the incomplete-family state as its own
// relevance-tier observation: it gates only under --strict-relevance and it is
// prominent in the record, never buried in a contract failure.
func recordRebuildFinding(r *run, scenario, phase, state string, survivors int) error {
	return recordMutationObservation(r, Observation{
		Scenario: scenario,
		Tier:     TierRelevance,
		Verdict:  VerdictFlagged,
		Reason: fmt.Sprintf(
			"the %s deletion reported summary_refresh=%s with %d surviving node(s): at least one survivor still has a mentioning episode, so its summary rebuild could not be observed to complete and the retained summary may be stale. This is a recorded finding about the rebuild, not a harness failure",
			phase, state, survivors),
		Values: map[string]string{
			"phase":           phase,
			"summary_refresh": state,
			"survivors":       strconv.Itoa(survivors),
			"cause":           "rebuild-unobservable",
		},
	})
}

// expectationNote names the measured structure that produced the requirement,
// for the failure text.
func expectationNote(exp refreshExpectation) string {
	switch {
	case exp.Assertable == string(graphmemory.SummaryRefreshStaleKept) && exp.IncompleteIsFinding:
		return "kept-prior-plus-rebuild"
	case exp.Assertable == string(graphmemory.SummaryRefreshStaleKept):
		return "kept-prior-no-rebuild"
	case exp.IncompleteIsFinding:
		return "no-kept-prior-plus-rebuild"
	default:
		return "zero-survivors-or-empty-prior-no-rebuild"
	}
}

// captureSolelySupportedFacts records the facts the deleted episode alone
// supports, taken from the episode association envelope BEFORE the deletion.
func captureSolelySupportedFacts(pctx context.Context, r *run, episodeUUID string) (episodeFactCapture, error) {
	view, err := readEpisodeEntities(pctx, r, episodeUUID)
	if err != nil {
		return episodeFactCapture{}, err
	}
	capture := episodeFactCapture{Truncated: view.Truncated}
	for _, edge := range view.Edges {
		if len(edge.Episodes) == 1 && edge.Episodes[0] == episodeUUID {
			capture.FactUUIDs = append(capture.FactUUIDs, edge.UUID)
		}
	}
	return capture, nil
}

// checkCapturedFactCount holds the pre-delete capture against the envelope's
// deleted-fact count. The UUID list itself is what the post-delete absence
// check consumes; it is never reconstructed from the counts.
func checkCapturedFactCount(scenario, phase, episodeUUID string, capture episodeFactCapture, env envelope.EpisodeDeletionEnvelope) error {
	if len(capture.FactUUIDs) == env.Affected.FactsDeleted {
		return nil
	}
	return fmt.Errorf(
		"%s (%s deletion): the pre-delete association read found %d fact(s) supported solely by episode %s, but the deletion envelope reports facts_deleted=%d (capture truncated=%t); the captured UUID list feeds the post-delete absence check, so the two must agree — inspect both replies, and note that a shared fact turning solely supported between the two deletions would also explain a mismatch, then rerun",
		scenario, phase, len(capture.FactUUIDs), episodeUUID, env.Affected.FactsDeleted, capture.Truncated)
}

// episodeFactCapture is one episode's pre-delete solely-supported fact set.
type episodeFactCapture struct {
	FactUUIDs []string
	Truncated bool
}

// mutationPreconditionError reports a missing working-set value: an earlier
// mutation scenario either failed or was filtered out, and every later
// assertion would otherwise be vacuous.
func mutationPreconditionError(scenario, missing string) error {
	return fmt.Errorf(
		"%s is missing %s on the run state; an earlier mutation scenario failed or a --scenarios filter excluded it, so this check would be vacuous — inspect the mutation observations and rerun with the full mutation phase included",
		scenario, missing)
}

// --- Tool call helpers

// tripletCallArgs is the add_triplet payload. The endpoint UUIDs are optional:
// an empty value is omitted so the engine resolves or creates the entity by
// name, which is different from a JSON null (a rejection).
type tripletCallArgs struct {
	SourceNodeName string `json:"source_node_name"`
	EdgeName       string `json:"edge_name"`
	Fact           string `json:"fact"`
	TargetNodeName string `json:"target_node_name"`
	SourceNodeUUID string `json:"source_node_uuid,omitempty"`
	TargetNodeUUID string `json:"target_node_uuid,omitempty"`
}

type queryCallArgs struct {
	Query string `json:"query"`
}

type episodeEntitiesCallArgs struct {
	EpisodeUUIDs []string `json:"episode_uuids"`
}

type edgeDeleteCallArgs struct {
	EdgeUUID string `json:"edge_uuid"`
}

type nodeDeleteCallArgs struct {
	NodeUUID string `json:"node_uuid"`
}

type episodeDeleteCallArgs struct {
	UUID string `json:"uuid"`
}

type deleteCountEnvelope struct {
	Deleted int `json:"deleted"`
}

// callTriplet invokes add_triplet through the shared sink seam and decodes the
// completion envelope. The error text never blesses a retry: a triplet retry
// after an unknown outcome is not idempotent.
func callTriplet(pctx context.Context, r *run, args tripletCallArgs, purpose string) (envelope.TripletEnvelope, error) {
	payload, err := json.Marshal(args)
	if err != nil {
		return envelope.TripletEnvelope{}, fmt.Errorf(
			"the %s add_triplet arguments could not be encoded: %v; this is a harness defect, inspect the call site and rerun", purpose, err)
	}
	raw, callErr := callTool(pctx, r, graphtools.ToolNameAddTriplet, string(payload))
	if callErr != nil {
		return envelope.TripletEnvelope{}, fmt.Errorf(
			"the %s add_triplet call failed: %v; do not retry blindly, because a retry after an unknown outcome is not idempotent — inspect this chat's graph memory with search_memory_facts and rerun once the state is known",
			purpose, callErr)
	}
	var env envelope.TripletEnvelope
	if err := json.Unmarshal([]byte(raw), &env); err != nil {
		return envelope.TripletEnvelope{}, fmt.Errorf(
			"the %s add_triplet reply is not the triplet envelope: %v; the verbatim reply is in the evidence record — inspect it and rerun",
			purpose, err)
	}
	return env, nil
}

// requireCompletedTriplet asserts the completion shape: the completed outcome,
// a retained edge UUID, and that the first edge descriptor is that same fact.
func requireCompletedTriplet(env envelope.TripletEnvelope, purpose string) error {
	if env.Outcome != string(graphmemory.OutcomeCompleted) {
		return fmt.Errorf(
			"the %s add_triplet call returned outcome=%q, want %q; only a completed write has a trustworthy retained edge — inspect the envelope and the graph state, then rerun",
			purpose, env.Outcome, graphmemory.OutcomeCompleted)
	}
	if env.EdgeUUID == "" {
		return fmt.Errorf(
			"the %s add_triplet envelope carries an empty edge_uuid, so the retained fact is unknowable from the reply; inspect the envelope and rerun",
			purpose)
	}
	if len(env.Edges) == 0 || env.Edges[0].UUID != env.EdgeUUID {
		return fmt.Errorf(
			"the %s add_triplet envelope must lead its edges with the retained fact %s, but the first edge descriptor is not that fact; the retained-edge identity is what the repeat assertion compares — inspect the envelope and rerun",
			purpose, env.EdgeUUID)
	}
	return nil
}

// searchWithTool runs one search tool through the shared seam.
func searchWithTool(pctx context.Context, r *run, toolName, query string) (string, error) {
	payload, err := json.Marshal(queryCallArgs{Query: query})
	if err != nil {
		return "", fmt.Errorf(
			"the %s query arguments could not be encoded: %v; this is a harness defect, inspect the call site and rerun", toolName, err)
	}
	raw, callErr := callTool(pctx, r, toolName, string(payload))
	if callErr != nil {
		return "", fmt.Errorf("the %s call failed: %v; inspect the search path and rerun", toolName, callErr)
	}
	return raw, nil
}

// readEpisodeEntities runs get_episode_entities for one episode and decodes the
// association envelope.
func readEpisodeEntities(pctx context.Context, r *run, episodeUUID string) (envelope.EpisodeEntitiesEnvelope, error) {
	payload, err := json.Marshal(episodeEntitiesCallArgs{EpisodeUUIDs: []string{episodeUUID}})
	if err != nil {
		return envelope.EpisodeEntitiesEnvelope{}, fmt.Errorf(
			"the get_episode_entities arguments for episode %s could not be encoded: %v; this is a harness defect, inspect the call site and rerun",
			episodeUUID, err)
	}
	raw, callErr := callTool(pctx, r, graphtools.ToolNameGetEpisodeEntities, string(payload))
	if callErr != nil {
		return envelope.EpisodeEntitiesEnvelope{}, fmt.Errorf(
			"the get_episode_entities call for episode %s failed: %v; the deletion branch selection and the survivor measurement depend on this read — inspect the episode and its group scope, then rerun",
			episodeUUID, callErr)
	}
	var view envelope.EpisodeEntitiesEnvelope
	if err := json.Unmarshal([]byte(raw), &view); err != nil {
		return envelope.EpisodeEntitiesEnvelope{}, fmt.Errorf(
			"the get_episode_entities reply for episode %s is not the association envelope: %v; the verbatim reply is in the evidence record — inspect it and rerun",
			episodeUUID, err)
	}
	return view, nil
}

// callDeleteEpisode runs delete_episode through the shared seam and decodes the
// deletion envelope.
func callDeleteEpisode(pctx context.Context, r *run, episodeUUID, phase string) (envelope.EpisodeDeletionEnvelope, error) {
	payload, err := json.Marshal(episodeDeleteCallArgs{UUID: episodeUUID})
	if err != nil {
		return envelope.EpisodeDeletionEnvelope{}, fmt.Errorf(
			"the %s delete_episode arguments for episode %s could not be encoded: %v; this is a harness defect, inspect the call site and rerun",
			phase, episodeUUID, err)
	}
	raw, callErr := callTool(pctx, r, graphtools.ToolNameDeleteEpisode, string(payload))
	if callErr != nil {
		return envelope.EpisodeDeletionEnvelope{}, fmt.Errorf(
			"the %s delete_episode call for episode %s failed: %v; the episode's cleanup state is unknown, so inspect the graph before retrying and rerun",
			phase, episodeUUID, callErr)
	}
	var env envelope.EpisodeDeletionEnvelope
	if err := json.Unmarshal([]byte(raw), &env); err != nil {
		return envelope.EpisodeDeletionEnvelope{}, fmt.Errorf(
			"the %s delete_episode reply for episode %s is not the deletion envelope: %v; the verbatim reply is in the evidence record — inspect it and rerun",
			phase, episodeUUID, err)
	}
	return env, nil
}

// episodeListArgs builds the get_episodes argument object for one declared
// window row, omitting a bound the row leaves open.
func episodeListArgs(w episodeWindowRow) (string, error) {
	payload, err := json.Marshal(struct {
		Before string `json:"before,omitempty"`
		After  string `json:"after,omitempty"`
	}{Before: w.Before, After: w.After})
	if err != nil {
		return "", fmt.Errorf(
			"the get_episodes argument JSON for window row %s could not be built: %v; this is a harness defect, inspect the row and rerun",
			w.ID, err)
	}
	return string(payload), nil
}

// referenceInstant parses a fixture-declared reference time for an assertion
// comparison. It accepts only the RFC3339 form the dated fixture is authored in
// and reports anything else as not checkable; it never validates or renders
// caller input, so the tool boundary stays the single grammar authority.
func referenceInstant(value string) (time.Time, bool) {
	if value == "" {
		return time.Time{}, false
	}
	instant, err := time.Parse(time.RFC3339, value)
	if err != nil {
		return time.Time{}, false
	}
	return instant, true
}

// assertEpisodeWindowRows drives every declared reference-time window through
// get_episodes. The assertions are operational only: the call is accepted,
// every returned episode this harness can date stays inside the requested
// window, and the dated returns arrive newest first. The result envelope shows
// created_at, so the checks read the fixture's declared reference time and
// never the displayed graph-creation stamp; nothing here claims the listing is
// complete.
func assertEpisodeWindowRows(r *run, pctx context.Context, scenario string) error {
	for _, w := range r.fixture.EpisodeWindows {
		args, err := episodeListArgs(w)
		if err != nil {
			return fmt.Errorf("%s: %v", scenario, err)
		}
		listed, err := callListEpisodes(pctx, r, args)
		if err != nil {
			return fmt.Errorf(
				"%s: the reference-time window %s was rejected: %v; the listing must accept bounded windows, inspect the failure and rerun",
				scenario, w.ID, err)
		}
		before, beforeOK := referenceInstant(w.Before)
		after, afterOK := referenceInstant(w.After)
		checked := 0
		var newest time.Time
		for _, res := range listed.Results {
			ep, known := r.fixture.episodeByName(res.Name)
			if !known {
				continue
			}
			reference, dated := referenceInstant(ep.ReferenceTime)
			if !dated {
				continue
			}
			if beforeOK && reference.After(before) {
				return fmt.Errorf(
					"%s: window %s closed at %s but the listing returned episode %q referenced at %s; a returned episode must not lie beyond the requested upper bound",
					scenario, w.ID, w.Before, res.Name, ep.ReferenceTime)
			}
			if afterOK && reference.Before(after) {
				return fmt.Errorf(
					"%s: window %s opened at %s but the listing returned episode %q referenced at %s; a returned episode must not lie before the requested lower bound",
					scenario, w.ID, w.After, res.Name, ep.ReferenceTime)
			}
			if checked > 0 && reference.After(newest) {
				return fmt.Errorf(
					"%s: window %s listed episode %q (%s) after an episode referenced %s; the listing presents newest first",
					scenario, w.ID, res.Name, ep.ReferenceTime, newest.Format(time.RFC3339))
			}
			newest = reference
			checked++
		}
		verdict := VerdictPass
		reason := ""
		if checked == 0 {
			verdict = VerdictNotApplicable
			reason = "no returned episode matches a dated fixture episode, so the window bounds cannot be checked against the display-only envelope"
		}
		if err := recordMutationObservation(r, Observation{
			Scenario: scenario,
			Tier:     TierContract,
			Verdict:  verdict,
			Reason:   reason,
			Values: map[string]string{
				"window":   w.ID,
				"before":   w.Before,
				"after":    w.After,
				"returned": strconv.Itoa(len(listed.Results)),
				"checked":  strconv.Itoa(checked),
			},
		}); err != nil {
			return err
		}
	}
	return nil
}

// callListEpisodes runs get_episodes with a raw argument object, because the
// validation cases need the exact literal (an omitted limit, a JSON null, and a
// negative integer are not expressible through one Go struct).
func callListEpisodes(pctx context.Context, r *run, argsJSON string) (envelope.EpisodeEnvelope, error) {
	raw, err := callTool(pctx, r, graphtools.ToolNameGetEpisodes, argsJSON)
	if err != nil {
		return envelope.EpisodeEnvelope{}, fmt.Errorf(
			"the get_episodes call with arguments %s failed: %v; inspect the failure and rerun", argsJSON, err)
	}
	var env envelope.EpisodeEnvelope
	if err := json.Unmarshal([]byte(raw), &env); err != nil {
		return envelope.EpisodeEnvelope{}, fmt.Errorf(
			"the get_episodes reply for arguments %s is not the episode envelope: %v; the verbatim reply is in the evidence record — inspect it and rerun",
			argsJSON, err)
	}
	return env, nil
}

func marshalNodeUUIDArg(nodeUUID string) (string, error) {
	payload, err := json.Marshal(nodeDeleteCallArgs{NodeUUID: nodeUUID})
	if err != nil {
		return "", fmt.Errorf(
			"the delete_entity_node arguments for node %s could not be encoded: %v; this is a harness defect, inspect the call site and rerun", nodeUUID, err)
	}
	return string(payload), nil
}

// decodeDeleteCount decodes the count-only deletion envelope.
func decodeDeleteCount(raw string) (int, error) {
	var env deleteCountEnvelope
	if err := json.Unmarshal([]byte(raw), &env); err != nil {
		return 0, fmt.Errorf(
			"a deletion count envelope could not be decoded: %v; the verbatim reply is in the evidence record — inspect it and rerun", err)
	}
	return env.Deleted, nil
}

// --- Observation and list helpers

// recordMutationObservation appends one mutation observation through the frozen
// seam. A rejection is a harness defect and fails the scenario.
func recordMutationObservation(r *run, o Observation) error {
	if err := r.addObservation(o); err != nil {
		return fmt.Errorf("could not record the %s observation: %w", o.Scenario, err)
	}
	return nil
}

// nodeUUIDsOf lists the non-empty node UUIDs of an association envelope, in the
// envelope's (UUID-sorted) order.
func nodeUUIDsOf(view envelope.EpisodeEntitiesEnvelope) []string {
	out := make([]string, 0, len(view.Nodes))
	for _, node := range view.Nodes {
		if node.UUID != "" {
			out = append(out, node.UUID)
		}
	}
	return out
}

// uniqueUUIDs drops duplicates and empty values, preserving first-seen order.
func uniqueUUIDs(values []string) []string {
	seen := make(map[string]struct{}, len(values))
	out := make([]string, 0, len(values))
	for _, value := range values {
		if value == "" {
			continue
		}
		if _, duplicate := seen[value]; duplicate {
			continue
		}
		seen[value] = struct{}{}
		out = append(out, value)
	}
	return out
}

// priorSummaryEmpty reports whether a stored summary is empty. The comparison
// is deliberately strict, mirroring the removal path verbatim: production
// treats any non-empty stored summary, whitespace-only included, as the prior
// summary a survivor keeps. Trimming here would classify a whitespace-only
// summary as empty, demand the complete branch, and turn a correct live removal
// into a false contract failure.
func priorSummaryEmpty(summary string) bool {
	return summary == ""
}

// summaryPresence renders a stored summary as a single token.
func summaryPresence(summary string) string {
	return summaryStateToken(priorSummaryEmpty(summary))
}

// summaryStateToken renders the emptiness of a stored summary as the token
// vocabulary the observations and failure texts share.
func summaryStateToken(empty bool) string {
	if empty {
		return "empty"
	}
	return "present"
}

// --- Database assertions (verification connection, group-scoped, statements only)

// The statements below interpolate no identifiers: the group, UUIDs, and
// episode lists cross the seam as parameters, and the group is the exact
// decimal chat identifier with no prefix.
const (
	mutationEdgeCountCypher = `MATCH ()-[e:RELATES_TO {uuid: $uuid, group_id: $group}]->() RETURN count(e) AS n`

	mutationNodeCountCypher = `MATCH (n:Entity {uuid: $uuid, group_id: $group}) RETURN count(n) AS n`

	mutationEpisodeCountCypher = `MATCH (n:Episodic {uuid: $uuid, group_id: $group}) RETURN count(n) AS n`

	mutationMentionsCountCypher = `MATCH (e:Episodic {uuid: $uuid, group_id: $group})-[m:MENTIONS {group_id: $group}]->() RETURN count(m) AS n`

	mutationEpisodeGroupCountCypher = `MATCH (n:Episodic {group_id: $group}) RETURN count(n) AS n`

	mutationProvenanceCarrierCountCypher = `MATCH ()-[e:RELATES_TO {group_id: $group}]->() WHERE $uuid IN e.episodes RETURN count(e) AS n`

	mutationSurvivingNodesCypher = `MATCH (n:Entity {group_id: $group}) WHERE n.uuid IN $uuids RETURN n.uuid AS uuid`

	mutationNodeMentionerCountCypher = `MATCH (e:Episodic {group_id: $group})-[m:MENTIONS {group_id: $group}]->(n:Entity {uuid: $uuid, group_id: $group}) RETURN count(DISTINCT e) AS n`

	mutationNodeSummaryCypher = `MATCH (n:Entity {uuid: $uuid, group_id: $group}) RETURN coalesce(n.summary, '') AS summary`

	mutationAnyOtherRelatesToCypher = `MATCH ()-[e:RELATES_TO {group_id: $group}]->() WHERE e.uuid <> $uuid RETURN e.uuid AS uuid LIMIT 1`
)

// cypherCountValue runs one single-row count statement on the verification
// connection. A failed read is never reported as a zero count.
func cypherCountValue(ctx context.Context, driver neo4j.DriverWithContext, database, purpose, cypher string, params map[string]any) (int64, error) {
	records, err := queryRecords(ctx, driver, database, cypher, params)
	if err != nil {
		return 0, fmt.Errorf(
			"the mutation %s statement failed on database %q: %v; verify the Memgraph container is reachable and rerun",
			purpose, database, err)
	}
	if len(records) != 1 {
		return 0, fmt.Errorf(
			"the mutation %s statement returned %d rows on database %q, want exactly one; a count aggregate must produce a single row — inspect the statement and rerun",
			purpose, len(records), database)
	}
	count, err := recordInt64(records[0], "n")
	if err != nil {
		return 0, fmt.Errorf("the mutation %s statement: %w", purpose, err)
	}
	return count, nil
}

// cypherEdgeExists reports whether one RELATES_TO edge exists in one group.
func cypherEdgeExists(ctx context.Context, driver neo4j.DriverWithContext, database, group, edgeUUID string) (bool, error) {
	count, err := cypherCountValue(ctx, driver, database, "RELATES_TO edge existence", mutationEdgeCountCypher,
		map[string]any{"uuid": edgeUUID, "group": group})
	if err != nil {
		return false, err
	}
	return count > 0, nil
}

// cypherNodeExists reports whether one Entity node exists in one group.
func cypherNodeExists(ctx context.Context, driver neo4j.DriverWithContext, database, group, nodeUUID string) (bool, error) {
	count, err := cypherCountValue(ctx, driver, database, "Entity node existence", mutationNodeCountCypher,
		map[string]any{"uuid": nodeUUID, "group": group})
	if err != nil {
		return false, err
	}
	return count > 0, nil
}

// cypherEpisodeExists reports whether one Episodic node exists in one group.
func cypherEpisodeExists(ctx context.Context, driver neo4j.DriverWithContext, database, group, episodeUUID string) (bool, error) {
	count, err := cypherCountValue(ctx, driver, database, "Episodic node existence", mutationEpisodeCountCypher,
		map[string]any{"uuid": episodeUUID, "group": group})
	if err != nil {
		return false, err
	}
	return count > 0, nil
}

// cypherMentionsCount counts MENTIONS edges from one episode in one group.
func cypherMentionsCount(ctx context.Context, driver neo4j.DriverWithContext, database, group, episodeUUID string) (int, error) {
	count, err := cypherCountValue(ctx, driver, database, "MENTIONS edge count", mutationMentionsCountCypher,
		map[string]any{"uuid": episodeUUID, "group": group})
	if err != nil {
		return 0, err
	}
	return int(count), nil
}

// cypherCountEpisodes counts Episodic nodes in one group (the independent limit
// oracle; never another get_episodes call, which would be circular).
func cypherCountEpisodes(ctx context.Context, driver neo4j.DriverWithContext, database, group string) (int64, error) {
	return cypherCountValue(ctx, driver, database, "Episodic node count", mutationEpisodeGroupCountCypher,
		map[string]any{"group": group})
}

// cypherNoEpisodeInEdgeProvenance reports whether NO RELATES_TO edge in the
// group still lists the given episode UUID in its episodes property. The boolean
// sense matches the name: true means the provenance is clean.
func cypherNoEpisodeInEdgeProvenance(ctx context.Context, driver neo4j.DriverWithContext, database, group, episodeUUID string) (bool, error) {
	count, err := cypherCountValue(ctx, driver, database, "edge provenance carrier", mutationProvenanceCarrierCountCypher,
		map[string]any{"uuid": episodeUUID, "group": group})
	if err != nil {
		return false, err
	}
	return count == 0, nil
}

// cypherSurvivingNodeUUIDs returns the subset of the supplied node UUIDs that
// still exists in the group.
func cypherSurvivingNodeUUIDs(ctx context.Context, driver neo4j.DriverWithContext, database, group string, nodeUUIDs []string) ([]string, error) {
	if len(nodeUUIDs) == 0 {
		return nil, nil
	}
	records, err := queryRecords(ctx, driver, database, mutationSurvivingNodesCypher,
		map[string]any{"group": group, "uuids": nodeUUIDs})
	if err != nil {
		return nil, fmt.Errorf(
			"the mutation survivor statement failed on database %q for group %s: %v; verify the Memgraph container is reachable and rerun",
			database, group, err)
	}
	seen := make(map[string]struct{}, len(records))
	surviving := make([]string, 0, len(records))
	for _, record := range records {
		nodeUUID, err := recordString(record, "uuid")
		if err != nil {
			return nil, fmt.Errorf("the mutation survivor statement: %w", err)
		}
		if _, duplicate := seen[nodeUUID]; duplicate {
			continue
		}
		seen[nodeUUID] = struct{}{}
		surviving = append(surviving, nodeUUID)
	}
	return surviving, nil
}

// cypherNodeMentionerCount counts the distinct episodes still mentioning one
// entity in the group.
func cypherNodeMentionerCount(ctx context.Context, driver neo4j.DriverWithContext, database, group, nodeUUID string) (int, error) {
	count, err := cypherCountValue(ctx, driver, database, "node mentioner count", mutationNodeMentionerCountCypher,
		map[string]any{"uuid": nodeUUID, "group": group})
	if err != nil {
		return 0, err
	}
	return int(count), nil
}

// cypherNodeSummary reads one entity's stored summary in the group.
func cypherNodeSummary(ctx context.Context, driver neo4j.DriverWithContext, database, group, nodeUUID string) (string, error) {
	records, err := queryRecords(ctx, driver, database, mutationNodeSummaryCypher,
		map[string]any{"uuid": nodeUUID, "group": group})
	if err != nil {
		return "", fmt.Errorf(
			"the mutation node-summary statement failed on database %q for node %s in group %s: %v; verify the Memgraph container is reachable and rerun",
			database, nodeUUID, group, err)
	}
	if len(records) != 1 {
		return "", fmt.Errorf(
			"the mutation node-summary statement returned %d rows for node %s in group %s, want exactly one; a survivor read must resolve its node — inspect the node row and rerun",
			len(records), nodeUUID, group)
	}
	return recordString(records[0], "summary")
}

// cypherAnyRelatesToUUID returns one RELATES_TO edge UUID in the group other
// than the excluded one: the surviving-row witness for the edge deletion.
func cypherAnyRelatesToUUID(ctx context.Context, driver neo4j.DriverWithContext, database, group, excludeUUID string) (string, error) {
	records, err := queryRecords(ctx, driver, database, mutationAnyOtherRelatesToCypher,
		map[string]any{"group": group, "uuid": excludeUUID})
	if err != nil {
		return "", fmt.Errorf(
			"the mutation surviving-edge statement failed on database %q for group %s: %v; verify the Memgraph container is reachable and rerun",
			database, group, err)
	}
	if len(records) == 0 {
		return "", fmt.Errorf(
			"the mutation surviving-edge statement found no RELATES_TO edge in group %s besides %s; the ingestion phase recorded relationship edges, so the graph lost them before the mutation phase — inspect the earlier observations and rerun",
			group, excludeUUID)
	}
	return recordString(records[0], "uuid")
}

// --- Presence assertion wrappers

func requireEdgePresent(ctx context.Context, driver neo4j.DriverWithContext, database, group, edgeUUID, purpose string) error {
	exists, err := cypherEdgeExists(ctx, driver, database, group, edgeUUID)
	if err != nil {
		return err
	}
	if !exists {
		return fmt.Errorf(
			"%s: the RELATES_TO edge %s is absent from group %s; inspect the write path and the group scoping, then rerun",
			purpose, edgeUUID, group)
	}
	return nil
}

func requireEdgeAbsent(ctx context.Context, driver neo4j.DriverWithContext, database, group, edgeUUID, purpose string) error {
	exists, err := cypherEdgeExists(ctx, driver, database, group, edgeUUID)
	if err != nil {
		return err
	}
	if exists {
		return fmt.Errorf(
			"%s: the RELATES_TO edge %s is still present in group %s; inspect the deletion seam and rerun",
			purpose, edgeUUID, group)
	}
	return nil
}

func requireNodePresent(ctx context.Context, driver neo4j.DriverWithContext, database, group, nodeUUID, purpose string) error {
	exists, err := cypherNodeExists(ctx, driver, database, group, nodeUUID)
	if err != nil {
		return err
	}
	if !exists {
		return fmt.Errorf(
			"%s: the Entity node %s is absent from group %s; inspect the removal rules and the group scoping, then rerun",
			purpose, nodeUUID, group)
	}
	return nil
}

func requireNodeAbsent(ctx context.Context, driver neo4j.DriverWithContext, database, group, nodeUUID, purpose string) error {
	exists, err := cypherNodeExists(ctx, driver, database, group, nodeUUID)
	if err != nil {
		return err
	}
	if exists {
		return fmt.Errorf(
			"%s: the Entity node %s is still present in group %s; inspect the removal rules and rerun",
			purpose, nodeUUID, group)
	}
	return nil
}
