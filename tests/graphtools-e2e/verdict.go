package main

// Pure verdict layer of the verification command: envelope contract checks,
// cluster keying with provenance and anchor fallback, two-tier
// classification, empty-answer disambiguation, rank-gap computation, and the
// round-level non-emptiness and query-divergence predicates.
//
// Every function here is pure: no I/O, no logging, no context, no model, no
// database. TASK-013 evaluates these per round; TASK-014 consumes the exit
// policy; TASK-015 appends traffic-derived margin code below this point.

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
)

// EnvelopeKind selects the contract a raw envelope is checked against.
// The two kinds have different mandatory field sets; a check belonging to
// one kind must never be applied to the other.
type EnvelopeKind int

const (
	KindNodes EnvelopeKind = iota
	KindFacts
)

// EnvelopeCaps carries the effective configured limits the contract checks
// enforce. The caller derives it from config.GraphMemorySearchConfig; this
// layer stays free of configuration imports.
type EnvelopeCaps struct {
	NodeCap           int
	FactsCap          int
	OverfetchFactor   int
	ResultBudgetBytes int
}

// The exact field sets of the two envelope kinds, as produced by
// internal/ai/memory/envelope. Fact row and endpoint optional fields exist
// because of omitempty; node rows always emit every field.
var (
	nodeTopRequired = []string{"results", "truncated"}
	nodeRowRequired = []string{"uuid", "name", "type", "summary"}

	factTopRequired    = []string{"evaluated_at", "basis", "results", "candidate_limit", "scan_limited", "truncated"}
	factTopOptional    = []string{"comparison_pairs"}
	comparisonRequired = []string{"fact_uuids", "temporal_overlap"}
	factRowRequired    = []string{"uuid", "text", "source", "target", "validity_status"}
	factRowOptional    = []string{"name", "episodes", "valid_at", "invalid_at"}
	endpointRequired   = []string{"uuid"}
	endpointOptional   = []string{"name", "name_missing"}
)

// CheckAndDecodeNodes validates one raw search_nodes envelope against the
// node contract and returns its rows in rank order. The contract: valid
// JSON object with no trailing data; top-level field set exactly
// {results, truncated}; every row carries {uuid, name, type, summary} and
// no unknown keys; len(results) <= NodeCap; len(raw) <= ResultBudgetBytes.
// Any violation is a contract failure whose error names the operation, the
// envelope kind, the offending field or limit, and a recovery clause.
func CheckAndDecodeNodes(raw string, caps EnvelopeCaps) ([]envelope.NodeResult, error) {
	const op = "search_nodes"

	top, err := decodeEnvelopeObject([]byte(raw), "top level", op)
	if err != nil {
		return nil, err
	}
	if err := checkKeySet(top, nodeTopRequired, nil, "top level", op); err != nil {
		return nil, err
	}
	if err := checkBudget(raw, caps.ResultBudgetBytes, op); err != nil {
		return nil, err
	}
	rows, err := decodeResults(top["results"], op)
	if err != nil {
		return nil, err
	}
	if err := checkRowCount(len(rows), caps.NodeCap, "node", op); err != nil {
		return nil, err
	}
	for i, rowRaw := range rows {
		row, err := decodeEnvelopeObject(rowRaw, rowWhat(i), op)
		if err != nil {
			return nil, err
		}
		if err := checkKeySet(row, nodeRowRequired, nil, rowWhat(i), op); err != nil {
			return nil, err
		}
	}

	var env envelope.NodeEnvelope
	if err := json.Unmarshal([]byte(raw), &env); err != nil {
		return nil, fmt.Errorf(
			"%s envelope contract check failed: the payload does not decode into the node envelope (%s); inspect the raw envelope artifact and report the regression",
			op, err,
		)
	}
	return env.Results, nil
}

// CheckAndDecodeFacts validates one raw search_memory_facts envelope against
// the fact contract and returns its rows in rank order. The contract: valid
// JSON object; top-level field set exactly {evaluated_at, basis, results, candidate_limit,
// scan_limited, truncated}, optionally with comparison_pairs. Metadata remains
// present when results is empty; candidate_limit == FactsCap*OverfetchFactor;
// every row carries {uuid, text, source, target, validity_status} with optional {name,
// episodes, valid_at, invalid_at} and no unknown keys; each endpoint carries
// {uuid} with optional {name, name_missing}; len(results) <= FactsCap;
// len(raw) <= ResultBudgetBytes. No count-to-scan_limited comparison is
// performed: the dynamic rerank window makes it meaningless.
func CheckAndDecodeFacts(raw string, caps EnvelopeCaps) ([]envelope.FactResult, error) {
	const op = "search_memory_facts"

	top, err := decodeEnvelopeObject([]byte(raw), "top level", op)
	if err != nil {
		return nil, err
	}
	if err := checkKeySet(top, factTopRequired, factTopOptional, "top level", op); err != nil {
		return nil, err
	}
	if err := checkBudget(raw, caps.ResultBudgetBytes, op); err != nil {
		return nil, err
	}
	if err := checkCandidateLimit(top["candidate_limit"], caps, op); err != nil {
		return nil, err
	}
	rows, err := decodeResults(top["results"], op)
	if err != nil {
		return nil, err
	}
	if err := checkRowCount(len(rows), caps.FactsCap, "fact", op); err != nil {
		return nil, err
	}
	for i, rowRaw := range rows {
		row, err := decodeEnvelopeObject(rowRaw, rowWhat(i), op)
		if err != nil {
			return nil, err
		}
		if err := checkKeySet(row, factRowRequired, factRowOptional, rowWhat(i), op); err != nil {
			return nil, err
		}
		for _, endpoint := range []string{"source", "target"} {
			what := fmt.Sprintf("%s %s endpoint", rowWhat(i), endpoint)
			endpointObj, err := decodeEnvelopeObject(row[endpoint], what, op)
			if err != nil {
				return nil, err
			}
			if err := checkKeySet(endpointObj, endpointRequired, endpointOptional, what, op); err != nil {
				return nil, err
			}
		}
	}

	var env envelope.FactEnvelope
	if err := json.Unmarshal([]byte(raw), &env); err != nil {
		return nil, fmt.Errorf(
			"%s envelope contract check failed: the payload does not decode into the fact envelope (%s); inspect the raw envelope artifact and report the regression",
			op, err,
		)
	}
	if _, err := time.Parse(time.RFC3339Nano, env.EvaluatedAt); err != nil {
		return nil, fmt.Errorf("%s envelope contract check failed: evaluated_at must be an RFC3339 instant; inspect the raw envelope artifact", op)
	}
	if env.Basis != "as_of" && env.Basis != "server_time" {
		return nil, fmt.Errorf("%s envelope contract check failed: basis must be as_of or server_time; inspect the raw envelope artifact", op)
	}
	for i, fact := range env.Results {
		switch fact.ValidityStatus {
		case "ended", "not_started", "within_stored_bounds", "unknown":
		default:
			return nil, fmt.Errorf("%s envelope contract check failed: row %d validity_status is unrecognized; inspect the raw envelope artifact", op, i)
		}
	}
	if pairs, present := top["comparison_pairs"]; present {
		if err := checkFactComparisons(pairs, env.Results, op); err != nil {
			return nil, err
		}
	}
	return env.Results, nil
}

func checkFactComparisons(raw json.RawMessage, facts []envelope.FactResult, op string) error {
	var pairs []json.RawMessage
	if err := json.Unmarshal(raw, &pairs); err != nil || pairs == nil {
		return fmt.Errorf("%s envelope contract check failed: comparison_pairs must be an array; inspect the raw envelope artifact and report the regression", op)
	}
	if len(pairs) > max(0, len(facts)-1) {
		return fmt.Errorf("%s envelope contract check failed: comparison_pairs count %d exceeds the returned-fact bound; inspect the raw envelope artifact and report the regression", op, len(pairs))
	}
	returned := make(map[string]bool, len(facts))
	for _, fact := range facts {
		returned[fact.UUID] = true
	}
	for i, pairRaw := range pairs {
		what := fmt.Sprintf("comparison_pairs row %d", i+1)
		pair, err := decodeEnvelopeObject(pairRaw, what, op)
		if err != nil {
			return err
		}
		if err := checkKeySet(pair, comparisonRequired, nil, what, op); err != nil {
			return err
		}
		var ids []string
		if err := json.Unmarshal(pair["fact_uuids"], &ids); err != nil || len(ids) != 2 {
			return fmt.Errorf("%s envelope contract check failed: %s fact_uuids must contain two strings; inspect the raw envelope artifact and report the regression", op, what)
		}
		if ids[0] == ids[1] {
			return fmt.Errorf("%s envelope contract check failed: %s must reference distinct facts; inspect the raw envelope artifact and report the regression", op, what)
		}
		for _, id := range ids {
			if id == "" || !returned[id] {
				return fmt.Errorf("%s envelope contract check failed: %s references %q instead of a returned fact; inspect the raw envelope artifact and report the regression", op, what, id)
			}
		}
		var overlap string
		if err := json.Unmarshal(pair["temporal_overlap"], &overlap); err != nil || (overlap != "overlap" && overlap != "unknown") {
			return fmt.Errorf("%s envelope contract check failed: %s temporal_overlap must be overlap or unknown; inspect the raw envelope artifact and report the regression", op, what)
		}
	}
	return nil
}

// rowWhat names row index i (1-based) in error messages.
func rowWhat(i int) string {
	return fmt.Sprintf("row %d", i+1)
}

// decodeEnvelopeObject decodes one JSON value as an object. It rejects
// non-object values and JSON null so a scalar or null row can never pass a
// key-set check by accident.
func decodeEnvelopeObject(data []byte, what, op string) (map[string]json.RawMessage, error) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(data, &obj); err != nil {
		return nil, fmt.Errorf(
			"%s envelope contract check failed: %s does not decode as a JSON object (%s); the envelope drifts from the documented contract; inspect the raw envelope artifact and report the regression",
			op, what, err,
		)
	}
	if obj == nil {
		return nil, fmt.Errorf(
			"%s envelope contract check failed: %s is JSON null, not an object; the envelope drifts from the documented contract; inspect the raw envelope artifact and report the regression",
			op, what,
		)
	}
	return obj, nil
}

// checkKeySet verifies an object's key set against the required fields plus
// an optional extension: every required field present, nothing outside the
// allowed set. Unknown keys are reported in sorted order so the error is
// deterministic.
func checkKeySet(obj map[string]json.RawMessage, required, optional []string, what, op string) error {
	for _, key := range required {
		if _, ok := obj[key]; !ok {
			return fmt.Errorf(
				"%s envelope contract check failed: %s is missing mandatory field %q from the required set {%s}; the envelope drifts from the documented contract; inspect the raw envelope artifact and report the regression",
				op, what, key, strings.Join(required, ", "),
			)
		}
	}
	for _, key := range slices.Sorted(maps.Keys(obj)) {
		if slices.Contains(required, key) || slices.Contains(optional, key) {
			continue
		}
		allowed := append(slices.Clone(required), optional...)
		return fmt.Errorf(
			"%s envelope contract check failed: %s carries field %q outside the allowed set {%s}; the tool returned a drifted contract; inspect the raw envelope artifact and report the regression",
			op, what, key, strings.Join(allowed, ", "),
		)
	}
	return nil
}

// decodeResults decodes the top-level results value as an array of raw rows.
func decodeResults(resultsRaw json.RawMessage, op string) ([]json.RawMessage, error) {
	var rows []json.RawMessage
	if err := json.Unmarshal(resultsRaw, &rows); err != nil {
		return nil, fmt.Errorf(
			"%s envelope contract check failed: top-level field \"results\" is not an array (%s); the envelope drifts from the documented contract; inspect the raw envelope artifact and report the regression",
			op, err,
		)
	}
	return rows, nil
}

// checkBudget enforces the serialized-byte budget. The raw string returned
// by Call is the encoded form, so its length is the honest measure.
func checkBudget(raw string, budget int, op string) error {
	if len(raw) > budget {
		return fmt.Errorf(
			"%s envelope contract check failed: the serialized envelope is %d bytes, over the configured budget of %d bytes; the encoder's budget clipping failed; report the regression with the raw envelope attached",
			op, len(raw), budget,
		)
	}
	return nil
}

// checkCandidateLimit verifies candidate_limit equals FactsCap *
// OverfetchFactor, the ranked window the shaper announces.
func checkCandidateLimit(limitRaw json.RawMessage, caps EnvelopeCaps, op string) error {
	var got int
	if err := json.Unmarshal(limitRaw, &got); err != nil {
		return fmt.Errorf(
			"%s envelope contract check failed: candidate_limit is not an integer (%s); the envelope drifts from the documented contract; inspect the raw envelope artifact and report the regression",
			op, err,
		)
	}
	want := caps.FactsCap * caps.OverfetchFactor
	if got != want {
		return fmt.Errorf(
			"%s envelope contract check failed: candidate_limit is %d, want FactsCap(%d) * OverfetchFactor(%d) = %d; the effective configuration and the envelope disagree; re-derive EnvelopeCaps from the loaded config before reporting a tool regression",
			op, got, caps.FactsCap, caps.OverfetchFactor, want,
		)
	}
	return nil
}

// checkRowCount enforces the per-kind result cap the shaper applies.
func checkRowCount(count, limit int, kind, op string) error {
	if count > limit {
		return fmt.Errorf(
			"%s envelope contract check failed: results carries %d rows, over the configured %s cap of %d; the shaper failed to bound the envelope; report the regression with the raw envelope attached",
			op, count, kind, limit,
		)
	}
	return nil
}

// ClusterKey records which evidence decided a row's cluster assignment.
// It is reported per row so a verdict can be re-derived from the record.
type ClusterKey int

const (
	KeyProvenance ClusterKey = iota // fact row: episode UUIDs intersected with the ingestion map
	KeyAnchors                      // anchor substring hit in text/name/summary/endpoints
	KeyNone                         // unclusterable: neither evidence present or both ambiguous
)

// ClusterAssignment is one row's resolved cluster. Topic is the empty
// string exactly when Key is KeyNone. An unclusterable row is never guessed
// into a topic.
type ClusterAssignment struct {
	Topic string
	Key   ClusterKey
}

// KeyFactRow resolves a fact row's cluster. Provenance decides when the
// row's Episodes list intersected with provenance (episode UUID -> topic
// key, built at ingestion by TASK-010) yields EXACTLY ONE distinct topic.
// Absent, clipped, unknown, or multi-topic provenance falls back to anchors:
// case-insensitive substring search over the fact text AND both endpoint
// names. Anchors decide when EXACTLY ONE topic has a hit; zero or multiple
// topic hits yield KeyNone. anchors maps each topic key to its anchor
// substrings (the corpus fixture vocabulary, passed as plain data).
func KeyFactRow(row envelope.FactResult, provenance map[string]string, anchors map[string][]string) ClusterAssignment {
	topics := make(map[string]bool)
	for _, episodeUUID := range row.Episodes {
		if topic, known := provenance[episodeUUID]; known {
			topics[topic] = true
		}
	}
	if len(topics) == 1 {
		for topic := range topics {
			return ClusterAssignment{Topic: topic, Key: KeyProvenance}
		}
	}
	if topic, ok := anchorTopic([]string{row.Text, row.Source.Name, row.Target.Name}, anchors); ok {
		return ClusterAssignment{Topic: topic, Key: KeyAnchors}
	}
	return ClusterAssignment{Topic: "", Key: KeyNone}
}

// KeyNodeRow resolves a node row's cluster by anchors in name and summary
// only: node results carry no episode provenance. Case-insensitive
// substring; exactly one topic hit decides; zero or multiple hits yield
// KeyNone (an extraction that dropped the anchor word is unclusterable,
// never a wrong cluster).
func KeyNodeRow(row envelope.NodeResult, anchors map[string][]string) ClusterAssignment {
	if topic, ok := anchorTopic([]string{row.Name, row.Summary}, anchors); ok {
		return ClusterAssignment{Topic: topic, Key: KeyAnchors}
	}
	return ClusterAssignment{Topic: "", Key: KeyNone}
}

// RowVerdict is the per-row relevance outcome against the query's expected
// cluster.
type RowVerdict int

const (
	RowExpected RowVerdict = iota
	RowWrong
	RowUnclusterable
)

// ClassifyRow maps a cluster assignment to a row verdict. expectedTopic is
// the query's labeled cluster (a topic key, or "NONE" for the two off-topic
// queries; no row can ever be keyed to NONE, so any assigned row against a
// NONE expectation is RowWrong).
func ClassifyRow(assignment ClusterAssignment, expectedTopic string) RowVerdict {
	if assignment.Key == KeyNone {
		return RowUnclusterable
	}
	if assignment.Topic == expectedTopic {
		return RowExpected
	}
	return RowWrong
}

// EmptinessClass disambiguates an empty envelope for a topical query.
type EmptinessClass int

const (
	EmptinessExtractionMissing EmptinessClass = iota // the pool's kind stored no cluster content
	EmptinessRetrievalEmpty                          // content exists but retrieval returned nothing
)

// PoolKind names which search pool an empty envelope came from; the two
// pools read different node and fact populations.
type PoolKind int

const (
	PoolFacts PoolKind = iota
	PoolNodes
)

// PoolStored is the expected cluster's stored content, summed over the
// cluster's episodes from the extraction gate's per-episode counts.
type PoolStored struct {
	Nodes int
	Facts int
}

// ClassifyEmptiness is pool-aware: an empty pool whose OWN kind has zero
// stored cluster content classifies extraction-missing; retrieval-empty
// only when that pool's kind has stored content but returned nothing.
// LIMIT: partial extraction loss - some cluster content stored, the
// queried item missing - still classifies retrieval-empty; the oracle
// resolves zero-content pools only. A topic absent from the stored view
// reads as zero stored content. Keep it pure so verdict_test.go stays
// table-driven.
//
// Called only for topical queries; an empty NONE-labeled envelope is the
// off-topic PASS outcome, not an emptiness to disambiguate.
func ClassifyEmptiness(pool PoolKind, stored PoolStored) EmptinessClass {
	if (pool == PoolFacts && stored.Facts == 0) || (pool == PoolNodes && stored.Nodes == 0) {
		return EmptinessExtractionMissing
	}
	return EmptinessRetrievalEmpty
}

// CheckKind enumerates the verdict-producing checks so tier policy lives in
// one pure function instead of being scattered through scenario bodies.
type CheckKind int

const (
	CheckEnvelopeContract    CheckKind = iota // per-envelope shape/caps/budget/flags
	CheckNonEmptyPerTool                      // round: each tool returned >= 1 row
	CheckNonEmptyUnion                        // round: the union returned >= 1 row
	CheckQueryDivergenceKind                  // round: differing-cluster pair differs; suffixed Kind because the CheckQueryDivergence function owns the bare name
	CheckTopRank                              // relevance: protocol A1 top-rank expectation
	CheckOffTopicEmpty                        // relevance: NONE query returned nothing
	CheckCrossLangRescue                      // relevance: cross-language presence with reranker
	CheckRowCluster                           // relevance: per-row expected/wrong classification
	CheckQueryEmptiness                       // relevance: per-query emptiness disambiguation
)

// TierOf maps a check kind to its verdict tier (Decision 5). Contract and
// data-flow checks always affect the exit code; relevance checks affect it
// only under the strict-relevance option.
//
// POLICY TABLE (authoritative):
//
//	CheckEnvelopeContract, CheckNonEmptyPerTool, CheckNonEmptyUnion,
//	CheckQueryDivergenceKind                -> contract tier
//	CheckTopRank, CheckOffTopicEmpty, CheckCrossLangRescue,
//	CheckRowCluster, CheckQueryEmptiness    -> relevance tier
//
// Returns the Tier value frozen by TASK-001: TierContract ("contract") or
// TierRelevance ("relevance").
func TierOf(kind CheckKind) Tier {
	switch kind {
	case CheckEnvelopeContract, CheckNonEmptyPerTool, CheckNonEmptyUnion, CheckQueryDivergenceKind:
		return TierContract
	case CheckTopRank, CheckOffTopicEmpty, CheckCrossLangRescue, CheckRowCluster, CheckQueryEmptiness:
		return TierRelevance
	default:
		// An unknown kind stays in the non-gating tier so a newly added
		// check cannot turn a healthy run red by omission; the contract
		// tier is always an explicit opt-in.
		return TierRelevance
	}
}

// AffectsExit reports whether a failed verdict of the given tier changes the
// exit code: a contract-tier failure (VerdictFail) always; a relevance-tier
// failure (VerdictFlagged, per the frozen pairing rule) only when strict is
// true. This is the policy hinge TASK-014's exit decision consumes.
// VerdictPass and VerdictNotApplicable never affect the exit code regardless
// of tier; TASK-014's decideOutcome applies that verdict-level guard via
// the frozen runSummary counters (ContractFailed, RelevanceFlagged); this
// function answers the tier question only.
func AffectsExit(tier Tier, strict bool) bool {
	switch tier {
	case TierContract:
		return true
	case TierRelevance:
		return strict
	default:
		return false
	}
}

// RankGap is the envelope-derived companion observation to TASK-015's
// traffic-derived margin: the rank distance between the best expected-cluster
// row and the best wrong-cluster row in one ranked pool. Ranks are 1-based;
// zero means absent. Gap is defined only when both are present.
type RankGap struct {
	BestExpectedRank int
	BestWrongRank    int
	Gap              int // BestWrongRank - BestExpectedRank when Defined
	Defined          bool
}

// ComputeRankGap scans row verdicts in rank order (index 0 = top rank).
// Unclusterable rows participate in neither side. An empty pool yields the
// zero value with Defined=false.
func ComputeRankGap(verdicts []RowVerdict) RankGap {
	var gap RankGap
	for i, verdict := range verdicts {
		rank := i + 1
		if verdict == RowExpected && gap.BestExpectedRank == 0 {
			gap.BestExpectedRank = rank
		}
		if verdict == RowWrong && gap.BestWrongRank == 0 {
			gap.BestWrongRank = rank
		}
		if gap.BestExpectedRank != 0 && gap.BestWrongRank != 0 {
			break
		}
	}
	if gap.BestExpectedRank == 0 || gap.BestWrongRank == 0 {
		return gap
	}
	gap.Gap = gap.BestWrongRank - gap.BestExpectedRank
	gap.Defined = true
	return gap
}

// TopRankExpected reports whether the top-ranked row belongs to the expected
// cluster (protocol A1). An empty pool returns false.
func TopRankExpected(verdicts []RowVerdict) bool {
	return len(verdicts) > 0 && verdicts[0] == RowExpected
}

// AnyExpectedRow reports whether at least one row belongs to the expected
// cluster. This is the cross-language rescue predicate: presence of
// correct-cluster content despite the language mismatch, deliberately
// weaker than top rank. Evaluated only when a reranker is enabled;
// otherwise TASK-013 records the rescue verdict as not applicable.
func AnyExpectedRow(verdicts []RowVerdict) bool {
	return slices.Contains(verdicts, RowExpected)
}

// RoundCounts carries the round's per-tool row totals.
type RoundCounts struct {
	NodeRows int
	FactRows int
}

// NonEmptinessResult carries the three round-level contract outcomes. The
// per-tool checks exist because a union alone lets one live tool mask a dead
// one (FR-22): a fact search that lost its group binding produces valid
// empty envelopes that every per-envelope check passes.
type NonEmptinessResult struct {
	NodesNonEmpty bool
	FactsNonEmpty bool
	UnionNonEmpty bool
}

// CheckNonEmptiness evaluates the per-tool and union invariants. An all-empty
// round fails all three; a mostly-empty round with one hit passes all three;
// a round where one tool is entirely empty fails that tool's check while the
// union passes. Never not-applicable: a filtered retrieval round still
// evaluates these (that is what the contract-tier demonstration proves).
func CheckNonEmptiness(counts RoundCounts) NonEmptinessResult {
	return NonEmptinessResult{
		NodesNonEmpty: counts.NodeRows > 0,
		FactsNonEmpty: counts.FactRows > 0,
		UnionNonEmpty: counts.NodeRows+counts.FactRows > 0,
	}
}

// QueryRowSet is one query's returned row-UUID identity: the union of both
// pools' row UUIDs (node and fact UUIDs are distinct populations).
type QueryRowSet struct {
	QueryID       string
	ExpectedTopic string
	UUIDs         map[string]struct{}
}

// DivergenceOutcome is the query-divergence check result.
type DivergenceOutcome int

const (
	DivergencePass DivergenceOutcome = iota
	DivergenceFail
	DivergenceNotApplicable
)

// CheckQueryDivergence evaluates FR-24: among pairs of queries whose expected
// clusters DIFFER, at least one pair must have differing UUID sets. If the
// query argument stops reaching the seam, every query returns the same
// recency-ordered top-N and all sets coincide; this check catches that
// while shape, cap, budget, and non-emptiness checks pass. Same-cluster
// pairs are excluded entirely: two queries targeting the same cluster may
// legitimately return identical rows. A pair whose UUID sets are BOTH empty
// is excluded as well (E19): an empty-vs-empty pair carries no divergence
// evidence, so an all-empty round yields DivergenceNotApplicable instead of
// a failure, while identical NON-empty sets across differing-cluster labels
// still fail. No qualifying pair at all yields DivergenceNotApplicable,
// recorded rather than failed.
func CheckQueryDivergence(sets []QueryRowSet) DivergenceOutcome {
	qualifying := 0
	for i := range len(sets) {
		for j := i + 1; j < len(sets); j++ {
			if sets[i].ExpectedTopic == sets[j].ExpectedTopic {
				continue
			}
			if len(sets[i].UUIDs) == 0 && len(sets[j].UUIDs) == 0 {
				continue
			}
			qualifying++
			if !sameUUIDSet(sets[i].UUIDs, sets[j].UUIDs) {
				return DivergencePass
			}
		}
	}
	if qualifying == 0 {
		return DivergenceNotApplicable
	}
	return DivergenceFail
}

// sameUUIDSet reports whether two row-UUID sets hold the same members.
func sameUUIDSet(a, b map[string]struct{}) bool {
	if len(a) != len(b) {
		return false
	}
	for uuid := range a {
		if _, ok := b[uuid]; !ok {
			return false
		}
	}
	return true
}

// anchorTopic is the single-topic resolver: it returns the one topic whose
// anchors hit any of texts, and ok=false when zero or multiple topics hit.
// The per-text match calls containsAnchor (the shared case-insensitive
// substring predicate frozen in TASK-003's corpus.go) so fixture validation
// and verdict keying cannot drift. Multi-hit ambiguity is never resolved by
// map iteration order or priority.
func anchorTopic(texts []string, anchors map[string][]string) (topic string, ok bool) {
	hits := make(map[string]bool, len(anchors))
	for key, topicAnchors := range anchors {
		for _, text := range texts {
			if containsAnchor(text, topicAnchors) {
				hits[key] = true
				break
			}
		}
	}
	if len(hits) != 1 {
		return "", false
	}
	for key := range hits {
		return key, true
	}
	return "", false
}

// MarginDialect names the wire protocol a margin was parsed from. The two
// dialects return different native score scales: TEI carries the endpoint's
// scores (the client always sends raw_scores=false, so a conforming endpoint
// returns normalized probabilities); llama.cpp carries RAW LOGITS (the
// production client sigmoid-normalizes after parsing, so the recorded wire
// value is pre-sigmoid). Margins use wire values verbatim; nothing here
// normalizes.
type MarginDialect string

const (
	DialectTEI      MarginDialect = "tei"
	DialectLlamaCpp MarginDialect = "llamacpp"
)

// DocumentScore is one request document joined to its native wire score.
// Index is the position in the request's ordered document list. Assignment
// keys the document by anchors only: wire documents are bare strings with no
// UUIDs or episode provenance, so the provenance keying path is unavailable.
// KeyNone documents join neither margin side.
type DocumentScore struct {
	Index      int
	Text       string
	Score      float64 // native wire scale, never normalized
	Assignment ClusterAssignment
}

// TrafficMargin is one recorded exchange's margin observation. Gap =
// BestExpectedScore - BestWrongScore on the native wire scale, defined only
// when both sides have at least one clustered document (the zero scores of an
// undefined margin carry no meaning). Recorded as relevance-tier evidence;
// never thresholded.
type TrafficMargin struct {
	Dialect           MarginDialect
	Documents         []DocumentScore
	BestExpectedScore float64
	BestWrongScore    float64
	Gap               float64
	Defined           bool
}

// DeriveTrafficMargin joins one recorded reranker exchange's request
// documents to its response scores and computes the expected-vs-wrong
// cluster gap on the native wire scale. The join is by the RESPONSE ENTRY'S
// INDEX FIELD into the request's ordered document list; the response array
// order carries no meaning in either dialect.
//
// Parameters:
//   - protocol: the configured wire protocol (rerankers.Entry.Protocol);
//     empty normalizes to "tei", mirroring crossencoder.New. An unknown
//     value is a reported error, never a guess.
//   - requestBody, responseBody: the verbatim recorded bodies (TASK-004's
//     traffic entries).
//   - expectedTopic: the query's labeled cluster.
//   - anchors: the corpus anchor vocabulary (the same map TASK-012 keying
//     uses).
//
// Returns a TrafficMargin with the dialect named and scores verbatim from
// the wire, or a self-contained error REPORT (operation, dialect, offending
// shape, recovery clause) on a dialect mismatch, a coverage violation, or an
// unparseable body. The caller records an error as a flagged relevance-tier
// observation; a mismatch is never silently parsed as the other dialect.
//
// The caller invokes this only when a reranker is configured AND an exchange
// was recorded during the search call. A reranker that is not configured, or
// a call whose candidate list was empty (both production clients return
// without any HTTP request for an empty list, so no exchange exists), is the
// caller's not-applicable path; this function is never invoked for it.
func DeriveTrafficMargin(protocol string, requestBody, responseBody []byte, expectedTopic string, anchors map[string][]string) (TrafficMargin, error) {
	dialect, err := resolveMarginDialect(protocol)
	if err != nil {
		return TrafficMargin{}, err
	}
	docs, err := parseRerankRequest(dialect, requestBody)
	if err != nil {
		return TrafficMargin{}, err
	}
	if len(docs) == 0 {
		return TrafficMargin{}, fmt.Errorf(
			"reranker margin derivation failed: configured dialect %q received a request whose document list is empty; both production reranker clients skip the HTTP call for an empty list, so a real recording never carries one — inspect the recorded traffic artifact and report the finding",
			dialect,
		)
	}
	scores, err := parseRerankResponse(dialect, responseBody)
	if err != nil {
		return TrafficMargin{}, err
	}
	if err := checkMarginCoverage(scores, len(docs), dialect); err != nil {
		return TrafficMargin{}, err
	}

	margin := TrafficMargin{Dialect: dialect, Documents: make([]DocumentScore, len(docs))}
	hasExpected := false
	hasWrong := false
	for i, text := range docs {
		assignment := ClusterAssignment{Topic: "", Key: KeyNone}
		if topic, ok := anchorTopic([]string{text}, anchors); ok {
			assignment = ClusterAssignment{Topic: topic, Key: KeyAnchors}
		}
		doc := DocumentScore{Index: i, Text: text, Score: scores[i], Assignment: assignment}
		margin.Documents[i] = doc
		switch {
		case assignment.Key == KeyNone:
			// Unclusterable documents join neither side.
		case assignment.Topic == expectedTopic:
			if !hasExpected || doc.Score > margin.BestExpectedScore {
				margin.BestExpectedScore = doc.Score
				hasExpected = true
			}
		default:
			if !hasWrong || doc.Score > margin.BestWrongScore {
				margin.BestWrongScore = doc.Score
				hasWrong = true
			}
		}
	}
	margin.Defined = hasExpected && hasWrong
	if margin.Defined {
		margin.Gap = margin.BestExpectedScore - margin.BestWrongScore
	}
	return margin, nil
}

// resolveMarginDialect normalizes the configured protocol to a margin
// dialect. Empty means TEI, exactly as crossencoder.New resolves it.
func resolveMarginDialect(protocol string) (MarginDialect, error) {
	switch protocol {
	case "", string(DialectTEI):
		return DialectTEI, nil
	case string(DialectLlamaCpp):
		return DialectLlamaCpp, nil
	default:
		return "", fmt.Errorf(
			"reranker margin derivation failed: configured reranker protocol %q is neither \"tei\" nor \"llamacpp\"; fix the reranker protocol configuration to a supported dialect, then rerun",
			protocol,
		)
	}
}

// rerankRequestProbe decodes both dialects' document-list fields as pointers
// so an absent field is distinguishable from an empty list, and so a request
// carrying the OTHER dialect's field is detectable. Other request fields
// (query, model, raw_scores, ...) are ignored.
type rerankRequestProbe struct {
	Texts     *[]string `json:"texts"`
	Documents *[]string `json:"documents"`
}

// parseRerankRequest extracts the ordered document list for the configured
// dialect and reports a request that carries the other dialect's document
// field as a mismatch instead of guessing.
func parseRerankRequest(dialect MarginDialect, body []byte) ([]string, error) {
	var probe rerankRequestProbe
	if err := json.Unmarshal(body, &probe); err != nil {
		return nil, fmt.Errorf(
			"reranker margin derivation failed: configured dialect %q received a request body that does not decode as a JSON object carrying a document list (%s); the recorded exchange is malformed — inspect the recorded traffic artifact and report the finding",
			dialect, err,
		)
	}
	switch dialect {
	case DialectTEI:
		if probe.Texts == nil {
			if probe.Documents != nil {
				return nil, fmt.Errorf(
					"reranker margin derivation failed: configured dialect %q sends requests whose document list is the \"texts\" field, but the recorded request carries \"documents\" (llama.cpp shape); the endpoint speaks a different protocol than configured — fix the reranker protocol configuration or the endpoint, then rerun",
					dialect,
				)
			}
			return nil, fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q received a request whose \"texts\" document list is absent; the recorded exchange is not a reranker request — inspect the recorded traffic artifact and report the finding",
				dialect,
			)
		}
		return *probe.Texts, nil
	case DialectLlamaCpp:
		if probe.Documents == nil {
			if probe.Texts != nil {
				return nil, fmt.Errorf(
					"reranker margin derivation failed: configured dialect %q sends requests whose document list is the \"documents\" field, but the recorded request carries \"texts\" (TEI shape); the endpoint speaks a different protocol than configured — fix the reranker protocol configuration or the endpoint, then rerun",
					dialect,
				)
			}
			return nil, fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q received a request whose \"documents\" document list is absent; the recorded exchange is not a reranker request — inspect the recorded traffic artifact and report the finding",
				dialect,
			)
		}
		return *probe.Documents, nil
	default:
		return nil, fmt.Errorf(
			"reranker margin derivation failed: configured dialect %q is not a supported margin dialect; fix the reranker protocol configuration, then rerun",
			dialect,
		)
	}
}

// teiMarginEntry is one TEI response entry. Index and Score are pointers: an
// omitted or null field is an incomplete response that must fail, not a
// silent zero. TEI's optional text field is ignored by omission.
type teiMarginEntry struct {
	Index *int     `json:"index"`
	Score *float64 `json:"score"`
}

// llamacppMarginEntry is one llama.cpp response entry. Index and
// RelevanceScore are pointers for the same required-field semantics;
// RelevanceScore carries a RAW LOGIT, used verbatim (the production client
// applies sigmoid only after this layer's source of truth, the recorded
// wire).
type llamacppMarginEntry struct {
	Index          *int     `json:"index"`
	RelevanceScore *float64 `json:"relevance_score"`
}

// llamacppMarginResponse is the llama.cpp response envelope; the model,
// object, and usage metadata fields are optional and ignored by omission.
type llamacppMarginResponse struct {
	Results []llamacppMarginEntry `json:"results"`
}

// marginEntry is the dialect-neutral (index, score) pair both response
// parsers reduce to.
type marginEntry struct {
	Index *int
	Score *float64
}

// parseRerankResponse extracts index-to-score pairs for the configured
// dialect. A top-level JSON kind that disagrees with the configured dialect
// is a reported mismatch naming the other dialect's shape — the parser never
// falls through to the other dialect.
func parseRerankResponse(dialect MarginDialect, body []byte) (map[int]float64, error) {
	var top any
	if err := json.Unmarshal(body, &top); err != nil {
		return nil, fmt.Errorf(
			"reranker margin derivation failed: configured dialect %q received a response body that does not decode as JSON (%s); the recorded exchange is malformed — inspect the recorded traffic artifact and report the finding",
			dialect, err,
		)
	}
	switch top.(type) {
	case []any:
		if dialect == DialectLlamaCpp {
			return nil, fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q expects a top-level response object with a results field, but the recorded body is a top-level JSON array (the TEI response shape); the endpoint speaks a different protocol than configured — fix the reranker protocol configuration or the endpoint, then rerun",
				dialect,
			)
		}
		var entries []teiMarginEntry
		if err := json.Unmarshal(body, &entries); err != nil {
			return nil, fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q received a response array whose entries do not decode as {index, score} objects (%s); the recorded exchange is malformed — inspect the recorded traffic artifact and report the finding",
				dialect, err,
			)
		}
		converted := make([]marginEntry, len(entries))
		for i, entry := range entries {
			converted[i] = marginEntry{Index: entry.Index, Score: entry.Score}
		}
		return mapResponseScores(converted, dialect)
	case map[string]any:
		if dialect == DialectTEI {
			return nil, fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q expects a top-level response array, but the recorded body is a top-level JSON object (the llama.cpp response shape); the endpoint speaks a different protocol than configured — fix the reranker protocol configuration or the endpoint, then rerun",
				dialect,
			)
		}
		var payload llamacppMarginResponse
		if err := json.Unmarshal(body, &payload); err != nil {
			return nil, fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q received a response object that does not decode with a results array of {index, relevance_score} entries (%s); the recorded exchange is malformed — inspect the recorded traffic artifact and report the finding",
				dialect, err,
			)
		}
		if payload.Results == nil {
			return nil, fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q received a response object whose \"results\" array is absent or null; the recorded exchange is not a reranker response — inspect the recorded traffic artifact and report the finding",
				dialect,
			)
		}
		converted := make([]marginEntry, len(payload.Results))
		for i, entry := range payload.Results {
			converted[i] = marginEntry{Index: entry.Index, Score: entry.RelevanceScore}
		}
		return mapResponseScores(converted, dialect)
	default:
		return nil, fmt.Errorf(
			"reranker margin derivation failed: configured dialect %q received a response body that is neither a JSON object nor a JSON array; the recorded exchange is not a reranker response — inspect the recorded traffic artifact and report the finding",
			dialect,
		)
	}
}

// mapResponseScores builds the index-to-score map with the insertion guard:
// a repeated index is a reported error at insertion, because the map would
// otherwise silently overwrite it (mirroring production mapCoverage's
// seen-check). Required-field presence is enforced here for the same reason.
func mapResponseScores(entries []marginEntry, dialect MarginDialect) (map[int]float64, error) {
	scores := make(map[int]float64, len(entries))
	for pos, entry := range entries {
		if entry.Index == nil {
			return nil, fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q received a response entry (array position %d) that omits the index field; an incomplete rerank response must fail, not pass as index 0 — inspect the recorded traffic artifact and report the finding",
				dialect, pos,
			)
		}
		if entry.Score == nil {
			return nil, fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q received a response entry for index %d that omits the score field or carries JSON null; an incomplete rerank response must fail, not pass as score 0 — inspect the recorded traffic artifact and report the finding",
				dialect, *entry.Index,
			)
		}
		if _, seen := scores[*entry.Index]; seen {
			return nil, fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q received a response scoring document index %d twice; the result is not one score per document — inspect the recorded traffic artifact and report the finding",
				dialect, *entry.Index,
			)
		}
		scores[*entry.Index] = *entry.Score
	}
	return scores, nil
}

// checkMarginCoverage validates the parsed map against the request's
// document count: every index in range, every score finite, exactly one
// score per document. Duplicate rejection already happened at insertion
// inside mapResponseScores; this pass never relies on map inspection to
// detect duplicates.
func checkMarginCoverage(scores map[int]float64, n int, dialect MarginDialect) error {
	for idx, score := range scores {
		if idx < 0 || idx >= n {
			return fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q received a response scoring document index %d outside the request's document range [0,%d); the endpoint scored a document that was not sent — inspect the recorded traffic artifact and report the finding",
				dialect, idx, n,
			)
		}
		if math.IsNaN(score) || math.IsInf(score, 0) {
			return fmt.Errorf(
				"reranker margin derivation failed: configured dialect %q received a non-finite score (%v) for document index %d; a NaN or infinite score cannot be a margin observation — inspect the recorded traffic artifact and report the finding",
				dialect, score, idx,
			)
		}
	}
	if len(scores) != n {
		return fmt.Errorf(
			"reranker margin derivation failed: configured dialect %q received a response covering %d of %d request documents; the result is not exactly one score per document — inspect the recorded traffic artifact and report the finding",
			dialect, len(scores), n,
		)
	}
	return nil
}
