// TASK-017: the per-run evidence record and the in-process credential scan
// that enforces SEC-1. Every artifact the run writes, and the complete stdout
// record, is scanned against the PRE-OVERRIDE deployed secrets before the run
// is finalized. A hit removes the whole offending artifact (the writer never
// redacts captured content), records the needle LABEL only, and turns the run
// into a security failure with a nonzero exit.
//
// The two-phase ordering preserves TASK-001's frozen lifecycle. writeEvidence
// is Step 9 and cannot see the RESULT line (Step 10 prints it after tee.stop),
// while the scan must cover that line. Phase 1 therefore writes every artifact
// except stdout.txt and record.md, scans each, writes results.json AFTER the
// scan so a hit cannot freeze a pre-scan "passed" into the machine record, and
// scans results.json last. finalizeStdoutEvidence runs after tee.stop, writes
// and scans stdout.txt, renders and scans record.md, rewrites results.json on a
// late hit, and returns a non-nil error so main's exit override fires.
package main

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/rerankers"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

const (
	// quarantinePrefix names the temp directory that receives a leaked
	// artifact. It is created with os.MkdirTemp, outside the repository by
	// construction: a secret must never stay on a tracked path.
	quarantinePrefix = "graphtools-e2e-quarantine-"

	// minNeedleLength is the shortest needle VALUE the scan searches for.
	// Deployed secrets are long; the only short values are placeholder words
	// for internal services that require no auth, and those words also occur
	// in ordinary safe text (model names, artifact names), so searching for
	// them would quarantine every artifact that mentions them.
	minNeedleLength = 12

	evidenceRecordName     = "record.md"
	stdoutArtifactName     = "stdout.txt"
	resultsArtifactName    = "results.json"
	provenanceArtifact     = "provenance.json"
	scoresArtifactName     = "scores.jsonl"
	candidatesArtifactName = "candidates.jsonl"
	envelopesDirName       = "envelopes"
	trafficDirName         = "traffic"
	poolsDirName           = "pools"
	chatTrafficName        = "traffic/chat.jsonl"
	rerankerTrafficName    = "traffic/reranker.jsonl"
	evidenceProviderName   = "memgraph"

	// emptyClassExtractionMissing and emptyClassRetrievalEmpty mirror the two
	// per-query emptiness classes TASK-013 records in Values["empty_class"].
	emptyClassExtractionMissing = "EXTRACTION-MISSING"
	emptyClassRetrievalEmpty    = "RETRIEVAL-EMPTY"

	// poolKindNodes and poolKindFacts are the two pool roles, used for the
	// pool artifact names and the per-query emptiness table.
	poolKindNodes = "nodes"
	poolKindFacts = "facts"

	// digestNotCaptured is the provenance value for a bare `go run` with no
	// exported container pin. The TASK-018 target always exports the pin.
	digestNotCaptured = "not captured: invoke via make graphtools-e2e"

	// configReadOnlyStatement is the SEC-2 evidence statement.
	configReadOnlyStatement = "the configuration file was opened read-only; the override set was applied in memory only; the deployed file was never written"

	// terminalEchoLimit states the one limit the scan cannot remove: bytes
	// already echoed to the terminal before the RESULT line.
	terminalEchoLimit = "the scan covers every committed artifact and the complete stdout record; lines already echoed to the terminal before a late hit cannot be retracted, which is why a late stdout hit forces exit 1 and prints FAIL security-scan to stderr"

	// probeTimeout bounds the best-effort environment probes so an absent
	// docker daemon delays the record instead of hanging it.
	probeTimeout = 3 * time.Second

	// temporalCorpusSelection is the dated corpus selection whose run records
	// the temporal measurements. Any other selection leaves the record
	// unchanged.
	temporalCorpusSelection = "temporal"

	// temporalLexicalMethod is the lexical channel's method string as the
	// engine reports it. The temporal gate records that channel's provider
	// window; cosine answers a different question and is already recorded in
	// scores.jsonl.
	temporalLexicalMethod = "bm25"

	// memgraphLexicalOverflowMarker is the stable fragment of the Memgraph
	// adapter's lexical-window overflow error. The overflow surfaces only as
	// an error whose text cannot be classified otherwise, so the fragment is
	// matched and nothing else about the message is recorded.
	memgraphLexicalOverflowMarker = "fact lexical window reached"
)

const (
	// temporalLexicalLabel names the measurement in every artifact. It is
	// deliberately the long form: a window count must never read as raw
	// match volume.
	temporalLexicalLabel = "provider-window lexical count (proxy)"

	// temporalLexicalLimitation states what the recorded counts are not.
	temporalLexicalLimitation = "The raw pre-join lexical match volume is engine-internal and is not exposed to this harness, so it is not measured here. The recorded count is the provider-window count: the size of the post-limit candidate window the provider returned for the lexical channel before rank reduction and fusion, never the raw match volume. Overflow behavior and selectivity are read against these window counts with that limit stated. A date filter narrows candidates after the native match, so it does not change whether the completion loop's window overflows."

	// temporalOverflowNote explains why overflow stays possible on a filtered
	// search.
	temporalOverflowNote = "The Memgraph lexical completion loop doubles its window whenever an attempt saturates and reports an error once the doubled window is no longer representable. That error remains possible regardless of date-filter selectivity and is recorded here unmasked; no filter is used to work around it."

	// temporalPreconditionStatus records the external precondition's state.
	// The english-retrieval recipe and floor selection never landed; the
	// specification owner directed the run anyway, and the evidence says so
	// instead of claiming the precondition was met.
	temporalPreconditionStatus = "english-retrieval recipe/floor selection: unmet — run authorized by spec owner (2026-11-15); the configuration was held fixed for this run"

	// temporalCoverageNote states where the dated-edge counts come from.
	temporalCoverageNote = "Counted from the extraction-gate get_episode_entities envelopes, captured before the mutation phase and deduplicated by edge UUID. An edge is dated when the tool read returned a non-null valid_at. The ratio measures extraction coverage of the dated corpus; it is not a retrieval-completeness measure."

	// temporalConfigHeldFixed is the fixed-configuration guarantee the runtime
	// copy must preserve.
	temporalConfigHeldFixed = "every search floor, model, embedder, reranker, endpoint, cap, and budget is identical between the deployed file and the loaded file; only the reported line differs, so the fixed-configuration rule holds"

	// temporalListingContractNote states what the listing contracts assert, so
	// a reader comparing records from different harness revisions knows which
	// contract produced each listing verdict.
	temporalListingContractNote = "The default get_episodes window is asserted as the visible population only, and a corpus-declared covering bound additionally verifies every submitted episode and its body; the limits scenario forwards the same bound so a present future-referenced episode stays visible. A run recorded in this evidence root before this adaptation reflects the earlier default-window-only contracts."
)

// scanHit names one detected leak by artifact and needle LABEL only. The
// needle VALUE is never carried, printed, or serialized (SEC-1).
type scanHit struct {
	Artifact    string `json:"artifact"`
	NeedleLabel string `json:"needle_label"`
	Remediation string `json:"remediation,omitempty"`
}

// scanOutcome is the recorded result of the whole scan, rendered under the
// Sanitization heading. It carries labels and paths, never values.
type scanOutcome struct {
	NeedlesChecked   int       `json:"needles_checked"`
	EmptySkipped     int       `json:"empty_skipped"`
	ShortSkipped     int       `json:"short_skipped"`
	NeedleLabels     []string  `json:"needle_labels"`
	ArtifactsScanned []string  `json:"artifacts_scanned"`
	StdoutScanned    bool      `json:"stdout_scanned"`
	Hits             []scanHit `json:"hits"`
	QuarantineDir    string    `json:"quarantine_dir,omitempty"`
	ConfigReadOnly   bool      `json:"config_read_only"` // SEC-2 statement

	// Phase1Complete is true only after writeEvidence wrote and scanned every
	// phase-1 artifact, including results.json. finalizeStdoutEvidence refuses
	// to finish a run whose machine record is missing, so a phase-1 write
	// failure cannot exit 0 with no evidence.
	Phase1Complete bool `json:"phase1_complete"`
}

// episodeGateRow is one episode's extraction-gate report (TASK-010). Missing is
// true exactly when Nodes == 0 && Facts == 0 (EXTRACTION-MISSING).
type episodeGateRow struct {
	EpisodeUUID string `json:"episode_uuid"`
	Topic       string `json:"topic"`
	Nodes       int    `json:"nodes"`
	Facts       int    `json:"facts"`
	Missing     bool   `json:"extraction_missing"`
	// Truncated mirrors the get_episode_entities clamp. A truncated read
	// undercounts facts, so the recall report rejects that numerator.
	Truncated bool `json:"truncated"`
}

// queryEmptyClass is one query's emptiness disambiguation (TASK-013). Class is
// "EXTRACTION-MISSING", "RETRIEVAL-EMPTY", or "" when the query returned rows.
type queryEmptyClass struct {
	QueryID string `json:"query_id"`
	Pool    string `json:"pool"` // nodes | facts
	Class   string `json:"empty_class"`
}

// artifactEntry is one file in the run directory and its byte size.
type artifactEntry struct {
	Path string `json:"path"`
	Size int64  `json:"bytes"`
}

// provenance mirrors provenance.json. The config-derived block is TASK-002's
// landed configProvenance (r.provenance), consumed not redeclared. Endpoint
// entries carry host and model only, never a key (SEC-1).
type provenance struct {
	Config          configProvenance `json:"config"`
	Commit          string           `json:"commit"`
	Branch          string           `json:"branch"`
	Timestamp       string           `json:"timestamp"`
	RunDir          string           `json:"run_dir"`
	Command         string           `json:"command"`
	ContainerDigest string           `json:"container_image_digest"`
	Tiers           []tierProvenance `json:"tiers"`
	JournalPath     string           `json:"journal_path"`
	CorpusSHA256    string           `json:"corpus_sha256"`
	Environment     string           `json:"environment"`
}

// observationRecord is the machine-readable projection of one Observation.
type observationRecord struct {
	Scenario string            `json:"scenario"`
	Tier     string            `json:"tier"`
	Verdict  string            `json:"verdict"`
	Reason   string            `json:"reason,omitempty"`
	Values   map[string]string `json:"values,omitempty"`
}

// summaryRecord is the machine-readable projection of runSummary. The
// extraction gate and the per-query empty classes are DISTINCT fields of
// resultsRecord: they are never folded into NotApplicable.
type summaryRecord struct {
	Total            int `json:"total"`
	ContractFailed   int `json:"contract_failed"`
	RelevanceFlagged int `json:"relevance_flagged"`
	NotApplicable    int `json:"not_applicable"`
}

// resultsRecord is results.json: observations, summary, outcome, exit code,
// abort kind, and the two separately reported emptiness projections.
type resultsRecord struct {
	RunDir            string                   `json:"run_dir"`
	Outcome           string                   `json:"outcome"`
	ExitCode          int                      `json:"exit_code"`
	Abort             string                   `json:"abort"`
	Summary           summaryRecord            `json:"summary"`
	Observations      []observationRecord      `json:"observations"`
	ExtractionGate    []episodeGateRow         `json:"extraction_gate"`
	QueryEmptyClasses []queryEmptyClass        `json:"query_empty_classes"`
	RecallCompliance  *recallComplianceReport  `json:"recall_compliance,omitempty"`
	FloorSweep        *floorSweepReport        `json:"floor_sweep,omitempty"`
	FramingComparison *framingComparisonReport `json:"framing_comparison,omitempty"`
	// TemporalMeasurements is present only for a run of the dated corpus.
	TemporalMeasurements *temporalMeasurements `json:"temporal_measurements,omitempty"`
	Note                 string                `json:"note,omitempty"`
}

// temporalLexicalRow is one temporal search call's lexical channel window.
// Parameters carries parameter names only: a timestamp value is fixture
// identity, not a secret, but the record stays names-and-counts so a reader
// cannot mistake a bound value for a measurement.
type temporalLexicalRow struct {
	QueryID        string `json:"query_id"`
	Parameters     string `json:"temporal_parameters"` // comma-joined parameter names
	Method         string `json:"method"`
	ProviderWindow int    `json:"provider_window_lexical_count_proxy"`
}

// temporalOverflowRow names one temporal search call whose error carried the
// Memgraph lexical-window overflow marker. The error text itself is never
// recorded, so a captured dependency message cannot reach an artifact.
type temporalOverflowRow struct {
	QueryID string `json:"query_id"`
	Tool    string `json:"tool"`
	Stage   string `json:"stage"` // call | envelope
}

// temporalOverflowReport records whether the overflow occurred and how many
// temporal search calls were examined, so a zero occurrence count is
// distinguishable from a round that never ran.
type temporalOverflowReport struct {
	CallsObserved int                   `json:"calls_observed"`
	Occurrences   int                   `json:"occurrences"`
	Rows          []temporalOverflowRow `json:"rows,omitempty"`
	Note          string                `json:"note,omitempty"`
}

// temporalCoverageReport is the dated-edge ratio over the dated corpus.
// Evaluated is false when no edge was read, so a zero denominator is stated
// in words instead of rendered as a ratio.
type temporalCoverageReport struct {
	Evaluated        bool    `json:"evaluated"`
	DatedEdges       int     `json:"dated_edges"`
	TotalEdges       int     `json:"total_edges"`
	Ratio            float64 `json:"ratio"`
	EpisodesMatched  int     `json:"episodes_matched"`
	EpisodesExpected int     `json:"episodes_expected"`
	Note             string  `json:"note,omitempty"`
}

// temporalPriorAttempt names an earlier run directory in the same evidence root
// and the outcome that run recorded.
type temporalPriorAttempt struct {
	Name    string `json:"run_dir"`
	Outcome string `json:"outcome"`
}

// temporalMeasurements is the live temporal gate's recorded measurement block:
// the explicitly-labeled provider-window lexical counts, the overflow
// occurrences, and the dated-edge extraction coverage.
type temporalMeasurements struct {
	CorpusSelection   string                 `json:"corpus_selection"`
	Precondition      string                 `json:"precondition"`
	ConfigCopy        temporalConfigCopy     `json:"config_copy"`
	PriorAttempts     []temporalPriorAttempt `json:"prior_attempts,omitempty"`
	ListingContracts  string                 `json:"listing_contracts"`
	Lexical           []temporalLexicalRow   `json:"provider_window_lexical_counts"`
	LexicalLabel      string                 `json:"lexical_label"`
	LexicalLimitation string                 `json:"lexical_limitation"`
	Overflow          temporalOverflowReport `json:"overflow"`
	Extraction        temporalCoverageReport `json:"extraction_coverage"`
}

// temporalConfigCopy records the relationship between the deployed
// configuration file and the file the run actually loaded. The deployed file is
// never modified; when the run loads a runtime copy, the fingerprints and the
// differing line numbers make the difference auditable without reproducing
// either file's content.
type temporalConfigCopy struct {
	LoadedPath          string `json:"loaded_path"`
	LoadedFingerprint   string `json:"loaded_fingerprint"`
	DeployedPath        string `json:"deployed_path,omitempty"`
	DeployedFingerprint string `json:"deployed_fingerprint,omitempty"`
	DifferingLines      []int  `json:"differing_lines,omitempty"`
	FieldChange         string `json:"field_change,omitempty"`
	PostLoadChange      bool   `json:"post_load_change,omitempty"`
	HeldFixed           string `json:"held_fixed"`
	Note                string `json:"note,omitempty"`
}

// recallRow is one episode's recall measurement: stored facts over the
// corpus-declared expected atomic-statement count. Expected 0 means the
// corpus declared none, so the row is not evaluated.
type recallRow struct {
	EpisodeUUID   string  `json:"episode_uuid"`
	Topic         string  `json:"topic"`
	StoredFacts   int     `json:"stored_facts"`
	Expected      int     `json:"expected_statements"`
	Ratio         float64 `json:"ratio"`
	Truncated     bool    `json:"truncated"`
	OverExtracted bool    `json:"over_extracted"`
	Evaluated     bool    `json:"evaluated"`
}

// recallReport is the recall section: per-episode rows, the micro-average
// aggregate over valid numerators, and the join mismatches. Mismatched
// UUIDs have no fixture row; unmatched fixture episodes have no extracted
// UUID.
type recallReport struct {
	Rows                     []recallRow `json:"rows"`
	MismatchedUUIDs          []string    `json:"mismatched_uuids,omitempty"`
	UnmatchedFixtureEpisodes []string    `json:"unmatched_fixture_episodes,omitempty"`
	StoredFacts              int         `json:"stored_facts"`
	Expected                 int         `json:"expected_statements"`
	Aggregate                float64     `json:"aggregate"`
	Evaluated                bool        `json:"evaluated"`
	Passed                   bool        `json:"passed"`
	Covered                  int         `json:"covered_episodes"`
	TotalEpisodes            int         `json:"total_episodes"`
	TruncatedRows            int         `json:"truncated_rows"`
}

// complianceRow is one episode's compliance classification: how many of
// its extracted items are English, plus the declared-name anchors. Item
// text is measured in memory and never stored.
type complianceRow struct {
	EpisodeUUID  string   `json:"episode_uuid"`
	Topic        string   `json:"topic"`
	Items        int      `json:"items"`
	EnglishItems int      `json:"english_items"`
	Ratio        float64  `json:"ratio"`
	MissingNames []string `json:"missing_declared_names,omitempty"`
	HardFailed   bool     `json:"hard_failed"`
	ZeroItems    bool     `json:"zero_items"`
}

// complianceReport is the compliance section: per-episode rows and the
// POOLED aggregate (English items over total items across evaluated
// episodes). Any missing declared name hard-fails the episode and the gate
// independent of the pooled ratio.
type complianceReport struct {
	Rows                     []complianceRow `json:"rows"`
	MismatchedUUIDs          []string        `json:"mismatched_uuids,omitempty"`
	UnmatchedFixtureEpisodes []string        `json:"unmatched_fixture_episodes,omitempty"`
	EnglishItems             int             `json:"english_items"`
	TotalItems               int             `json:"total_items"`
	Aggregate                float64         `json:"aggregate"`
	Evaluated                bool            `json:"evaluated"`
	Passed                   bool            `json:"passed"`
	HardFailed               bool            `json:"hard_failed"`
	ZeroItemEpisodes         int             `json:"zero_item_episodes"`
}

// spotCheckRecord is the manual spot-check placeholder: the sampled
// episode UUIDs and a verdict the operator fills at the live gate. The
// recall ratio is a quantity proxy; the spot-check guards quality.
type spotCheckRecord struct {
	SampledEpisodes []string `json:"sampled_episodes"`
	Verdict         string   `json:"verdict"`
	Limit           string   `json:"limit"`
}

// recallComplianceReport joins the two acceptance measurements.
type recallComplianceReport struct {
	CorpusSelection string           `json:"corpus_selection,omitempty"`
	Recall          recallReport     `json:"recall"`
	Compliance      complianceReport `json:"compliance"`
	SpotCheck       spotCheckRecord  `json:"spot_check"`
}

// recallInput is one joined episode offered to the recall builder.
type recallInput struct {
	EpisodeUUID string
	Topic       string
	StoredFacts int
	Expected    int
	Truncated   bool
	Mismatch    bool
}

// complianceInput is one joined episode offered to the compliance builder.
// Items are measured in memory only and never serialized.
type complianceInput struct {
	EpisodeUUID string
	Topic       string
	Items       []string
	Declared    []string
	Mismatch    bool
}

// sweepRow is one query's measurement under one swept normalized cosine
// floor. Query identity and counts only: no row content, names, or query
// text ever reaches this type.
type sweepRow struct {
	Floor            float64 `json:"floor"`             // normalized cosine floor of the counterfactual run
	QueryID          string  `json:"query_id"`          // harness-assigned query identity
	Returned         int     `json:"returned"`          // rows the tool returned under this floor
	RelevantReturned int     `json:"relevant_returned"` // returned rows matching the query's expected cluster
	RelevantSet      int     `json:"relevant_set"`      // stored rows of that cluster (the relevant set)
}

// sweepScoreSummary is the admitted cosine candidates' normalized-score
// distribution for one floor. Statistics only; the scores are not retained.
type sweepScoreSummary struct {
	Count  int     `json:"count"`
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
	Median float64 `json:"median"`
}

// sweepFloor is one floor's aggregate across every query and every admitted
// sweep run. Precision is decidable only when rows were returned; recall is
// decidable only when the stored cluster has rows. Rows holds the per-query
// sums across runs.
type sweepFloor struct {
	Floor              float64           `json:"floor"`
	Runs               int               `json:"runs"`
	Returned           int               `json:"returned"`
	RelevantReturned   int               `json:"relevant_returned"`
	RelevantSet        int               `json:"relevant_set"`
	Precision          float64           `json:"precision"`
	Recall             float64           `json:"recall"`
	PrecisionDecidable bool              `json:"precision_decidable"`
	RecallDecidable    bool              `json:"recall_decidable"`
	Scores             sweepScoreSummary `json:"admitted_cosine_scores"`
	TruncatedEpisodes  int               `json:"truncated_episodes,omitempty"`
	UnjoinedPools      int               `json:"unjoined_pools,omitempty"`
	Rows               []sweepRow        `json:"per_query_rows"`
}

// sweepChosen is the chosen policy: the floor maximizing micro-averaged
// recall, with the precision cost against the highest-precision alternative
// floor recorded as the documented tradeoff.
type sweepChosen struct {
	Chosen               bool    `json:"chosen"`
	Floor                float64 `json:"floor"`
	Recall               float64 `json:"recall"`
	Precision            float64 `json:"precision"`
	AlternativeSet       bool    `json:"highest_precision_alternative_present"`
	AlternativeFloor     float64 `json:"highest_precision_alternative_floor"`
	AlternativePrecision float64 `json:"highest_precision_alternative_precision"`
	PrecisionDelta       float64 `json:"precision_delta"`
	Rationale            string  `json:"rationale"`
}

// sweepOwnRun is this run's own contribution, embedded in results.json so a
// later sweep run can join it without re-deriving rows from the pools.
type sweepOwnRun struct {
	Floor             float64    `json:"floor"`
	Rows              []sweepRow `json:"rows"`
	TruncatedEpisodes int        `json:"truncated_episodes,omitempty"`
	UnjoinedPools     int        `json:"unjoined_pools,omitempty"`
}

// floorSweepReport is the floor-sweep section: the current run's own rows,
// the per-floor comparison across admitted sibling runs, and the chosen
// policy. AdmittedSiblingsWithoutRows counts admitted runs whose own rows
// were unreadable: their floor still appears, with zero measured rows. The
// record is a recommendation only; no configuration default moves.
type floorSweepReport struct {
	CurrentFloor                float64      `json:"current_floor"`
	Floors                      []sweepFloor `json:"floors"`
	Chosen                      sweepChosen  `json:"chosen"`
	AdmittedSiblings            int          `json:"admitted_siblings"`
	IgnoredSiblings             int          `json:"ignored_siblings"`
	AdmittedSiblingsWithoutRows int          `json:"admitted_siblings_without_rows,omitempty"`
	Own                         sweepOwnRun  `json:"own"`
	Note                        string       `json:"note,omitempty"`
}

// sweepRun is one run's in-memory contribution at one floor.
type sweepRun struct {
	RunDir            string
	Floor             float64
	Rows              []sweepRow
	Scores            []float64 // admitted cosine candidates' normalized scores
	TruncatedEpisodes int
	UnjoinedPools     int
}

// framingRecall is one framing's measurement on the shared corpus. Rows are
// the per-episode recall rows joined to that run's gate counts; Aggregate is
// the sum(stored)/sum(expected) micro-average over the valid rows.
type framingRecall struct {
	Framing   string      `json:"framing"` // native-json-schema or schema-as-prompt
	Rows      []recallRow `json:"rows"`
	Aggregate float64     `json:"aggregate"`
}

// framingComparison is the before/after evidence and the stop-rule state.
// BelowTarget is evaluated on the native framing aggregate, the intervention
// under test; the prompt framing is the baseline evidence.
type framingComparison struct {
	Native          framingRecall `json:"native"`
	Prompt          framingRecall `json:"prompt"`
	BelowTarget     bool          `json:"below_target"`
	EpisodeMismatch []string      `json:"episode_mismatch,omitempty"`
}

// framingComparisonReport adds evaluability and run provenance to the
// comparison. Comparison is nil exactly when the pair could not be
// established; NotEvaluable then states the named reason. The evaluated
// flags carry the not-evaluable semantics into the machine record, so an
// undecidable side's aggregate is never read as a ratio.
type framingComparisonReport struct {
	Comparison      *framingComparison `json:"comparison,omitempty"`
	NotEvaluable    string             `json:"not_evaluable,omitempty"`
	Rejected        []string           `json:"rejected_candidates,omitempty"`
	NativeRun       string             `json:"native_run,omitempty"`
	PromptRun       string             `json:"prompt_run,omitempty"`
	Delta           *float64           `json:"delta,omitempty"`
	JoinMismatches  []string           `json:"join_mismatches,omitempty"`
	NativeEvaluated bool               `json:"native_evaluated"`
	PromptEvaluated bool               `json:"prompt_evaluated"`
}

// framingPeer is one run's side before assembly: its framing, its joined
// rows, and any gate-count join disagreements found while joining.
type framingPeer struct {
	RunDir         string
	Framing        string
	Rows           []recallRow
	JoinMismatches []string
}

// envelopeArtifact is one envelopes/<seq>-<tool>.json file. Raw and Error are
// the verbatim sink fields: raw means raw.
type envelopeArtifact struct {
	Seq        int    `json:"seq"`
	Tool       string `json:"tool"`
	Args       string `json:"args"`
	Raw        string `json:"raw,omitempty"`
	Error      string `json:"error,omitempty"`
	DurationMS int64  `json:"duration_ms"`
}

// scoreArtifact is one scores.jsonl line: a captured pre-fusion channel row.
type scoreArtifact struct {
	Tool            string  `json:"tool"`
	Group           string  `json:"group"`
	Method          string  `json:"method"`
	Count           int     `json:"count"`
	Min             float64 `json:"min"`
	Max             float64 `json:"max"`
	CosineConverted bool    `json:"cosine_converted"`
	HasThreshold    bool    `json:"has_threshold"`
}

// candidateArtifact is one candidates.jsonl line: a per-candidate pre-fusion
// measurement. Query and tool join it to its pool; Seq joins it to
// envelopes/<seq>-<tool>.json. CosineRaw appears on cosine legs only, and no
// content fields exist.
type candidateArtifact struct {
	Query     string  `json:"query"`
	Tool      string  `json:"tool"`
	Seq       int     `json:"seq"`
	Leg       string  `json:"leg"`
	UUID      string  `json:"uuid"`
	Score     float64 `json:"score"`
	CosineRaw float64 `json:"cosine_raw,omitempty"`
	Admitted  bool    `json:"admitted"`
}

// shortNeedle reports whether the scan skips a needle for length alone. Both
// the outcome counters and the content scan ask this one predicate, so a needle
// is never counted as checked while being skipped, or the reverse.
func shortNeedle(n secretNeedle) bool {
	return n.Value != "" && utf8.RuneCountInString(n.Value) < minNeedleLength
}

// newScanOutcome classifies the needle set once: the count of searched
// needles, the counts of empty and short ones skipped, and the distinct label
// classes of the searched needles. Labels are class names and safe to render;
// Values never are.
func newScanOutcome(needles []secretNeedle) *scanOutcome {
	out := &scanOutcome{ConfigReadOnly: true}
	seen := make(map[string]bool, len(needles))
	for _, n := range needles {
		if n.Value == "" {
			out.EmptySkipped++
			continue
		}
		if shortNeedle(n) {
			out.ShortSkipped++
			continue
		}
		out.NeedlesChecked++
		if !seen[n.Label] {
			seen[n.Label] = true
			out.NeedleLabels = append(out.NeedleLabels, n.Label)
		}
	}
	slices.Sort(out.NeedleLabels)
	return out
}

// scanContent reports every needle present in content. Empty-valued and short
// needles are skipped: an empty needle matches every artifact, and a short one
// matches ordinary safe text, so either would abort every run. Pure: no I/O, no
// printing. The Artifact field is filled by the caller that knows the path.
func scanContent(content []byte, needles []secretNeedle) []scanHit {
	var hits []scanHit
	for _, n := range needles {
		if n.Value == "" || shortNeedle(n) {
			continue
		}
		if bytes.Contains(content, []byte(n.Value)) {
			hits = append(hits, scanHit{NeedleLabel: n.Label})
		}
	}
	return hits
}

// evidenceWriter owns the run directory, the needle set, and the outcome that
// every write feeds. writeFile is the ONLY write path, so no artifact can
// reach the tracked tree unscanned.
type evidenceWriter struct {
	runDir  string
	needles []secretNeedle
	outcome *scanOutcome
}

// writeFile writes one artifact and immediately scans the bytes it wrote.
func (w *evidenceWriter) writeFile(rel string, data []byte) error {
	path := filepath.Join(w.runDir, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf(
			"write evidence: could not create the directory for artifact %q: %v; check that the evidence run directory is writable and has space, then rerun the evidence write",
			rel, err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf(
			"write evidence: could not write artifact %q: %v; check that the evidence run directory is writable and has space, then rerun the evidence write",
			rel, err)
	}
	return scanAndRemediateFile(path, w.needles, w.outcome)
}

// writeJSON serializes one artifact and writes it through writeFile. A
// serialization failure names the artifact: captured values come from the model
// and the database, so an unsupported value is a record failure, never a panic.
func (w *evidenceWriter) writeJSON(rel string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf(
			"write evidence: could not serialize artifact %q: %v; a captured value is not representable as JSON, report this as a harness defect with the record section and rerun",
			rel, err)
	}
	return w.writeFile(rel, append(data, '\n'))
}

// ensureDir creates an artifact subdirectory even when it stays empty, so the
// inventory and the layout always show it.
func (w *evidenceWriter) ensureDir(rel string) error {
	path := filepath.Join(w.runDir, filepath.FromSlash(rel))
	if err := os.MkdirAll(path, 0o755); err != nil {
		return fmt.Errorf(
			"write evidence: could not create the artifact directory %q: %v; check that the evidence run directory is writable and has space, then rerun the evidence write",
			rel, err)
	}
	return nil
}

// scanAndRemediateFile scans one written artifact. On a hit it removes the
// whole file from the tracked tree (quarantine copy plus delete, or delete as
// the fallback) and records the hits. The returned error is reserved for I/O
// failures: an unreadable artifact cannot be certified secret-free, and a file
// that cannot be removed would leave the secret on a tracked path.
func scanAndRemediateFile(path string, needles []secretNeedle, outcome *scanOutcome) error {
	content, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf(
			"credential scan: could not read artifact %q: %v; an unreadable artifact cannot be certified secret-free, so the evidence write is incomplete; check the evidence directory permissions and free space, then rerun the evidence write",
			displayPath(path), err)
	}
	artifact := displayPath(path)
	outcome.ArtifactsScanned = append(outcome.ArtifactsScanned, artifact)

	hits := scanContent(content, needles)
	if len(hits) == 0 {
		return nil
	}
	for i := range hits {
		hits[i].Artifact = artifact
	}
	start := len(outcome.Hits)
	outcome.Hits = append(outcome.Hits, hits...)
	remediation, err := quarantineFile(path, content, outcome)
	for i := start; i < len(outcome.Hits); i++ {
		outcome.Hits[i].Remediation = remediation
	}
	return err
}

// quarantineFile removes a leaked artifact from the tracked tree. It copies the
// bytes to a temp directory outside the repository and deletes the original; a
// copy failure falls back to deleting the original outright, because the secret
// must not remain on a tracked path either way. The returned string is the
// remediation note recorded under the Sanitization heading.
func quarantineFile(path string, content []byte, outcome *scanOutcome) (string, error) {
	note := "deleted (quarantine directory unavailable)"
	if dir, ok := ensureQuarantineDir(outcome); ok {
		copyPath := filepath.Join(dir, fmt.Sprintf("%03d-%s", len(outcome.Hits), filepath.Base(path)))
		if err := os.WriteFile(copyPath, content, 0o600); err == nil {
			note = fmt.Sprintf("quarantined at %s", copyPath)
		} else {
			note = fmt.Sprintf("deleted (quarantine copy failed: %v)", err)
		}
	}
	if err := os.Remove(path); err != nil {
		return "", fmt.Errorf(
			"credential scan: artifact %q contains a credential (%s) and could not be removed: %v; a leaked secret must never stay on a tracked path, remove the file by hand and rerun",
			displayPath(path), hitLabels(outcome.Hits), err)
	}
	return note, nil
}

// ensureQuarantineDir creates the run's quarantine directory once. A directory
// that resolves inside the repository is refused: the point of quarantine is to
// move the secret off every tracked path.
func ensureQuarantineDir(outcome *scanOutcome) (string, bool) {
	if outcome.QuarantineDir != "" {
		return outcome.QuarantineDir, true
	}
	dir, err := os.MkdirTemp("", quarantinePrefix)
	if err != nil {
		return "", false
	}
	if !outsideWorkingDir(dir) {
		_ = os.RemoveAll(dir)
		return "", false
	}
	outcome.QuarantineDir = dir
	return dir, true
}

// outsideWorkingDir reports whether dir resolves outside the process working
// directory, which is the repository root for this command.
func outsideWorkingDir(dir string) bool {
	wd, err := os.Getwd()
	if err != nil {
		return true
	}
	rel, err := filepath.Rel(wd, dir)
	if err != nil {
		return true
	}
	// A relative path that starts with a parent segment lies outside the
	// working directory; anything else is inside it.
	return rel == ".." || strings.HasPrefix(rel, fmt.Sprintf("..%c", os.PathSeparator))
}

// hitLabels renders the distinct needle labels of the given hits. Values are
// never read here.
func hitLabels(hits []scanHit) string {
	labels := make([]string, 0, len(hits))
	for _, h := range hits {
		if !slices.Contains(labels, h.NeedleLabel) {
			labels = append(labels, h.NeedleLabel)
		}
	}
	slices.Sort(labels)
	return strings.Join(labels, ",")
}

// displayPath renders a repository-relative path when the path lives under the
// working directory, so committed evidence carries no absolute host paths.
func displayPath(path string) string {
	wd, err := os.Getwd()
	if err != nil {
		return path
	}
	rel, err := filepath.Rel(wd, path)
	if err != nil || strings.HasPrefix(rel, fmt.Sprintf("..%c", os.PathSeparator)) {
		return path
	}
	return filepath.ToSlash(rel)
}

// writeEvidence fills the frozen TASK-001 hook. Phase 1: every artifact except
// the stdout record and the canonical record (both need the complete stdout).
// ORDER IS LOAD-BEARING (R1): results.json is written AFTER the artifact scan
// so its outcome reflects abortSecurity.
func writeEvidence(ctx context.Context, r *run) error {
	if r.runDir == "" {
		return fmt.Errorf(
			"write evidence: the run state carries no evidence run directory; main creates it at Step 4 before this hook runs, so this is a lifecycle-order defect rather than an operator error; fix the call order and rerun")
	}
	needles := r.secrets.Needles()
	out := newScanOutcome(needles)
	r.scanOutcome = out
	w := &evidenceWriter{runDir: r.runDir, needles: needles, outcome: out}

	if err := w.writeJSON(provenanceArtifact, buildProvenance(r)); err != nil {
		return err
	}
	if err := w.writeEnvelopes(r); err != nil {
		return err
	}
	if err := w.writeTraffic(r); err != nil {
		return err
	}
	if err := w.writePools(r); err != nil {
		return err
	}
	if err := w.writeScores(r); err != nil {
		return err
	}
	if err := w.writeCandidates(r); err != nil {
		return err
	}

	// R1: a hit in any artifact above is a security abort BEFORE the machine
	// record is built, so results.json states security-failure / exit 1.
	if len(out.Hits) > 0 {
		r.abort = abortSecurity
	}
	if err := w.writeJSON(resultsArtifactName, buildResultsRecord(r)); err != nil {
		return err
	}
	// An observation Reason can echo a seam error carrying a needle: the
	// machine record is scanned last and remediated on a hit.
	if len(out.Hits) > 0 {
		r.abort = abortSecurity
	}
	// Set LAST: every artifact above, results.json included, is written and
	// scanned. Any earlier return leaves the flag false, which finalize treats
	// as a run with no machine record.
	out.Phase1Complete = true
	return nil
}

// finalizeStdoutEvidence runs after tee.stop and before os.Exit (the additive
// main.go call). Phase 2: the complete stdout record and the canonical record.
// A non-nil return makes main override the exit code: a late credential hit
// must never exit 0 just because the RESULT line printed first.
func finalizeStdoutEvidence(ctx context.Context, r *run) error {
	if r.runDir == "" {
		return fmt.Errorf(
			"finalize evidence: the run state carries no evidence run directory; main creates it at Step 4 before the record is finalized, so this is a lifecycle-order defect rather than an operator error; fix the call order and rerun")
	}
	needles := r.secrets.Needles()
	out := r.scanOutcome
	if out == nil {
		out = newScanOutcome(needles)
		r.scanOutcome = out
	}
	// A phase-1 pass that did not finish left the evidence directory without
	// a machine record. Finishing the record now would certify a partial run,
	// so refuse and let main's exit override turn the failure nonzero.
	if !out.Phase1Complete {
		return fmt.Errorf(
			"finalize evidence: the phase-1 evidence pass did not complete, so the evidence directory is incomplete and no machine-readable record was written; the earlier FAIL write-evidence line names the failed artifact; check the evidence directory's free space and permissions, fix the cause, and rerun the verification")
	}
	w := &evidenceWriter{runDir: r.runDir, needles: needles, outcome: out}
	priorHits := len(out.Hits)

	if err := w.writeFile(stdoutArtifactName, r.stdoutRecord); err != nil {
		return err
	}
	out.StdoutScanned = true
	afterStdout := len(out.Hits)
	stdoutHit := afterStdout > priorHits
	if len(out.Hits) > 0 {
		r.abort = abortSecurity
	}

	summary := summarize(r.observations, r.abort)
	outcome, exitCode := decideOutcome(summary, r.opts.StrictRelevance)
	embedded := r.stdoutRecord
	if stdoutHit {
		// The quarantined stdout is not reproduced: record.md quotes nothing
		// from removed content.
		embedded = nil
	}
	inventory, err := buildInventory(r.runDir)
	if err != nil {
		return err
	}
	record := renderRecord(buildProvenance(r), r.observations, summary, outcome, exitCode,
		embedded, *out, inventory, episodeGateRows(r), queryEmptyClasses(r.observations), buildRecallCompliance(r), buildFloorSweep(r), buildFramingComparison(r), buildTemporalMeasurements(r))
	if err := w.writeFile(evidenceRecordName, []byte(record)); err != nil {
		return err
	}
	// lateHit covers the whole phase (stdout or record); recordHit is the
	// narrower case where the rendered record itself leaked and must be
	// replaced. A stdout-only hit keeps the rendered record, which already
	// omits the quarantined stdout.
	lateHit := len(out.Hits) > priorHits
	recordHit := len(out.Hits) > afterStdout
	if recordHit {
		r.abort = abortSecurity
		// The record itself leaked: replace it with a skeleton that keeps the
		// canonical headings, quotes nothing from the removed content, and
		// carries the scan outcome.
		remaining, invErr := buildInventory(r.runDir)
		if invErr != nil {
			return invErr
		}
		replacement := renderSecurityReplacementRecord(buildProvenance(r), *out, remaining)
		if err := w.writeFile(evidenceRecordName, []byte(replacement)); err != nil {
			return err
		}
	}

	if lateHit || (len(out.Hits) > 0 && !fileExists(filepath.Join(r.runDir, resultsArtifactName))) {
		// R1: never leave a stale pre-scan "passed" in the machine record.
		if err := w.writeJSON(resultsArtifactName, securityResultsRecord(r.runDir)); err != nil {
			return err
		}
	}

	if len(out.Hits) > 0 {
		return fmt.Errorf(
			"credential scan: %d hit(s) across the recorded artifacts (needle classes: %s); the offending artifacts were removed from the evidence directory and results.json records outcome=security-failure; rotate the exposed credential before committing any evidence, then rerun",
			len(out.Hits), hitLabels(out.Hits))
	}
	return nil
}

// buildResultsRecord projects the run into results.json. The extraction gate
// and the per-query empty classes are distinct fields, never folded into the
// aggregate not-applicable count.
func buildResultsRecord(r *run) resultsRecord {
	summary := summarize(r.observations, r.abort)
	outcome, exitCode := decideOutcome(summary, r.opts.StrictRelevance)
	observations := make([]observationRecord, 0, len(r.observations))
	for _, o := range r.observations {
		observations = append(observations, observationRecord{
			Scenario: o.Scenario,
			Tier:     string(o.Tier),
			Verdict:  string(o.Verdict),
			Reason:   o.Reason,
			Values:   o.Values,
		})
	}
	return resultsRecord{
		RunDir:   r.runDir,
		Outcome:  string(outcome),
		ExitCode: exitCode,
		Abort:    string(r.abort),
		Summary: summaryRecord{
			Total:            summary.Total,
			ContractFailed:   summary.ContractFailed,
			RelevanceFlagged: summary.RelevanceFlagged,
			NotApplicable:    summary.NotApplicable,
		},
		Observations:         observations,
		ExtractionGate:       episodeGateRows(r),
		QueryEmptyClasses:    queryEmptyClasses(r.observations),
		RecallCompliance:     buildRecallCompliance(r),
		FloorSweep:           buildFloorSweep(r),
		FramingComparison:    buildFramingComparison(r),
		TemporalMeasurements: buildTemporalMeasurements(r),
	}
}

// buildTemporalMeasurements assembles the live temporal gate's three recorded
// measurements from the run state. It returns nil unless the dated corpus was
// selected, so a run of another corpus keeps its record unchanged. Everything
// recorded is a count, a ratio, or an identity: no prompt, fact, or error text
// is carried, and the artifacts it feeds ride the existing credential scan.
func buildTemporalMeasurements(r *run) *temporalMeasurements {
	if r.opts.CorpusSelection != temporalCorpusSelection {
		return nil
	}
	m := &temporalMeasurements{
		CorpusSelection:   r.opts.CorpusSelection,
		Precondition:      temporalPreconditionStatus,
		ConfigCopy:        describeTemporalConfigCopy(r),
		PriorAttempts:     priorAttempts(r.opts.EvidenceDir, r.runDir),
		ListingContracts:  temporalListingContractNote,
		Lexical:           []temporalLexicalRow{},
		LexicalLabel:      temporalLexicalLabel,
		LexicalLimitation: temporalLexicalLimitation,
		Overflow:          temporalOverflowReport{Note: temporalOverflowNote},
		Extraction:        measureExtractionCoverage(r),
	}
	if r.fixture == nil || r.searchRound == nil || !r.searchRound.Ran {
		m.Overflow.Note = "the retrieval round did not run, so no temporal search call was observed"
		return m
	}
	observed := 0
	for _, pool := range r.searchRound.Pools {
		if pool.Tool != graphtools.ToolNameSearchMemoryFacts {
			continue
		}
		q, ok := r.fixture.queryByID(pool.QueryID)
		if !ok {
			continue
		}
		names := temporalParametersOf(q)
		if len(names) == 0 {
			continue
		}
		observed++
		parameters := strings.Join(names, ",")
		for _, row := range pool.Scores {
			if row.Method != temporalLexicalMethod {
				continue
			}
			m.Lexical = append(m.Lexical, temporalLexicalRow{
				QueryID:        pool.QueryID,
				Parameters:     parameters,
				Method:         row.Method,
				ProviderWindow: row.Count,
			})
		}
		if pool.CallErr != nil && strings.Contains(pool.CallErr.Error(), memgraphLexicalOverflowMarker) {
			m.Overflow.Rows = append(m.Overflow.Rows, temporalOverflowRow{QueryID: pool.QueryID, Tool: pool.Tool, Stage: "call"})
		}
		if pool.ContractErr != nil && strings.Contains(pool.ContractErr.Error(), memgraphLexicalOverflowMarker) {
			m.Overflow.Rows = append(m.Overflow.Rows, temporalOverflowRow{QueryID: pool.QueryID, Tool: pool.Tool, Stage: "envelope"})
		}
	}
	m.Overflow.CallsObserved = observed
	m.Overflow.Occurrences = len(m.Overflow.Rows)
	return m
}

// temporalParametersOf lists the temporal fact-search parameters a fixture row
// supplies, in schema order. An empty result means the row is not a temporal
// call. Parameter names, never values, are recorded.
func temporalParametersOf(q queryRow) []string {
	var names []string
	for _, field := range []struct {
		name  string
		value string
	}{
		{"valid_at_after", q.ValidAtAfter},
		{"valid_at_before", q.ValidAtBefore},
		{"invalid_at_after", q.InvalidAtAfter},
		{"invalid_at_before", q.InvalidAtBefore},
		{"created_at_after", q.CreatedAtAfter},
		{"created_at_before", q.CreatedAtBefore},
		{"as_of", q.AsOf},
	} {
		if field.value != "" {
			names = append(names, field.name)
		}
	}
	if q.IncludeInvalidated {
		names = append(names, "include_invalidated")
	}
	return names
}

// measureExtractionCoverage counts the dated edges over the total edges the
// extraction gate read for the ingested corpus. The reads are the tool's own
// envelopes, so the count is the stored state the write path produced and it
// predates every mutation-phase deletion.
func measureExtractionCoverage(r *run) temporalCoverageReport {
	report := temporalCoverageReport{Note: temporalCoverageNote}
	if r.ingest == nil || len(r.ingest.order) == 0 || r.envelopeLog == nil {
		report.Note = "no extraction-gate read was captured for this run, so the dated-edge ratio is not measured"
		return report
	}
	records := r.envelopeLog.snapshot()
	report.EpisodesExpected = len(r.ingest.order)
	edges := make(map[string]bool) // edge UUID -> dated
	undecodable := 0
	for _, uuid := range r.ingest.order {
		// The extraction gate calls the tool once per episode with a
		// one-element list; a later phase may re-read the same episode, and
		// the first matching capture is the gate's.
		args := fmt.Sprintf(`{"episode_uuids":[%q]}`, uuid)
		rec, ok := firstEnvelope(records, graphtools.ToolNameGetEpisodeEntities, args)
		if !ok || rec.Err != "" {
			continue
		}
		var view struct {
			Edges []struct {
				UUID    string `json:"uuid"`
				ValidAt string `json:"valid_at"`
			} `json:"edges"`
		}
		if err := json.Unmarshal([]byte(rec.Raw), &view); err != nil {
			undecodable++
			continue
		}
		report.EpisodesMatched++
		for _, edge := range view.Edges {
			edges[edge.UUID] = edges[edge.UUID] || edge.ValidAt != ""
		}
	}
	report.TotalEdges = len(edges)
	for _, dated := range edges {
		if dated {
			report.DatedEdges++
		}
	}
	if undecodable > 0 {
		report.Note = fmt.Sprintf("%s %d episode read(s) could not be decoded and are excluded.", temporalCoverageNote, undecodable)
	}
	if report.TotalEdges == 0 {
		if report.EpisodesMatched == 0 {
			report.Note = "no extraction-gate read matched a submitted episode, so the dated-edge ratio is not measured"
		} else {
			report.Note = "no edge was returned by the extraction-gate reads, so the dated-edge ratio has no denominator and is not evaluated"
		}
		return report
	}
	report.Evaluated = true
	report.Ratio = float64(report.DatedEdges) / float64(report.TotalEdges)
	return report
}

// firstEnvelope returns the first captured call for a tool with exactly the
// given argument string.
func firstEnvelope(records []envelopeRecord, tool, args string) (envelopeRecord, bool) {
	for _, rec := range records {
		if rec.Tool == tool && rec.Args == args {
			return rec, true
		}
	}
	return envelopeRecord{}, false
}

// describeTemporalConfigCopy compares the loaded configuration file with the
// deployed default file. The comparison reads both files read-only, records
// their SHA-256 fingerprints and the differing line numbers, and never carries
// line content into evidence: a differing line is named by its section and key,
// with values reported only when both sides are boolean switches.
func describeTemporalConfigCopy(r *run) temporalConfigCopy {
	return compareConfigFiles(defaultConfigPath, cmp.Or(r.opts.ConfigPath, defaultConfigPath), r.provenance.ConfigFingerprint)
}

// compareConfigFiles is the pure comparison behind describeTemporalConfigCopy.
func compareConfigFiles(deployedPath, loadedPath, loadedFingerprint string) temporalConfigCopy {
	c := temporalConfigCopy{LoadedPath: loadedPath, HeldFixed: temporalConfigHeldFixed, LoadedFingerprint: loadedFingerprint}
	if filepath.Clean(c.LoadedPath) == filepath.Clean(deployedPath) {
		c.DeployedPath = deployedPath
		if c.LoadedFingerprint == "" {
			_, fingerprint, err := configFileFingerprint(c.LoadedPath)
			if err != nil {
				c.Note = fmt.Sprintf("The loaded configuration could not be fingerprinted: %s.", err)
				return c
			}
			c.LoadedFingerprint = fingerprint
		}
		c.DeployedFingerprint = c.LoadedFingerprint
		c.Note = "The deployed configuration file was loaded directly; no runtime copy was used."
		return c
	}

	c.DeployedPath = deployedPath
	deployed, err := os.ReadFile(c.DeployedPath)
	if err != nil {
		c.Note = fmt.Sprintf("The deployed configuration could not be read for comparison: %s.", err)
		return c
	}
	loaded, err := os.ReadFile(c.LoadedPath)
	if err != nil {
		c.Note = fmt.Sprintf("The loaded configuration could not be read for comparison: %s.", err)
		return c
	}
	c.DeployedFingerprint = fingerprintBytes(deployed)
	// The load-time fingerprint from provenance is the authority for the bytes
	// the run actually used. The disk bytes are compared against the deployed
	// file for the audit trail, and a disk read that no longer matches the
	// load-time fingerprint is reported rather than silently adopted.
	diskFingerprint := fingerprintBytes(loaded)
	if c.LoadedFingerprint == "" {
		c.LoadedFingerprint = diskFingerprint
	}
	c.DifferingLines = differingLineNumbers(deployed, loaded)
	switch len(c.DifferingLines) {
	case 0:
		c.Note = "The loaded file differs from the deployed file in no line; it is a byte-identical copy."
	case 1:
		c.FieldChange = singleFieldChange(deployed, loaded, c.DifferingLines[0])
		c.Note = "The loaded configuration is a runtime copy; the deployed file was never modified."
	default:
		c.FieldChange = fmt.Sprintf("line numbers %v differ; the single-field guarantee does not hold, inspect both files before comparing runs", c.DifferingLines)
		c.Note = "The loaded configuration is a runtime copy; the deployed file was never modified."
	}
	if c.LoadedFingerprint != diskFingerprint {
		c.PostLoadChange = true
		c.Note = fmt.Sprintf(
			"The runtime copy changed on disk after it was loaded: the load-time fingerprint is %s and the file now reads as %s. The line comparison is against the current bytes, not the loaded ones, so the fixed-configuration guarantee cannot be certified for this run.",
			c.LoadedFingerprint, diskFingerprint)
		c.HeldFixed = "not verified: the runtime copy changed on disk after it was loaded, so the bytes this run used cannot be compared"
		if c.FieldChange != "" {
			c.FieldChange = fmt.Sprintf("current-disk comparison only (not the loaded bytes): %s", c.FieldChange)
		}
	}
	return c
}

// fingerprintBytes returns the SHA-256 hex of file bytes.
func fingerprintBytes(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// differingLineNumbers returns the 1-based numbers of the lines that differ
// between two files. A length difference counts as a difference on the missing
// lines.
func differingLineNumbers(deployed, loaded []byte) []int {
	left := bytes.Split(deployed, []byte("\n"))
	right := bytes.Split(loaded, []byte("\n"))
	var lines []int
	for i := range max(len(left), len(right)) {
		var l, r []byte
		if i < len(left) {
			l = left[i]
		}
		if i < len(right) {
			r = right[i]
		}
		if !bytes.Equal(l, r) {
			lines = append(lines, i+1)
		}
	}
	return lines
}

// singleFieldChange names one differing line as section.key. Values are
// reported only when both sides are boolean switches, which carry no secret;
// any other value is omitted.
func singleFieldChange(deployed, loaded []byte, line int) string {
	left := bytes.Split(deployed, []byte("\n"))
	right := bytes.Split(loaded, []byte("\n"))
	if line < 1 || line > len(left) || line > len(right) {
		return fmt.Sprintf("line %d differs; value omitted", line)
	}
	key, oldValue, _ := strings.Cut(strings.TrimSpace(string(left[line-1])), ":")
	_, newValue, _ := strings.Cut(strings.TrimSpace(string(right[line-1])), ":")
	if key == "" {
		return fmt.Sprintf("line %d differs; value omitted", line)
	}
	name := key
	if section := enclosingSection(left, line-1); section != "" {
		name = fmt.Sprintf("%s.%s", section, key)
	}
	oldValue, newValue = strings.TrimSpace(oldValue), strings.TrimSpace(newValue)
	if isBoolLiteral(oldValue) && isBoolLiteral(newValue) {
		return fmt.Sprintf("line %d: %s: %s -> %s", line, name, oldValue, newValue)
	}
	return fmt.Sprintf("line %d: %s (value omitted)", line, name)
}

// enclosingSection returns the key of the nearest preceding top-level line,
// which is the section a differing indented line belongs to.
func enclosingSection(lines [][]byte, index int) string {
	for i := index - 1; i >= 0; i-- {
		line := string(lines[i])
		if line == "" || line[0] == ' ' || line[0] == '\t' || line[0] == '#' {
			continue
		}
		key, _, ok := strings.Cut(line, ":")
		if ok {
			return key
		}
		return ""
	}
	return ""
}

// isBoolLiteral reports whether a trimmed configuration value is a boolean
// switch, the only value class this comparison may report.
func isBoolLiteral(value string) bool {
	return value == "true" || value == "false"
}

// priorAttempts lists the earlier run directories in the evidence root and the
// outcome each recorded. An earlier blocked or failed attempt stays visible in
// the current record instead of disappearing from the evidence root. A run
// directory without a readable machine record is listed with outcome
// "no-record" rather than omitted.
func priorAttempts(evidenceDir, currentRunDir string) []temporalPriorAttempt {
	entries, err := os.ReadDir(evidenceDir)
	if err != nil {
		return nil
	}
	var attempts []temporalPriorAttempt
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		if _, parseErr := time.Parse(runDirLayout, entry.Name()); parseErr != nil {
			continue
		}
		dir := filepath.Join(evidenceDir, entry.Name())
		if currentRunDir != "" && filepath.Clean(dir) == filepath.Clean(currentRunDir) {
			continue
		}
		outcome := "no-record"
		if data, readErr := os.ReadFile(filepath.Join(dir, resultsArtifactName)); readErr == nil {
			var record struct {
				Outcome string `json:"outcome"`
			}
			if json.Unmarshal(data, &record) == nil && record.Outcome != "" {
				outcome = record.Outcome
			}
		}
		attempts = append(attempts, temporalPriorAttempt{Name: entry.Name(), Outcome: outcome})
	}
	slices.SortFunc(attempts, func(a, b temporalPriorAttempt) int { return strings.Compare(a.Name, b.Name) })
	return attempts
}

// securityResultsRecord is the minimal replacement written after a late scan
// hit. It quotes nothing captured, because the capture that left the evidence
// directory is exactly the content that carried the needle.
func securityResultsRecord(runDir string) resultsRecord {
	return resultsRecord{
		RunDir:   runDir,
		Outcome:  string(OutcomeSecurityFailure),
		ExitCode: 1,
		Abort:    string(abortSecurity),
		Note:     "observations, extraction gate, and per-query classes were omitted: a credential-scan hit removed the original record; see record.md under the Sanitization heading",
	}
}

// episodeGateRows renders TASK-010's extraction map in fixture order. An empty
// list means the gate never ran; the record states that explicitly.
func episodeGateRows(r *run) []episodeGateRow {
	if r.ingest == nil {
		// An empty slice, not nil: the machine record states "no episode
		// reached the gate" rather than leaving the field absent.
		return []episodeGateRow{}
	}
	rows := make([]episodeGateRow, 0, len(r.ingest.order))
	for _, uuid := range r.ingest.order {
		counts := r.ingest.extraction[uuid]
		ref := r.ingest.episodes[uuid]
		rows = append(rows, episodeGateRow{
			EpisodeUUID: uuid,
			Topic:       ref.Topic,
			Nodes:       counts.Nodes,
			Facts:       counts.Facts,
			Missing:     counts.Missing,
			Truncated:   counts.Truncated,
		})
	}
	return rows
}

const (
	// recallBar and complianceBar are the two acceptance targets. They are
	// evaluated only when the corpus declares expectations; an original-corpus
	// run renders NOT-EVALUABLE instead of a verdict.
	recallBar     = 0.85
	complianceBar = 0.95
)

// isEnglishItem reports whether item contains no non-Latin-script character
// after removing verbatim, case-sensitive substring occurrences of each
// declared proper name. Digits, punctuation, symbols, and combining marks
// (Common/Inherited scripts) are exempt; unassigned and other-script runes
// are non-English.
func isEnglishItem(item string, declaredProperNames []string) bool {
	remaining := item
	for _, name := range declaredProperNames {
		if name == "" {
			continue
		}
		remaining = strings.ReplaceAll(remaining, name, "")
	}
	for _, r := range remaining {
		if unicode.Is(unicode.Latin, r) || unicode.Is(unicode.Common, r) || unicode.Is(unicode.Inherited, r) {
			continue
		}
		return false
	}
	return true
}

// missingDeclaredNames returns the declared names that do not occur as
// case-sensitive substrings of any item.
func missingDeclaredNames(items []string, declared []string) []string {
	missing := make([]string, 0, len(declared))
	for _, name := range declared {
		if name == "" {
			continue
		}
		found := false
		for _, item := range items {
			if strings.Contains(item, name) {
				found = true
				break
			}
		}
		if !found {
			missing = append(missing, name)
		}
	}
	return missing
}

// buildRecallReport computes the per-episode ratios and the sum/sum
// micro-average. Truncated rows and undeclared rows are excluded from both
// sums; the aggregate is NOT-EVALUABLE (Evaluated false, Aggregate zero)
// when the valid-row denominator is zero, so the 0/0 guard is structural.
func buildRecallReport(inputs []recallInput) recallReport {
	report := recallReport{Rows: make([]recallRow, 0, len(inputs))}
	for _, in := range inputs {
		if in.Mismatch {
			report.MismatchedUUIDs = append(report.MismatchedUUIDs, in.EpisodeUUID)
			continue
		}
		row := recallRow{
			EpisodeUUID: in.EpisodeUUID,
			Topic:       in.Topic,
			StoredFacts: in.StoredFacts,
			Expected:    in.Expected,
			Truncated:   in.Truncated,
		}
		switch {
		case in.Expected <= 0:
			// No declared expectation: NOT-EVALUABLE, never Expected=0 math.
		case in.Truncated:
			// A clamped storage read undercounts the numerator: reject it.
			report.TruncatedRows++
		default:
			row.Ratio = float64(in.StoredFacts) / float64(in.Expected)
			row.Evaluated = true
			row.OverExtracted = row.Ratio > 1
			report.StoredFacts += in.StoredFacts
			report.Expected += in.Expected
			report.Covered++
		}
		report.Rows = append(report.Rows, row)
	}
	report.TotalEpisodes = len(inputs) - len(report.MismatchedUUIDs)
	if report.Expected > 0 {
		report.Evaluated = true
		report.Aggregate = float64(report.StoredFacts) / float64(report.Expected)
		report.Passed = report.Aggregate >= recallBar
	}
	return report
}

// buildComplianceReport computes per-episode classification and the POOLED
// aggregate. Zero-item episodes render their own state and are excluded
// from the pooled sums; a missing declared name hard-fails the episode (and
// therefore the gate) independent of the pooled ratio. Evaluation is gated
// twice: the corpus must declare English-gate expectations (mirroring
// recall), and at least one item must be classified. A corpus without
// declarations is NOT-EVALUABLE even when extraction produced items, and a
// zero pooled total is NOT-EVALUABLE, never 0/0.
func buildComplianceReport(inputs []complianceInput, corpusDeclaresExpectations bool) complianceReport {
	report := complianceReport{Rows: make([]complianceRow, 0, len(inputs))}
	for _, in := range inputs {
		if in.Mismatch {
			report.MismatchedUUIDs = append(report.MismatchedUUIDs, in.EpisodeUUID)
			continue
		}
		missing := missingDeclaredNames(in.Items, in.Declared)
		row := complianceRow{
			EpisodeUUID:  in.EpisodeUUID,
			Topic:        in.Topic,
			Items:        len(in.Items),
			MissingNames: missing,
			HardFailed:   len(missing) > 0,
		}
		if row.Items == 0 {
			row.ZeroItems = true
			report.ZeroItemEpisodes++
		} else {
			for _, item := range in.Items {
				if isEnglishItem(item, in.Declared) {
					row.EnglishItems++
				}
			}
			row.Ratio = float64(row.EnglishItems) / float64(row.Items)
			report.EnglishItems += row.EnglishItems
			report.TotalItems += row.Items
		}
		report.Rows = append(report.Rows, row)
		if row.HardFailed {
			report.HardFailed = true
		}
	}
	if corpusDeclaresExpectations && report.TotalItems > 0 {
		report.Evaluated = true
		report.Aggregate = float64(report.EnglishItems) / float64(report.TotalItems)
		report.Passed = report.Aggregate >= complianceBar && !report.HardFailed
	}
	return report
}

// collectEpisodeMeasurements joins the fixture's per-episode expectations to
// the extracted state by fixture name. An ingested episode with no fixture
// row is a mismatch carrying its UUID; a fixture episode with no ingested
// UUID is reported by its fixture name (the only identifier it has).
func collectEpisodeMeasurements(r *run) ([]recallInput, []complianceInput, []string) {
	if r.fixture == nil || r.ingest == nil || len(r.ingest.extraction) == 0 {
		return nil, nil, nil
	}
	byName := make(map[string]*episode, len(r.fixture.Episodes))
	for i := range r.fixture.Episodes {
		byName[r.fixture.Episodes[i].Name] = &r.fixture.Episodes[i]
	}
	matched := make(map[string]bool, len(r.fixture.Episodes))
	recall := make([]recallInput, 0, len(r.ingest.order))
	compliance := make([]complianceInput, 0, len(r.ingest.order))
	for _, uuid := range r.ingest.order {
		ref := r.ingest.episodes[uuid]
		ep, ok := byName[ref.Name]
		if !ok {
			recall = append(recall, recallInput{EpisodeUUID: uuid, Topic: ref.Topic, Mismatch: true})
			compliance = append(compliance, complianceInput{EpisodeUUID: uuid, Topic: ref.Topic, Mismatch: true})
			continue
		}
		matched[ep.Name] = true
		counts := r.ingest.extraction[uuid]
		recall = append(recall, recallInput{
			EpisodeUUID: uuid,
			Topic:       ref.Topic,
			StoredFacts: counts.Facts,
			Expected:    ep.ExpectedStatements,
			Truncated:   counts.Truncated,
		})
		compliance = append(compliance, complianceInput{
			EpisodeUUID: uuid,
			Topic:       ref.Topic,
			Items:       r.ingest.items[uuid],
			Declared:    ep.ProperNames,
		})
	}
	var unmatched []string
	for i := range r.fixture.Episodes {
		if !matched[r.fixture.Episodes[i].Name] {
			unmatched = append(unmatched, r.fixture.Episodes[i].Name)
		}
	}
	return recall, compliance, unmatched
}

// buildSpotCheck records the manual spot-check placeholder for the sampled
// episodes. The sample is UUIDs only; the verdict is the operator's field.
func buildSpotCheck(recall []recallInput) spotCheckRecord {
	sampled := make([]string, 0, len(recall))
	for _, in := range recall {
		if !in.Mismatch {
			sampled = append(sampled, in.EpisodeUUID)
		}
	}
	return spotCheckRecord{
		SampledEpisodes: sampled,
		Verdict:         "",
		Limit:           "The recall count-ratio is a quantity proxy: a wrong statement can inflate it. Verify on the sampled episodes that the RIGHT statements survive, and record the verdict in this section at the live gate.",
	}
}

// buildRecallCompliance assembles the acceptance report from the run state.
func buildRecallCompliance(r *run) *recallComplianceReport {
	recallInputs, complianceInputs, unmatchedFixture := collectEpisodeMeasurements(r)
	recall := buildRecallReport(recallInputs)
	recall.UnmatchedFixtureEpisodes = unmatchedFixture

	// Both bars share one corpus-level evaluability switch: the corpus
	// declares English-gate expectations when a joined episode carries a
	// positive expected statement count. The original corpus declares none,
	// so its run renders both bars NOT-EVALUABLE even though extraction
	// produced items to classify.
	declaresExpectations := false
	for _, in := range recallInputs {
		if !in.Mismatch && in.Expected > 0 {
			declaresExpectations = true
			break
		}
	}

	compliance := buildComplianceReport(complianceInputs, declaresExpectations)
	compliance.UnmatchedFixtureEpisodes = unmatchedFixture
	return &recallComplianceReport{
		CorpusSelection: r.opts.CorpusSelection,
		Recall:          recall,
		Compliance:      compliance,
		SpotCheck:       buildSpotCheck(recallInputs),
	}
}

// sweepPrecision is a row's precision. A zero denominator yields zero here;
// the renderer states "no rows returned" instead of showing a ratio.
func sweepPrecision(r sweepRow) float64 {
	if r.Returned == 0 {
		return 0
	}
	return float64(r.RelevantReturned) / float64(r.Returned)
}

// sweepRecall is a row's recall against the STORED cluster, never the
// returned rows. A zero denominator yields zero here; the renderer states
// "no stored cluster rows" instead of showing a ratio.
func sweepRecall(r sweepRow) float64 {
	if r.RelevantSet == 0 {
		return 0
	}
	return float64(r.RelevantReturned) / float64(r.RelevantSet)
}

// scoreSummary reduces admitted cosine scores to count/min/max/median. An
// empty input is all zeros, never NaN.
func scoreSummary(scores []float64) sweepScoreSummary {
	if len(scores) == 0 {
		return sweepScoreSummary{}
	}
	ordered := slices.Clone(scores)
	slices.Sort(ordered)
	middle := len(ordered) / 2
	median := ordered[middle]
	if len(ordered)%2 == 0 {
		median = (ordered[middle-1] + ordered[middle]) / 2
	}
	return sweepScoreSummary{
		Count:  len(ordered),
		Min:    ordered[0],
		Max:    ordered[len(ordered)-1],
		Median: median,
	}
}

// aggregateSweepRuns groups runs by floor and micro-averages across queries
// and runs: sums of returned rows, relevant returned rows, and stored
// cluster rows. Per-query rows are summed across runs of the same floor.
func aggregateSweepRuns(runs []sweepRun) []sweepFloor {
	type accumulator struct {
		returned         int
		relevantReturned int
		relevantSet      int
		runs             int
		scores           []float64
		truncated        int
		unjoined         int
		rows             map[string]*sweepRow
	}
	byFloor := make(map[float64]*accumulator)
	for _, run := range runs {
		acc := byFloor[run.Floor]
		if acc == nil {
			acc = &accumulator{rows: make(map[string]*sweepRow)}
			byFloor[run.Floor] = acc
		}
		acc.runs++
		acc.truncated += run.TruncatedEpisodes
		acc.unjoined += run.UnjoinedPools
		acc.scores = append(acc.scores, run.Scores...)
		for _, row := range run.Rows {
			acc.returned += row.Returned
			acc.relevantReturned += row.RelevantReturned
			acc.relevantSet += row.RelevantSet
			merged := acc.rows[row.QueryID]
			if merged == nil {
				merged = &sweepRow{Floor: run.Floor, QueryID: row.QueryID}
				acc.rows[row.QueryID] = merged
			}
			merged.Returned += row.Returned
			merged.RelevantReturned += row.RelevantReturned
			merged.RelevantSet += row.RelevantSet
		}
	}

	floors := make([]sweepFloor, 0, len(byFloor))
	for floor, acc := range byFloor {
		rows := make([]sweepRow, 0, len(acc.rows))
		for _, row := range acc.rows {
			rows = append(rows, *row)
		}
		slices.SortFunc(rows, func(a, b sweepRow) int { return strings.Compare(a.QueryID, b.QueryID) })
		f := sweepFloor{
			Floor:             floor,
			Runs:              acc.runs,
			Returned:          acc.returned,
			RelevantReturned:  acc.relevantReturned,
			RelevantSet:       acc.relevantSet,
			Scores:            scoreSummary(acc.scores),
			TruncatedEpisodes: acc.truncated,
			UnjoinedPools:     acc.unjoined,
			Rows:              rows,
		}
		f.PrecisionDecidable = f.Returned > 0
		if f.PrecisionDecidable {
			f.Precision = float64(f.RelevantReturned) / float64(f.Returned)
		}
		f.RecallDecidable = f.RelevantSet > 0
		if f.RecallDecidable {
			f.Recall = float64(f.RelevantReturned) / float64(f.RelevantSet)
		}
		floors = append(floors, f)
	}
	slices.SortFunc(floors, func(a, b sweepFloor) int { return cmp.Compare(a.Floor, b.Floor) })
	return floors
}

// chooseFloorRecallFirst returns the floor maximizing micro-averaged recall;
// ties prefer the LOWER floor (admit more; the result limits are the junk
// control). ok is false when no floor has a decidable recall.
func chooseFloorRecallFirst(rows []sweepRow) (floor float64, ok bool) {
	type sums struct {
		relevantReturned int
		relevantSet      int
	}
	byFloor := make(map[float64]*sums)
	for _, row := range rows {
		s := byFloor[row.Floor]
		if s == nil {
			s = &sums{}
			byFloor[row.Floor] = s
		}
		s.relevantReturned += row.RelevantReturned
		s.relevantSet += row.RelevantSet
	}
	bestRecall := 0.0
	for candidate, s := range byFloor {
		if s.relevantSet == 0 {
			continue
		}
		recall := float64(s.relevantReturned) / float64(s.relevantSet)
		switch {
		case !ok, recall > bestRecall, recall == bestRecall && candidate < floor:
			floor, bestRecall, ok = candidate, recall, true
		}
	}
	return floor, ok
}

// chooseSweepPolicy records the recall-first choice and the precision cost
// against the highest-precision alternative floor. The record is evidence,
// not a configuration change.
func chooseSweepPolicy(floors []sweepFloor) sweepChosen {
	rows := make([]sweepRow, 0)
	for _, floor := range floors {
		rows = append(rows, floor.Rows...)
	}
	chosenFloor, ok := chooseFloorRecallFirst(rows)
	if !ok {
		return sweepChosen{Rationale: "no floor has a decidable recall: the stored cluster holds no rows, so no policy is chosen"}
	}
	var chosen sweepFloor
	for _, floor := range floors {
		if floor.Floor == chosenFloor {
			chosen = floor
			break
		}
	}
	var alternative sweepFloor
	alternativeSet := false
	for _, floor := range floors {
		if floor.Floor == chosenFloor || !floor.PrecisionDecidable {
			continue
		}
		switch {
		case !alternativeSet, floor.Precision > alternative.Precision,
			floor.Precision == alternative.Precision && floor.Floor < alternative.Floor:
			alternative, alternativeSet = floor, true
		}
	}
	delta := 0.0
	if alternativeSet {
		delta = chosen.Precision - alternative.Precision
	}
	return sweepChosen{
		Chosen:               true,
		Floor:                chosen.Floor,
		Recall:               chosen.Recall,
		Precision:            chosen.Precision,
		AlternativeSet:       alternativeSet,
		AlternativeFloor:     alternative.Floor,
		AlternativePrecision: alternative.Precision,
		PrecisionDelta:       delta,
		Rationale: fmt.Sprintf(
			"Recall-first: the chosen floor maximizes micro-averaged recall; ties prefer the lower floor because admitting more is preferred and the result limits are the junk control. The precision cost against the highest-precision alternative is %+.4f.",
			delta),
	}
}

// recordedFloor returns the run's swept normalized cosine floor. A sweep
// holds both search floors at the same value, so the node floor is preferred
// and the fact floor is the fallback.
func recordedFloor(c configProvenance) (float64, bool) {
	if c.NodeMinCosine != nil {
		return *c.NodeMinCosine, true
	}
	if c.FactsMinCosine != nil {
		return *c.FactsMinCosine, true
	}
	return 0, false
}

// currentSweepRun derives this run's sweep rows from returned-row verdicts
// and the STORED-side inventory. The relevant set is the stored cluster's
// rows, never the returned rows: deriving it from returns would make recall
// floor-insensitive. A pool that failed its contract contributes no rows but
// is counted, so an unjoinable pool is never a silent zero.
func currentSweepRun(r *run, floor float64) sweepRun {
	out := sweepRun{RunDir: r.runDir, Floor: floor}
	if r.fixture == nil || r.searchRound == nil || r.ingest == nil || !r.searchRound.Ran {
		return out
	}
	type tally struct {
		returned int
		relevant int
	}
	tallies := make(map[string]*tally)
	for _, pool := range r.searchRound.Pools {
		q, ok := r.fixture.queryByID(pool.QueryID)
		if !ok || q.Expect == clusterNone {
			continue
		}
		t := tallies[pool.QueryID]
		if t == nil {
			t = &tally{}
			tallies[pool.QueryID] = t
		}
		t.returned += len(pool.RowVerdicts)
		for _, verdict := range pool.RowVerdicts {
			if verdict == RowExpected {
				t.relevant++
			}
		}
		if pool.ContractErr != nil {
			out.UnjoinedPools++
		}
	}
	stored := make(map[string]int)
	truncated := make(map[string]int)
	for _, uuid := range r.ingest.order {
		ref := r.ingest.episodes[uuid]
		counts := r.ingest.extraction[uuid]
		stored[ref.Topic] += counts.Nodes + counts.Facts
		if counts.Truncated {
			truncated[ref.Topic]++
		}
	}
	flaggedTopics := make(map[string]bool)
	for _, q := range r.fixture.Queries {
		if q.Expect == clusterNone {
			continue
		}
		t := tallies[q.ID]
		if t == nil {
			t = &tally{}
		}
		out.Rows = append(out.Rows, sweepRow{
			Floor:            floor,
			QueryID:          q.ID,
			Returned:         t.returned,
			RelevantReturned: t.relevant,
			RelevantSet:      stored[q.Expect],
		})
		// Several queries may target one topic; a truncated episode is
		// flagged once for that cluster, not once per query.
		if !flaggedTopics[q.Expect] {
			out.TruncatedEpisodes += truncated[q.Expect]
			flaggedTopics[q.Expect] = true
		}
	}
	for _, pool := range r.searchRound.Pools {
		for _, row := range pool.Scores {
			for _, candidate := range row.Candidates {
				if candidate.Method == search.MethodCosineSimilarity.String() && candidate.Admitted {
					out.Scores = append(out.Scores, candidate.Score)
				}
			}
		}
	}
	return out
}

// discoverSweepRuns enumerates UTC-stamped sibling run directories and
// admits the ones measured on the same corpus fixture at a different
// recorded floor. Everything else is ignored and counted; a directory that
// is not a run directory at all is not a sibling.
func discoverSweepRuns(evidenceDir, currentRunDir, corpusHash string, currentFloor float64) ([]sweepRun, int) {
	entries, err := os.ReadDir(evidenceDir)
	if err != nil {
		return nil, 0
	}
	ignored := 0
	admitted := make([]sweepRun, 0)
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		if _, parseErr := time.Parse(runDirLayout, entry.Name()); parseErr != nil {
			continue
		}
		dir := filepath.Join(evidenceDir, entry.Name())
		if currentRunDir != "" && filepath.Clean(dir) == filepath.Clean(currentRunDir) {
			continue
		}
		prov, ok := readSiblingProvenance(dir)
		if !ok {
			ignored++
			continue
		}
		floor, ok := recordedFloor(prov.Config)
		if !ok || prov.CorpusSHA256 != corpusHash || floor == currentFloor {
			ignored++
			continue
		}
		run := sweepRun{RunDir: dir, Floor: floor, Scores: readSiblingCandidateScores(dir)}
		run.Rows, run.TruncatedEpisodes, run.UnjoinedPools = readSiblingOwnRows(dir, floor)
		admitted = append(admitted, run)
	}
	slices.SortFunc(admitted, func(a, b sweepRun) int { return strings.Compare(a.RunDir, b.RunDir) })
	return admitted, ignored
}

// readSiblingProvenance reads one sibling's provenance.json. An unreadable or
// malformed file cannot confirm the corpus, so the sibling is ignored.
func readSiblingProvenance(dir string) (provenance, bool) {
	data, err := os.ReadFile(filepath.Join(dir, provenanceArtifact))
	if err != nil {
		return provenance{}, false
	}
	var p provenance
	if err := json.Unmarshal(data, &p); err != nil {
		return provenance{}, false
	}
	return p, true
}

// readSiblingOwnRows reads the sibling's own per-query rows from its
// results.json. The aggregated floor table is deliberately not used: it may
// already include other siblings, and re-reading it would double-count them.
func readSiblingOwnRows(dir string, floor float64) ([]sweepRow, int, int) {
	data, err := os.ReadFile(filepath.Join(dir, resultsArtifactName))
	if err != nil {
		return nil, 0, 0
	}
	var record struct {
		FloorSweep *struct {
			Own sweepOwnRun `json:"own"`
		} `json:"floor_sweep"`
	}
	if err := json.Unmarshal(data, &record); err != nil || record.FloorSweep == nil {
		return nil, 0, 0
	}
	own := record.FloorSweep.Own
	if own.Floor != floor {
		return nil, 0, 0
	}
	return own.Rows, own.TruncatedEpisodes, own.UnjoinedPools
}

// readSiblingCandidateScores collects one sibling's admitted cosine
// candidates' normalized scores from its per-candidate traces. Only the
// scores are used; the identity fields are discarded.
func readSiblingCandidateScores(dir string) []float64 {
	data, err := os.ReadFile(filepath.Join(dir, candidatesArtifactName))
	if err != nil {
		return nil
	}
	var scores []float64
	for line := range bytes.SplitSeq(data, []byte("\n")) {
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		var candidate candidateArtifact
		if err := json.Unmarshal(line, &candidate); err != nil {
			continue
		}
		if candidate.Leg == search.MethodCosineSimilarity.String() && candidate.Admitted {
			scores = append(scores, candidate.Score)
		}
	}
	return scores
}

// buildFloorSweep assembles the floor-sweep report from this run's own
// measurements and the admitted sibling runs. A run without a recorded floor
// is not a sweep run, so the report is absent.
func buildFloorSweep(r *run) *floorSweepReport {
	floor, ok := recordedFloor(r.provenance)
	if !ok {
		return nil
	}
	own := currentSweepRun(r, floor)
	runs := []sweepRun{own}
	siblings, ignored := discoverSweepRuns(r.opts.EvidenceDir, r.runDir, corpusHash(r), floor)
	withoutRows := 0
	for _, sibling := range siblings {
		if len(sibling.Rows) == 0 {
			withoutRows++
		}
	}
	runs = append(runs, siblings...)
	floors := aggregateSweepRuns(runs)
	report := &floorSweepReport{
		CurrentFloor:                floor,
		Floors:                      floors,
		Chosen:                      chooseSweepPolicy(floors),
		AdmittedSiblings:            len(siblings),
		IgnoredSiblings:             ignored,
		AdmittedSiblingsWithoutRows: withoutRows,
		Own: sweepOwnRun{
			Floor:             floor,
			Rows:              own.Rows,
			TruncatedEpisodes: own.TruncatedEpisodes,
			UnjoinedPools:     own.UnjoinedPools,
		},
	}
	if r.searchRound == nil || !r.searchRound.Ran {
		report.Note = "the retrieval round did not run, so this run contributed no sweep rows"
	}
	return report
}

// framingAggregate micro-averages recall over a side's valid rows. A row is
// valid when it declares an expected count and its numerator was not
// rejected by a truncated storage read. ok is false when the denominator
// sums to zero, so no 0/0 ratio is ever produced.
func framingAggregate(rows []recallRow) (float64, bool) {
	stored, expected := 0, 0
	for _, row := range rows {
		if row.Expected <= 0 || row.Truncated {
			continue
		}
		stored += row.StoredFacts
		expected += row.Expected
	}
	if expected == 0 {
		return 0, false
	}
	return float64(stored) / float64(expected), true
}

// joinGateCounts binds each recall row to the gate count recorded for the
// same episode. The gate count is the scoring operand; a disagreement is
// returned as a named flag rather than silently choosing one artifact's
// value.
func joinGateCounts(rows []recallRow, gate []episodeGateRow) ([]recallRow, []string) {
	byUUID := make(map[string]episodeGateRow, len(gate))
	for _, row := range gate {
		byUUID[row.EpisodeUUID] = row
	}
	joined := make([]recallRow, 0, len(rows))
	var mismatches []string
	for _, row := range rows {
		g, ok := byUUID[row.EpisodeUUID]
		switch {
		case !ok:
			mismatches = append(mismatches, fmt.Sprintf("episode %s: no gate-count row", row.EpisodeUUID))
		case g.Facts != row.StoredFacts:
			mismatches = append(mismatches, fmt.Sprintf(
				"episode %s: stored facts %d vs gate counts %d; the gate count is used",
				row.EpisodeUUID, row.StoredFacts, g.Facts))
			row.StoredFacts = g.Facts
			if row.Expected > 0 {
				row.Ratio = float64(row.StoredFacts) / float64(row.Expected)
				row.OverExtracted = row.Ratio > 1
			}
		}
		joined = append(joined, row)
	}
	return joined, mismatches
}

// defaultTierFraming reads the extraction backend's framing from the
// default-tier provenance row. Model and other-tier rows are deliberately
// not consulted: provenance is per model and per tier, and only the
// default tier carried extraction.
func defaultTierFraming(tiers []tierProvenance) (string, bool) {
	for _, tier := range tiers {
		if tier.Tier != "default" {
			continue
		}
		if tier.JSONSchema {
			return schemaFramingNative, true
		}
		return schemaFramingPrompt, true
	}
	return "", false
}

// episodeSetMismatch lists episode UUIDs present under one framing only,
// sorted for a stable record. A mismatch is flagged, never silently dropped.
func episodeSetMismatch(native, prompt []recallRow) []string {
	inNative := make(map[string]bool, len(native))
	for _, row := range native {
		inNative[row.EpisodeUUID] = true
	}
	inPrompt := make(map[string]bool, len(prompt))
	for _, row := range prompt {
		inPrompt[row.EpisodeUUID] = true
	}
	var mismatch []string
	for uuid := range inNative {
		if !inPrompt[uuid] {
			mismatch = append(mismatch, uuid)
		}
	}
	for uuid := range inPrompt {
		if !inNative[uuid] {
			mismatch = append(mismatch, uuid)
		}
	}
	slices.Sort(mismatch)
	return mismatch
}

// assembleFramingComparison combines the two sides into the comparison and
// the stop-rule state. The comparison is absent, with a named reason, when
// the native aggregate has no valid denominator: the stop rule would
// otherwise read an undecidable zero as below target.
func assembleFramingComparison(native, prompt framingPeer, rejected []string) *framingComparisonReport {
	report := &framingComparisonReport{
		Rejected:       rejected,
		NativeRun:      filepath.Base(native.RunDir),
		PromptRun:      filepath.Base(prompt.RunDir),
		JoinMismatches: prefixedJoinMismatches(native, prompt),
	}
	nativeAggregate, nativeDecidable := framingAggregate(native.Rows)
	report.NativeEvaluated = nativeDecidable
	if !nativeDecidable {
		report.NotEvaluable = "the native framing aggregate is not decidable: no episode has both a declared expected count and a valid numerator"
		return report
	}
	promptAggregate, promptDecidable := framingAggregate(prompt.Rows)
	report.PromptEvaluated = promptDecidable
	report.Comparison = &framingComparison{
		Native:          framingRecall{Framing: native.Framing, Rows: native.Rows, Aggregate: nativeAggregate},
		Prompt:          framingRecall{Framing: prompt.Framing, Rows: prompt.Rows, Aggregate: promptAggregate},
		BelowTarget:     nativeAggregate < recallBar,
		EpisodeMismatch: episodeSetMismatch(native.Rows, prompt.Rows),
	}
	if promptDecidable {
		delta := nativeAggregate - promptAggregate
		report.Delta = &delta
	}
	return report
}

// prefixedJoinMismatches labels each side's join disagreements with its
// framing so a reader can tell which run carried the inconsistent artifact.
func prefixedJoinMismatches(native, prompt framingPeer) []string {
	var out []string
	for _, peer := range []framingPeer{native, prompt} {
		for _, mismatch := range peer.JoinMismatches {
			out = append(out, peer.Framing+": "+mismatch)
		}
	}
	return out
}

// currentFramingPeer derives this run's side from the recall report and the
// extraction-gate rows.
func currentFramingPeer(r *run, framing string) framingPeer {
	recallInputs, _, _ := collectEpisodeMeasurements(r)
	recall := buildRecallReport(recallInputs)
	rows, mismatches := joinGateCounts(recall.Rows, episodeGateRows(r))
	return framingPeer{RunDir: r.runDir, Framing: framing, Rows: rows, JoinMismatches: mismatches}
}

// readSiblingFramingResults reads a sibling's per-episode recall rows and
// extraction-gate rows from its results.json. The recall_compliance section
// is required for admission; a missing extraction_gate leaves the counts
// unjoined, and the per-episode join then flags each such row by name rather
// than silently absorbing a count.
func readSiblingFramingResults(dir string) ([]recallRow, []episodeGateRow, bool) {
	data, err := os.ReadFile(filepath.Join(dir, resultsArtifactName))
	if err != nil {
		return nil, nil, false
	}
	var record struct {
		RecallCompliance *struct {
			Recall struct {
				Rows []recallRow `json:"rows"`
			} `json:"recall"`
		} `json:"recall_compliance"`
		ExtractionGate []episodeGateRow `json:"extraction_gate"`
	}
	if err := json.Unmarshal(data, &record); err != nil || record.RecallCompliance == nil {
		return nil, nil, false
	}
	return record.RecallCompliance.Recall.Rows, record.ExtractionGate, true
}

// discoverFramingPeer enumerates sibling run directories and admits the one
// measured on the same corpus at the opposite framing on the default tier.
// Every examined candidate that is not admitted contributes a named
// rejection reason; rejected candidates never satisfy the pair.
func discoverFramingPeer(evidenceDir, currentRunDir, corpusHash, currentFraming string) (framingPeer, []string, bool) {
	entries, err := os.ReadDir(evidenceDir)
	if err != nil {
		return framingPeer{}, nil, false
	}
	var rejected []string
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		if _, parseErr := time.Parse(runDirLayout, entry.Name()); parseErr != nil {
			continue
		}
		dir := filepath.Join(evidenceDir, entry.Name())
		if currentRunDir != "" && filepath.Clean(dir) == filepath.Clean(currentRunDir) {
			continue
		}
		prov, ok := readSiblingProvenance(dir)
		if !ok {
			rejected = append(rejected, entry.Name()+": unreadable provenance")
			continue
		}
		framing, ok := defaultTierFraming(prov.Tiers)
		if !ok {
			rejected = append(rejected, entry.Name()+": no default-tier framing provenance")
			continue
		}
		if prov.CorpusSHA256 != corpusHash {
			rejected = append(rejected, entry.Name()+": different corpus fixture")
			continue
		}
		if framing == currentFraming {
			rejected = append(rejected, entry.Name()+": same framing on the default tier ("+framing+")")
			continue
		}
		rows, gate, ok := readSiblingFramingResults(dir)
		if !ok {
			rejected = append(rejected, entry.Name()+": no readable recall report")
			continue
		}
		joined, mismatches := joinGateCounts(rows, gate)
		return framingPeer{RunDir: dir, Framing: framing, Rows: joined, JoinMismatches: mismatches}, rejected, true
	}
	return framingPeer{}, rejected, false
}

// buildFramingComparison pairs this run with the opposite-framing run on the
// same corpus and assembles the before/after comparison. A run with no
// default-tier framing provenance is pre-assembly: no comparison exists, so
// the report is absent rather than not-evaluable.
func buildFramingComparison(r *run) *framingComparisonReport {
	var tiers []tierProvenance
	if r.stack != nil {
		tiers = r.stack.tiers
	}
	currentFraming, ok := defaultTierFraming(tiers)
	if !ok {
		return nil
	}
	hash := corpusHash(r)
	peer, rejected, found := discoverFramingPeer(r.opts.EvidenceDir, r.runDir, hash, currentFraming)
	if !found {
		return &framingComparisonReport{
			NotEvaluable: fmt.Sprintf("no opposite-framing run found for corpus %s", hash),
			Rejected:     rejected,
		}
	}
	own := currentFramingPeer(r, currentFraming)
	native, prompt := own, peer
	if currentFraming == schemaFramingPrompt {
		native, prompt = peer, own
	}
	return assembleFramingComparison(native, prompt, rejected)
}

// queryEmptyClasses collects the per-query emptiness disambiguation TASK-013
// records, in observation order.
func queryEmptyClasses(obs []Observation) []queryEmptyClass {
	rows := make([]queryEmptyClass, 0)
	for _, o := range obs {
		class := o.Values["empty_class"]
		if class == "" {
			continue
		}
		rows = append(rows, queryEmptyClass{
			QueryID: o.Values["query"],
			Pool:    poolKind(o.Values["tool"]),
			Class:   class,
		})
	}
	return rows
}

// poolKind maps a tool name to its pool role.
func poolKind(tool string) string {
	switch tool {
	case graphtools.ToolNameSearchNodes:
		return poolKindNodes
	case graphtools.ToolNameSearchMemoryFacts:
		return poolKindFacts
	default:
		return tool
	}
}

// writeEnvelopes writes one file per recorded Call, verbatim.
func (w *evidenceWriter) writeEnvelopes(r *run) error {
	if err := w.ensureDir(envelopesDirName); err != nil {
		return err
	}
	if r.envelopeLog == nil {
		return nil
	}
	for _, rec := range r.envelopeLog.snapshot() {
		artifact := envelopeArtifact{
			Seq:        rec.Seq,
			Tool:       rec.Tool,
			Args:       rec.Args,
			Raw:        rec.Raw,
			Error:      rec.Err,
			DurationMS: rec.Duration.Milliseconds(),
		}
		name := fmt.Sprintf("%s/%d-%s.json", envelopesDirName, rec.Seq, rec.Tool)
		if err := w.writeJSON(name, artifact); err != nil {
			return err
		}
	}
	return nil
}

// writeTraffic writes both direction logs through TASK-004's landed writer
// (R9). No replacement helper exists: the direction strings are 004's frozen
// constants. An unresolved reranker leaves an empty reranker.jsonl, never a
// missing file.
func (w *evidenceWriter) writeTraffic(r *run) error {
	if err := w.ensureDir(trafficDirName); err != nil {
		return err
	}
	for _, target := range []struct {
		name      string
		direction string
	}{
		{name: chatTrafficName, direction: directionChat},
		{name: rerankerTrafficName, direction: directionReranker},
	} {
		if err := w.writeTrafficFile(r, target.name, target.direction); err != nil {
			return err
		}
	}
	return nil
}

// writeTrafficFile writes one direction's JSONL and scans it.
func (w *evidenceWriter) writeTrafficFile(r *run, rel, direction string) error {
	var buf bytes.Buffer
	if r.trafficLog != nil {
		if err := r.trafficLog.WriteJSONLFor(&buf, direction); err != nil {
			return fmt.Errorf(
				"write evidence: could not render the %s traffic log: %v; the traffic log captures the run's real model traffic, fix the capture and rerun the evidence write",
				direction, err)
		}
	}
	return w.writeFile(rel, buf.Bytes())
}

// writePools writes one UUID-keyed pool file per query and tool, so every
// cluster verdict in the record is re-derivable from the verbatim rows.
func (w *evidenceWriter) writePools(r *run) error {
	if err := w.ensureDir(poolsDirName); err != nil {
		return err
	}
	if r.searchRound == nil {
		return nil
	}
	for _, pool := range r.searchRound.Pools {
		rows, err := poolRows(pool)
		if err != nil {
			return err
		}
		name := fmt.Sprintf("%s/%s-%s.json", poolsDirName, pool.QueryID, poolKind(pool.Tool))
		if err := w.writeJSON(name, rows); err != nil {
			return err
		}
	}
	return nil
}

// poolRows decodes one envelope's rows into a UUID -> verbatim-row map. The row
// bytes are kept exactly as the envelope carried them.
func poolRows(pool poolResult) (map[string]json.RawMessage, error) {
	rows := make(map[string]json.RawMessage)
	if pool.RawEnvelope == "" {
		return rows, nil
	}
	var env struct {
		Results []json.RawMessage `json:"results"`
	}
	if err := json.Unmarshal([]byte(pool.RawEnvelope), &env); err != nil {
		return nil, fmt.Errorf(
			"write evidence: the retained %s envelope for query %s is not the search contract (no decodable results array): %v; the pool could not be keyed by row UUID, inspect the envelope artifact and rerun",
			pool.Tool, pool.QueryID, err)
	}
	for _, raw := range env.Results {
		var key struct {
			UUID string `json:"uuid"`
		}
		if err := json.Unmarshal(raw, &key); err != nil {
			return nil, fmt.Errorf(
				"write evidence: a retained %s row for query %s has no decodable uuid: %v; the pool could not be keyed by row UUID, inspect the envelope artifact and rerun",
				pool.Tool, pool.QueryID, err)
		}
		rows[key.UUID] = raw
	}
	return rows, nil
}

// writeScores writes TASK-005's captured channel rows as JSONL.
func (w *evidenceWriter) writeScores(r *run) error {
	var rows []scoreRow
	if r.stack != nil && r.stack.scores != nil {
		rows = r.stack.scores.snapshot()
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	for _, row := range rows {
		artifact := scoreArtifact{
			Tool:            row.Tool,
			Group:           row.Group,
			Method:          row.Method,
			Count:           row.Count,
			Min:             row.Min,
			Max:             row.Max,
			CosineConverted: row.CosineConverted,
			HasThreshold:    row.HasThreshold,
		}
		if err := enc.Encode(artifact); err != nil {
			return fmt.Errorf(
				"write evidence: could not serialize a captured score row: %v; the score capture is in-memory and lossless, report this as a harness defect and rerun",
				err)
		}
	}
	return w.writeFile(scoresArtifactName, buf.Bytes())
}

// writeCandidates writes one JSONL line per observed candidate, joined to
// its pool by query and tool and to its envelope file by seq. An absent or
// skipped retrieval round still leaves an empty file, never a missing one.
func (w *evidenceWriter) writeCandidates(r *run) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	if r.searchRound != nil && r.searchRound.Ran {
		for _, pool := range r.searchRound.Pools {
			for _, row := range pool.Scores {
				for _, candidate := range row.Candidates {
					artifact := candidateArtifact{
						Query:     pool.QueryID,
						Tool:      pool.Tool,
						Seq:       pool.SinkSeq,
						Leg:       candidate.Method,
						UUID:      candidate.UUID,
						Score:     candidate.Score,
						CosineRaw: candidate.CosineRaw,
						Admitted:  candidate.Admitted,
					}
					if err := enc.Encode(artifact); err != nil {
						return fmt.Errorf(
							"write evidence: could not serialize a captured candidate row: %v; the candidate capture is in-memory and lossless, report this as a harness defect and rerun",
							err)
					}
				}
			}
		}
	}
	return w.writeFile(candidatesArtifactName, buf.Bytes())
}

// buildProvenance assembles the runtime half of provenance.json. Every probe is
// best-effort: missing git metadata or an absent docker daemon is recorded with
// its cause and never aborts the record.
func buildProvenance(r *run) provenance {
	commit, branch := gitIdentity()
	p := provenance{
		Config:          r.provenance,
		Commit:          commit,
		Branch:          branch,
		Timestamp:       time.Now().UTC().Format(time.RFC3339),
		RunDir:          r.runDir,
		Command:         evidenceCommandLine(r.opts),
		ContainerDigest: containerDigest(),
		CorpusSHA256:    corpusHash(r),
		Environment:     probeEnvironment(),
	}
	if r.stack != nil {
		p.Tiers = r.stack.tiers
		p.JournalPath = r.stack.journalAbsPath
		// The config listing names every configured entry; the assembled stack
		// names the ONE reranker that was actually resolved. Recording the
		// resolved set keeps a disabled reranker from looking enabled.
		p.Config.Rerankers = resolvedRerankers(r.stack.rerankerEntry)
	}
	return p
}

// resolvedRerankers renders the reranker the run actually used, or nothing when
// none resolved. The host is scheme://host only: never a key.
func resolvedRerankers(entry *rerankers.Entry) []endpointProvenance {
	if entry == nil {
		return nil
	}
	return []endpointProvenance{{
		Name:     entry.Name,
		Host:     endpointHost(entry.BaseURL),
		Model:    entry.Model,
		Protocol: entry.Protocol,
	}}
}

// gitIdentity reads the commit and branch read-only. A failure is recorded with
// its cause, never fatal.
func gitIdentity() (string, string) {
	commit, err := probeOutput(probeTimeout, "git", "rev-parse", "HEAD")
	if err != nil {
		commit = fmt.Sprintf("unknown (%v)", err)
	}
	branch, err := probeOutput(probeTimeout, "git", "rev-parse", "--abbrev-ref", "HEAD")
	if err != nil {
		branch = fmt.Sprintf("unknown (%v)", err)
	}
	return commit, branch
}

// containerDigest reads the TASK-018 target's exported pin. A bare `go run` has
// no export, which the placeholder states.
func containerDigest() string {
	if v := os.Getenv("GRAPHMEMORY_MEMGRAPH_DIGEST"); v != "" {
		return v
	}
	return digestNotCaptured
}

// corpusHash records the hash of the corpus fixture the run actually loaded,
// not a re-read of a constant path: a selected English run must record the
// English file's bytes. A nil fixture means the preflight load never ran.
func corpusHash(r *run) string {
	if r.fixture == nil {
		return "not captured: the corpus fixture was not loaded before this record was written"
	}
	return r.fixture.fingerprint()
}

// probeEnvironment renders the one-line environment facts. Docker probes are
// best-effort and named when they fail.
func probeEnvironment() string {
	docker := probeVersion("docker", "version", "--format", "{{.Server.Version}}")
	compose := probeVersion("docker", "compose", "version", "--short")
	return fmt.Sprintf("docker %s, compose %s, %s/%s, %s",
		docker, compose, runtime.GOOS, runtime.GOARCH, runtime.Version())
}

// probeVersion returns the trimmed probe output or a named failure.
func probeVersion(name string, args ...string) string {
	out, err := probeOutput(probeTimeout, name, args...)
	if err != nil {
		return "unknown (probe failed)"
	}
	return out
}

// probeOutput runs a read-only probe with a bounded timeout.
func probeOutput(timeout time.Duration, name string, args ...string) (string, error) {
	if _, err := exec.LookPath(name); err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	out, err := exec.CommandContext(ctx, name, args...).Output()
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

// evidenceCommandLine reconstructs the invocation with its option set, so the
// record's Command heading is copy-pasteable.
func evidenceCommandLine(o options) string {
	args := []string{"go", "run", "./tests/graphtools-e2e/"}
	args = append(args,
		"--config-path", o.ConfigPath,
		"--evidence-dir", o.EvidenceDir,
		"--chat", o.ChatSelection,
		"--corpus", o.CorpusSelection,
		"--bolt-uri", o.BoltURI)
	if o.StrictRelevance {
		args = append(args, "--strict-relevance")
	}
	if len(o.ScenarioFilter) > 0 {
		args = append(args, "--scenarios", strings.Join(o.ScenarioFilter, ","))
	}
	if o.InjectFailure != "" {
		args = append(args, "--inject-failure", o.InjectFailure)
	}
	return strings.Join(args, " ")
}

// fileExists reports whether path is a regular file.
func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

// buildInventory lists every file already in the run directory with its byte
// size, in path order. A walk failure is reported: a partial inventory would
// silently understate what the record certifies.
func buildInventory(runDir string) ([]artifactEntry, error) {
	var entries []artifactEntry
	err := filepath.WalkDir(runDir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		rel, relErr := filepath.Rel(runDir, path)
		if relErr != nil {
			return relErr
		}
		info, infoErr := d.Info()
		if infoErr != nil {
			return infoErr
		}
		entries = append(entries, artifactEntry{Path: filepath.ToSlash(rel), Size: info.Size()})
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf(
			"write evidence: could not inventory the run directory %q: %v; the artifact inventory is part of the record, so check the evidence directory permissions and rerun",
			runDir, err)
	}
	slices.SortFunc(entries, func(a, b artifactEntry) int {
		return strings.Compare(a.Path, b.Path)
	})
	return entries, nil
}

// renderRecord produces the canonical markdown. Pure given its inputs, so the
// heading-presence test runs offline. The extraction gate and per-query
// emptiness are passed explicitly so they render as DISTINCT sections, never
// absorbed into the aggregate not_applicable count (spec FR-9/FR-13). The
// trailing temporal measurement section is optional: a run that recorded none
// (any corpus but the dated one) renders no section, so its record keeps the
// heading sequence it always had.
func renderRecord(p provenance, obs []Observation, summary runSummary, outcome Outcome, exitCode int, stdout []byte, scan scanOutcome, inventory []artifactEntry, gate []episodeGateRow, emptyClasses []queryEmptyClass, report *recallComplianceReport, sweep *floorSweepReport, framing *framingComparisonReport, temporal ...*temporalMeasurements) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# Evidence: graphtools-e2e — %s — %s\n\n", evidenceProviderName, filepath.Base(p.RunDir))
	fmt.Fprintf(&b, "- Date (ISO 8601): %s\n", p.Timestamp)
	fmt.Fprintf(&b, "- Environment: %s\n\n", p.Environment)

	renderCommand(&b, p.Command)
	renderExitStatus(&b, summary, outcome, exitCode, stdout)
	renderProvenance(&b, p)
	renderVerdictTable(&b, obs)
	renderExtractionGate(&b, gate)
	renderRecallCompliance(&b, report)
	renderFloorSweep(&b, sweep)
	renderFramingComparison(&b, framing)
	renderRawOutput(&b, stdout)
	renderPerQueryPools(&b, emptyClasses)
	renderScoreObservations(&b)
	if len(temporal) > 0 && temporal[0] != nil {
		renderTemporalMeasurements(&b, temporal[0])
	}
	renderFindings(&b, obs)
	renderFailedPaths(&b)
	renderSanitization(&b, scan)
	renderInventory(&b, inventory)
	return b.String()
}

// renderSecurityReplacementRecord is the record written after a late hit
// removed the rendered record. It keeps every canonical heading greppable and
// quotes nothing from the removed content.
func renderSecurityReplacementRecord(p provenance, scan scanOutcome, inventory []artifactEntry) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# Evidence: graphtools-e2e — %s — %s\n\n", evidenceProviderName, filepath.Base(p.RunDir))
	fmt.Fprintf(&b, "- Date (ISO 8601): %s\n", p.Timestamp)
	fmt.Fprintf(&b, "- Environment: %s\n\n", p.Environment)

	b.WriteString("## Command\n\n")
	b.WriteString("See the FAIL security-scan line on stderr; the original record was removed.\n\n")
	b.WriteString("## Exit status and skips\n\n")
	b.WriteString("- exit code: 1\n- outcome: security-failure\n- abort: security\n\n")
	b.WriteString("## Provenance\n\n")
	b.WriteString("See provenance.json; it is not reproduced here.\n\n")
	b.WriteString("## Verdict table\n\n")
	b.WriteString("Omitted: the original record was removed by the credential scan.\n\n")
	b.WriteString("## Extraction gate\n\n")
	b.WriteString("Omitted: the original record was removed by the credential scan.\n\n")
	b.WriteString("## Recall and compliance\n\n")
	b.WriteString("Omitted: the original record was removed by the credential scan.\n\n")
	b.WriteString("## Floor sweep\n\n")
	b.WriteString("Omitted: the original record was removed by the credential scan.\n\n")
	b.WriteString("## Framing comparison\n\n")
	b.WriteString("Omitted: the original record was removed by the credential scan.\n\n")
	b.WriteString("## Raw output\n\n")
	b.WriteString("stdout.txt and the original record were removed by the credential scan; nothing is reproduced here.\n\n")
	b.WriteString("## Per-query pools\n\n")
	b.WriteString("See pools/; the rows are not reproduced here.\n\n")
	b.WriteString("## Score observations\n\n")
	b.WriteString("See scores.jsonl; the rows are not reproduced here.\n\n")
	b.WriteString("## Temporal measurements\n\n")
	b.WriteString("Omitted: the original record was removed by the credential scan.\n\n")
	b.WriteString("## Findings\n\n")
	b.WriteString("Omitted: the original record was removed by the credential scan.\n\n")
	b.WriteString("## Failed paths\n\n")
	b.WriteString("The original record was removed by the credential scan after a needle hit.\n\n")
	renderSanitization(&b, scan)
	renderInventory(&b, inventory)
	return b.String()
}

func renderCommand(b *strings.Builder, command string) {
	b.WriteString("## Command\n\n")
	if command == "" {
		b.WriteString("Not captured for this run.\n\n")
		return
	}
	fence := fenceFor([]byte(command))
	fmt.Fprintf(b, "%stext\n", fence)
	b.WriteString(command)
	b.WriteString("\n")
	fmt.Fprintf(b, "%s\n\n", fence)
}

func renderExitStatus(b *strings.Builder, summary runSummary, outcome Outcome, exitCode int, stdout []byte) {
	b.WriteString("## Exit status and skips\n\n")
	fmt.Fprintf(b, "- exit code: %d\n", exitCode)
	fmt.Fprintf(b, "- outcome: %s\n", outcome)
	abort := "none"
	if summary.Abort != abortNone {
		abort = string(summary.Abort)
	}
	fmt.Fprintf(b, "- abort: %s\n", abort)
	fmt.Fprintf(b, "- RESULT line: %s\n", resultLine(stdout))
	fmt.Fprintf(b, "- not-applicable verdicts: %d (aggregate only; extraction-missing episodes and per-query emptiness are reported separately below, never folded into this count)\n\n",
		summary.NotApplicable)
}

func resultLine(stdout []byte) string {
	for line := range bytes.SplitSeq(stdout, []byte("\n")) {
		if bytes.HasPrefix(line, []byte("RESULT ")) {
			return string(line)
		}
	}
	return "not captured"
}

func renderProvenance(b *strings.Builder, p provenance) {
	b.WriteString("## Provenance\n\n")
	fmt.Fprintf(b, "- commit: %s\n", p.Commit)
	fmt.Fprintf(b, "- branch: %s\n", p.Branch)
	fmt.Fprintf(b, "- run timestamp: %s\n", p.Timestamp)
	fmt.Fprintf(b, "- run directory: %s\n", p.RunDir)
	fmt.Fprintf(b, "- container image digest: %s\n", p.ContainerDigest)
	fmt.Fprintf(b, "- resolved journal path: %s\n", orNotCaptured(p.JournalPath))
	fmt.Fprintf(b, "- corpus fixture sha256: %s\n", p.CorpusSHA256)
	fmt.Fprintf(b, "- configuration fingerprint: %s\n", p.Config.ConfigFingerprint)
	fmt.Fprintf(b, "- tiers: default=%s small=%s\n", p.Config.TierDefault, p.Config.TierSmall)
	fmt.Fprintf(b, "- extraction mode: %s\n", p.Config.EffectiveExtractionMode)
	for _, tier := range p.Tiers {
		fmt.Fprintf(b, "- tier %s effective: backend=%s model=%s temperature=%g thinking=%s schema=%s\n",
			tier.Tier, tier.BackendName, tier.Model, tier.Temperature, tier.ThinkingMode, schemaFraming(tier.JSONSchema))
	}
	for _, m := range p.Config.Models {
		fmt.Fprintf(b, "- model %s: id=%s endpoint=%s temperature=%g thinking=%s schema=%s\n",
			m.Name, m.ModelID, orNotCaptured(m.EndpointHost), m.Temperature, m.ThinkingMode, m.SchemaFraming)
	}
	for _, e := range p.Config.Embedders {
		fmt.Fprintf(b, "- embedder %s: host=%s model=%s dimensions=%d\n",
			e.Name, orNotCaptured(e.Host), e.Model, e.Dimensions)
	}
	if len(p.Config.Rerankers) == 0 {
		b.WriteString("- reranker: no reranker resolved\n")
	}
	for _, e := range p.Config.Rerankers {
		fmt.Fprintf(b, "- reranker %s: host=%s model=%s protocol=%s\n",
			e.Name, orNotCaptured(e.Host), e.Model, orNotCaptured(e.Protocol))
	}
	fmt.Fprintf(b, "- caps: node_cap=%d facts_cap=%d result_budget=%d episodes_default_limit=%d episodes_max_limit=%d\n",
		p.Config.NodeCap, p.Config.FactsCap, p.Config.ResultBudget,
		p.Config.EpisodesDefaultLimit, p.Config.EpisodesMaxLimit)
	fmt.Fprintf(b, "- floors: node_min_cosine=%s facts_min_cosine=%s reranker_min_score=%s reranker_name=%s vector_dimension=%d\n",
		optionalFloat(p.Config.NodeMinCosine), optionalFloat(p.Config.FactsMinCosine),
		optionalFloat(p.Config.RerankerMinScore), orNone(p.Config.RerankerName), p.Config.VectorDimension)
	for _, o := range p.Config.Overrides {
		fmt.Fprintf(b, "- override %s: %s -> %s\n", o.Field, o.Deployed, o.Effective)
	}
	b.WriteString("\n")
}

// schemaFraming renders the effective schema mode read back from the registry.
func schemaFraming(native bool) string {
	if native {
		return "native-json-schema"
	}
	return "schema-as-prompt"
}

func orNotCaptured(v string) string {
	if v == "" {
		return "not captured"
	}
	return v
}

func orNone(v string) string {
	if v == "" {
		return "none"
	}
	return v
}

func optionalFloat(v *float64) string {
	if v == nil {
		return "unset"
	}
	return strconv.FormatFloat(*v, 'g', -1, 64)
}

func renderVerdictTable(b *strings.Builder, obs []Observation) {
	b.WriteString("## Verdict table\n\n")
	if len(obs) == 0 {
		b.WriteString("No observation was recorded in this run.\n\n")
		return
	}
	b.WriteString("| scenario | tier | verdict | reason |\n")
	b.WriteString("|---|---|---|---|\n")
	for _, o := range obs {
		fmt.Fprintf(b, "| %s | %s | %s | %s |\n",
			mdCell(o.Scenario), mdCell(string(o.Tier)), mdCell(string(o.Verdict)), mdCell(o.Reason))
	}
	b.WriteString("\nMeasured values:\n\n")
	for _, o := range obs {
		if len(o.Values) == 0 {
			continue
		}
		fmt.Fprintf(b, "- %s: %s\n", o.Scenario, renderValues(o.Values))
	}
	b.WriteString("\n")
}

// renderValues renders a Values map in lexicographic key order.
func renderValues(values map[string]string) string {
	keys := make([]string, 0, len(values))
	for k := range values {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, fmt.Sprintf("%s=%s", k, values[k]))
	}
	return strings.Join(parts, " ")
}

// mdCell escapes a table cell: a pipe would split the row and a newline would
// break the table.
func mdCell(s string) string {
	return strings.NewReplacer("|", "\\|", "\n", " ", "\r", " ").Replace(s)
}

func renderExtractionGate(b *strings.Builder, gate []episodeGateRow) {
	b.WriteString("## Extraction gate\n\n")
	if len(gate) == 0 {
		b.WriteString("No episode reached the extraction gate in this run, so the per-episode report is empty. This section is present even when no episode is missing; its absence is never silent.\n\n")
		return
	}
	b.WriteString("| episode | topic | nodes | facts | class |\n")
	b.WriteString("|---|---|---|---|---|\n")
	missing := 0
	for _, row := range gate {
		class := "extracted"
		if row.Missing {
			class = emptyClassExtractionMissing
			missing++
		}
		if row.Truncated {
			class += " (truncated)"
		}
		fmt.Fprintf(b, "| %s | %s | %d | %d | %s |\n",
			mdCell(row.EpisodeUUID), mdCell(row.Topic), row.Nodes, row.Facts, class)
	}
	breaker := "not triggered"
	if missing > extractionMissingBreaker {
		breaker = "triggered: the retrieval round was aborted because its emptiness verdicts could not be attributed"
	}
	fmt.Fprintf(b, "\nBreaker outcome: %d of %d episode(s) are %s, threshold is more than %d; %s.\n\n",
		missing, len(gate), emptyClassExtractionMissing, extractionMissingBreaker, breaker)
}

// renderRecallCompliance renders the two acceptance measurements and the
// manual spot-check placeholder. It renders outcome states; it never
// auto-passes or auto-acts on a miss.
func renderRecallCompliance(b *strings.Builder, report *recallComplianceReport) {
	b.WriteString("## Recall and compliance\n\n")
	if report == nil {
		b.WriteString("No recall or compliance report was computed for this run.\n\n")
		return
	}
	b.WriteString("Both measurements are gate-side acceptance heuristics, not production features. Recall is a count-ratio over corpus-declared expected statement counts; compliance classifies extracted items by script with declared proper-name exemption. Extracted item text is measured in memory and never stored in this record.\n\n")
	renderRecallReport(b, report.Recall)
	renderComplianceReport(b, report.Compliance)
	renderSpotCheck(b, report.SpotCheck)
}

func renderRecallReport(b *strings.Builder, report recallReport) {
	b.WriteString("### Recall\n\n")
	if len(report.Rows) == 0 && len(report.MismatchedUUIDs) == 0 && len(report.UnmatchedFixtureEpisodes) == 0 {
		b.WriteString("recall: NOT-EVALUABLE (no episodes reached the recall join; the bars are evaluated on the English fixture only)\n\n")
		return
	}
	b.WriteString("| episode | topic | stored facts | expected | ratio | state |\n")
	b.WriteString("|---|---|---|---|---|---|\n")
	for _, row := range report.Rows {
		ratio := "-"
		state := "evaluated"
		switch {
		case row.Truncated:
			state = "REJECTED: numerator invalid (truncated storage read)"
		case row.Expected == 0:
			state = "NOT-EVALUABLE: no declared expected statements"
		case row.OverExtracted:
			ratio = fmt.Sprintf("%.4f", row.Ratio)
			state = "evaluated: OVER-EXTRACTED (ratio not capped)"
		default:
			ratio = fmt.Sprintf("%.4f", row.Ratio)
		}
		fmt.Fprintf(b, "| %s | %s | %d | %d | %s | %s |\n",
			mdCell(row.EpisodeUUID), mdCell(row.Topic), row.StoredFacts, row.Expected, ratio, state)
	}
	for _, uuid := range report.MismatchedUUIDs {
		fmt.Fprintf(b, "| %s | - | - | - | - | MISMATCH: extracted UUID has no fixture episode row |\n", mdCell(uuid))
	}
	for _, name := range report.UnmatchedFixtureEpisodes {
		fmt.Fprintf(b, "| - | %s | - | - | - | MISMATCH: fixture episode has no ingested UUID |\n", mdCell(name))
	}
	fmt.Fprintf(b, "\ncovered %d of %d episodes (%d truncated).\n\n", report.Covered, report.TotalEpisodes, report.TruncatedRows)
	if report.Evaluated {
		fmt.Fprintf(b, "- recall aggregate: %d/%d = %.4f; bar %.2f\n", report.StoredFacts, report.Expected, report.Aggregate, recallBar)
	}
	b.WriteString(recallVerdictLine(report))
	b.WriteString("\n\n")
}

func recallVerdictLine(report recallReport) string {
	if !report.Evaluated {
		return "recall: NOT-EVALUABLE (corpus declares no expected statements; the bars are evaluated on the English fixture only)"
	}
	if report.Passed {
		return fmt.Sprintf("recall: PASS (aggregate %.4f >= %.2f bar)", report.Aggregate, recallBar)
	}
	return fmt.Sprintf("recall: BELOW-TARGET (aggregate %.4f < %.2f bar) — acceptance withheld; investigate name-only embeddings (B3) as a hypothesis; the further extraction lever (C3 combined-extraction experiment or prompt tuning) returns to the user with this evidence", report.Aggregate, recallBar)
}

func renderComplianceReport(b *strings.Builder, report complianceReport) {
	b.WriteString("### Compliance\n\n")
	if len(report.Rows) == 0 && len(report.MismatchedUUIDs) == 0 && len(report.UnmatchedFixtureEpisodes) == 0 {
		b.WriteString("compliance: NOT-EVALUABLE (no episodes reached the compliance join; the bars are evaluated on the English fixture only)\n\n")
		return
	}
	b.WriteString("| episode | topic | items | english | ratio | anchors | state |\n")
	b.WriteString("|---|---|---|---|---|---|---|\n")
	for _, row := range report.Rows {
		ratio := "-"
		state := "evaluated"
		switch {
		case row.ZeroItems:
			state = "ZERO-ITEMS: excluded from the pooled sums"
		default:
			ratio = fmt.Sprintf("%.4f", row.Ratio)
			if row.HardFailed {
				state = "evaluated: MISSING DECLARED NAME (hard fail)"
			}
		}
		anchors := "ok"
		if len(row.MissingNames) > 0 {
			anchors = "missing: " + strings.Join(row.MissingNames, ", ")
		}
		fmt.Fprintf(b, "| %s | %s | %d | %d | %s | %s | %s |\n",
			mdCell(row.EpisodeUUID), mdCell(row.Topic), row.Items, row.EnglishItems, ratio, mdCell(anchors), state)
	}
	for _, uuid := range report.MismatchedUUIDs {
		fmt.Fprintf(b, "| %s | - | - | - | - | - | MISMATCH: extracted UUID has no fixture episode row |\n", mdCell(uuid))
	}
	for _, name := range report.UnmatchedFixtureEpisodes {
		fmt.Fprintf(b, "| - | %s | - | - | - | - | MISMATCH: fixture episode has no ingested UUID |\n", mdCell(name))
	}
	b.WriteString("\n")
	switch {
	case report.Evaluated:
		fmt.Fprintf(b, "- compliance pooled: %d/%d = %.4f; bar %.2f\n", report.EnglishItems, report.TotalItems, report.Aggregate, complianceBar)
	case report.TotalItems > 0:
		b.WriteString("- compliance pooled: NOT-EVALUABLE (corpus declares no expected statements)\n")
	default:
		b.WriteString("- compliance pooled: NOT-EVALUABLE (no classified items)\n")
	}
	fmt.Fprintf(b, "- zero-item episodes: %d\n", report.ZeroItemEpisodes)
	b.WriteString(complianceVerdictLine(report))
	b.WriteString("\n\n")
}

func complianceVerdictLine(report complianceReport) string {
	if report.HardFailed {
		return "compliance: BELOW-TARGET — investigate instruction placement/wording (A9)"
	}
	if !report.Evaluated {
		if report.TotalItems > 0 {
			return "compliance: NOT-EVALUABLE (corpus declares no expected statements; the bars are evaluated on the English fixture only)"
		}
		return "compliance: NOT-EVALUABLE (no extracted items to classify; the bars are evaluated on the English fixture only)"
	}
	if report.Passed {
		return fmt.Sprintf("compliance: PASS (pooled %.4f >= %.2f bar; no missing declared names)", report.Aggregate, complianceBar)
	}
	return "compliance: BELOW-TARGET — investigate instruction placement/wording (A9)"
}

func renderSpotCheck(b *strings.Builder, s spotCheckRecord) {
	b.WriteString("### Manual spot-check\n\n")
	if s.Limit != "" {
		b.WriteString(s.Limit)
		b.WriteString("\n\n")
	}
	if len(s.SampledEpisodes) == 0 {
		b.WriteString("No episodes were sampled for the spot-check.\n\n")
		return
	}
	b.WriteString("Sampled episodes:\n\n")
	for _, uuid := range s.SampledEpisodes {
		fmt.Fprintf(b, "- %s\n", uuid)
	}
	if s.Verdict == "" {
		b.WriteString("\n- verdict: <fill in at the live gate: do the RIGHT statements survive on these episodes?>\n\n")
		return
	}
	fmt.Fprintf(b, "\n- verdict: %s\n\n", s.Verdict)
}

const (
	floorSweepProcedure = "Procedure: run the English fixture at 4-5 normalized cosine floors. Each value is one run with a copied configuration passed with --config-path, with only the cosine floor lines changed; the harness wipes and re-ingests the corpus per run. The BM25 floor stays 0, the reranker floor stays 0, and the RRF recipe stays the default. The copies are runtime counterfactuals: never committed, never carrying secrets."
	floorSweepCensored  = "Censored rejects: the cosine floor is applied provider-side, so rejected candidates are never observed. Reject-side score distributions are inferred from differences across swept floors, not observed directly; read the comparison as a bounded estimate."
)

// renderFloorSweep renders the floor-sweep comparison. Every measured row
// prints; a zero denominator is stated in words rather than shown as a ratio.
func renderFloorSweep(b *strings.Builder, report *floorSweepReport) {
	b.WriteString("## Floor sweep\n\n")
	b.WriteString("Scope: retrieval admission calibration only. Extraction recall is the count-ratio in the Recall section above; the two measurements answer different questions.\n\n")
	b.WriteString(floorSweepProcedure)
	b.WriteString("\n\n")
	if report == nil {
		b.WriteString("No normalized cosine floor was recorded for this run, so no floor-sweep comparison was computed. A sweep run sets the floor in a copied configuration passed with --config-path.\n\n")
		return
	}
	if report.Note != "" {
		b.WriteString(report.Note)
		b.WriteString("\n\n")
	}
	if len(report.Floors) == 0 {
		b.WriteString("No sweep rows were measured, so there is no floor comparison.\n\n")
		return
	}

	b.WriteString("| floor | query | returned | relevant returned | relevant set | precision | recall | state |\n")
	b.WriteString("|---|---|---|---|---|---|---|---|\n")
	for _, floor := range report.Floors {
		for _, row := range floor.Rows {
			precision, recall := "-", "-"
			if row.Returned > 0 {
				precision = fmt.Sprintf("%.4f", sweepPrecision(row))
			}
			if row.RelevantSet > 0 {
				recall = fmt.Sprintf("%.4f", sweepRecall(row))
			}
			state := "measured"
			switch {
			case row.Returned == 0:
				state = "no rows returned"
			case row.RelevantSet == 0:
				state = "no stored cluster rows"
			case row.RelevantReturned == 0:
				state = "no relevant rows (unjoinable or wrong-cluster)"
			}
			fmt.Fprintf(b, "| %g | %s | %d | %d | %d | %s | %s | %s |\n",
				row.Floor, mdCell(row.QueryID), row.Returned, row.RelevantReturned, row.RelevantSet, precision, recall, state)
		}
	}

	b.WriteString("\n### Per-floor aggregate\n\n")
	b.WriteString("| floor | runs | returned | relevant returned | relevant set | precision | recall | admitted cosine median (count) |\n")
	b.WriteString("|---|---|---|---|---|---|---|---|\n")
	for _, floor := range report.Floors {
		precision, recall := "-", "-"
		if floor.PrecisionDecidable {
			precision = fmt.Sprintf("%.4f", floor.Precision)
		}
		if floor.RecallDecidable {
			recall = fmt.Sprintf("%.4f", floor.Recall)
		}
		median := "-"
		if floor.Scores.Count > 0 {
			median = fmt.Sprintf("%.4f (n=%d)", floor.Scores.Median, floor.Scores.Count)
		}
		fmt.Fprintf(b, "| %g | %d | %d | %d | %d | %s | %s | %s |\n",
			floor.Floor, floor.Runs, floor.Returned, floor.RelevantReturned, floor.RelevantSet, precision, recall, median)
	}
	b.WriteString("\n")
	for _, floor := range report.Floors {
		if floor.TruncatedEpisodes > 0 {
			fmt.Fprintf(b, "- floor %g: stored inventory truncated for %d episode(s); those cluster counts are flagged, not trusted\n",
				floor.Floor, floor.TruncatedEpisodes)
		}
		if floor.UnjoinedPools > 0 {
			fmt.Fprintf(b, "- floor %g: %d pool(s) could not be joined to the expected clusters; their rows are absent from these counts\n",
				floor.Floor, floor.UnjoinedPools)
		}
		if floor.Scores.Count > 0 {
			fmt.Fprintf(b, "- floor %g: admitted cosine scores min %.4f, median %.4f, max %.4f (n=%d)\n",
				floor.Floor, floor.Scores.Min, floor.Scores.Median, floor.Scores.Max, floor.Scores.Count)
		}
	}
	fmt.Fprintf(b, "- sibling runs: %d admitted; %d sibling run(s) ignored (different corpus fixture or the same recorded floor)\n",
		report.AdmittedSiblings, report.IgnoredSiblings)
	if report.AdmittedSiblingsWithoutRows > 0 {
		fmt.Fprintf(b, "- %d admitted sibling run(s) carried no readable floor rows; their floors appear with zero measured rows\n",
			report.AdmittedSiblingsWithoutRows)
	}
	if report.Chosen.Chosen {
		fmt.Fprintf(b, "- chosen floor: %g — recall %.4f, precision %.4f\n",
			report.Chosen.Floor, report.Chosen.Recall, report.Chosen.Precision)
		if report.Chosen.AlternativeSet {
			fmt.Fprintf(b, "- precision delta versus the highest-precision alternative floor %g (precision %.4f): %+.4f\n",
				report.Chosen.AlternativeFloor, report.Chosen.AlternativePrecision, report.Chosen.PrecisionDelta)
		}
		fmt.Fprintf(b, "- rationale: %s\n", report.Chosen.Rationale)
	} else {
		fmt.Fprintf(b, "- chosen floor: none — %s\n", report.Chosen.Rationale)
	}
	b.WriteString("- configuration: no default changed by this record; a chosen policy is evidence for a separate user-authorized change\n\n")
	b.WriteString(floorSweepCensored)
	b.WriteString("\n\n")
}

const framingBelowTargetLine = "framing comparison: BELOW-TARGET — acceptance withheld (EC-13). Investigate name-only embeddings (B3) as a hypothesis: read the semantic-match-in-summary fixture outcomes and BM25-rescue evidence from these runs. The further extraction lever — C3 combined-extraction experiment or prompt-effectiveness tuning — returns to the user with this measurement evidence. No lever is auto-selected."

// renderFramingComparison renders the before/after evidence and the stop-rule
// state. The verdict reads the native aggregate only; a missing pair renders
// not-evaluable and never a one-sided pass.
func renderFramingComparison(b *strings.Builder, report *framingComparisonReport) {
	b.WriteString("## Framing comparison\n\n")
	b.WriteString("Scope: the D3-first before/after evidence. Recall is measured under both framings on the same corpus, each side joined to its run's extraction gate. The stop rule is evaluated on the native framing aggregate (the intervention under test); schema-as-prompt is the baseline. A comparison PASS does not bypass the recall and compliance bars above: those gates must also pass for acceptance.\n\n")
	if report == nil {
		b.WriteString("No framing comparison was computed for this run: no default-tier framing provenance was recorded.\n\n")
		return
	}
	if report.NotEvaluable != "" {
		fmt.Fprintf(b, "comparison not evaluable: %s\n\n", report.NotEvaluable)
		if len(report.Rejected) > 0 {
			b.WriteString("Rejected candidate runs:\n\n")
			for _, reason := range report.Rejected {
				fmt.Fprintf(b, "- %s\n", reason)
			}
			b.WriteString("\n")
		}
		return
	}
	if report.Comparison == nil {
		b.WriteString("comparison not evaluable: the comparison state is absent\n\n")
		return
	}

	renderFramingRecall(b, report.Comparison.Native, report.NativeRun, "native")
	renderFramingRecall(b, report.Comparison.Prompt, report.PromptRun, "prompt")
	if len(report.JoinMismatches) > 0 {
		b.WriteString("Gate-count join mismatches (the gate count is used where a gate row exists):\n\n")
		for _, mismatch := range report.JoinMismatches {
			fmt.Fprintf(b, "- %s\n", mismatch)
		}
		b.WriteString("\n")
	}
	if len(report.Comparison.EpisodeMismatch) > 0 {
		b.WriteString("Flagged: episodes present under one framing only (not dropped):\n\n")
		for _, uuid := range report.Comparison.EpisodeMismatch {
			fmt.Fprintf(b, "- %s\n", uuid)
		}
		b.WriteString("\n")
	}
	switch {
	case report.Delta != nil:
		fmt.Fprintf(b, "- delta (native - prompt): %+.4f\n\n", *report.Delta)
	case !report.PromptEvaluated:
		b.WriteString("- delta (native - prompt): not evaluable (the prompt baseline has no decidable aggregate)\n\n")
	}
	if report.Comparison.BelowTarget {
		b.WriteString(framingBelowTargetLine)
		b.WriteString("\n\n")
		return
	}
	if report.PromptEvaluated {
		fmt.Fprintf(b, "framing comparison: PASS — native aggregate %.4f vs prompt baseline %.4f\n\n",
			report.Comparison.Native.Aggregate, report.Comparison.Prompt.Aggregate)
		return
	}
	fmt.Fprintf(b, "framing comparison: PASS — native aggregate %.4f; the prompt baseline is not evaluable\n\n",
		report.Comparison.Native.Aggregate)
}

// renderFramingRecall renders one framing's per-episode rows and aggregate.
func renderFramingRecall(b *strings.Builder, side framingRecall, runDir, role string) {
	fmt.Fprintf(b, "### %s (%s framing; run %s)\n\n", side.Framing, role, runDir)
	if len(side.Rows) == 0 {
		b.WriteString("No episode reached the recall join for this framing.\n\n")
		return
	}
	b.WriteString("| episode | topic | stored facts | expected | ratio | state |\n")
	b.WriteString("|---|---|---|---|---|---|\n")
	for _, row := range side.Rows {
		ratio := "-"
		state := "evaluated"
		switch {
		case row.Truncated:
			state = "REJECTED: numerator invalid (truncated storage read)"
		case row.Expected == 0:
			state = "NOT-EVALUABLE: no declared expected statements"
		case row.OverExtracted:
			ratio = fmt.Sprintf("%.4f", row.Ratio)
			state = "evaluated: OVER-EXTRACTED (ratio not capped)"
		default:
			ratio = fmt.Sprintf("%.4f", row.Ratio)
		}
		fmt.Fprintf(b, "| %s | %s | %d | %d | %s | %s |\n",
			mdCell(row.EpisodeUUID), mdCell(row.Topic), row.StoredFacts, row.Expected, ratio, state)
	}
	if aggregate, ok := framingAggregate(side.Rows); ok {
		fmt.Fprintf(b, "\n- %s aggregate: %.4f\n\n", side.Framing, aggregate)
		return
	}
	fmt.Fprintf(b, "\n- %s aggregate: NOT-EVALUABLE (no valid expected-count denominator)\n\n", side.Framing)
}

func renderRawOutput(b *strings.Builder, stdout []byte) {
	b.WriteString("## Raw output\n\n")
	if stdout == nil {
		b.WriteString("stdout.txt was removed by the credential scan; its content is not reproduced here.\n\n")
		return
	}
	fence := fenceFor(stdout)
	fmt.Fprintf(b, "%stext\n", fence)
	b.Write(stdout)
	if len(stdout) > 0 && stdout[len(stdout)-1] != '\n' {
		b.WriteString("\n")
	}
	fmt.Fprintf(b, "%s\n\n", fence)
}

// fenceFor picks a backtick fence longer than any run inside the content, so a
// captured line that itself contains a fence cannot break the block.
func fenceFor(content []byte) string {
	longest, run := 0, 0
	for _, c := range content {
		if c == '`' {
			run++
			if run > longest {
				longest = run
			}
			continue
		}
		run = 0
	}
	return strings.Repeat("`", max(3, longest+1))
}

func renderPerQueryPools(b *strings.Builder, emptyClasses []queryEmptyClass) {
	b.WriteString("## Per-query pools\n\n")
	fmt.Fprintf(b, "Every retained pool is in %s/ as <query-id>-nodes.json and <query-id>-facts.json, each a JSON object mapping row UUID to the verbatim row from the envelope, so every cluster verdict is re-derivable from the record.\n\n", poolsDirName)
	if len(emptyClasses) == 0 {
		b.WriteString("No query recorded a per-query emptiness class in this run.\n\n")
		return
	}
	b.WriteString("| query | pool | empty_class |\n")
	b.WriteString("|---|---|---|\n")
	for _, row := range emptyClasses {
		fmt.Fprintf(b, "| %s | %s | %s |\n", mdCell(row.QueryID), mdCell(row.Pool), mdCell(row.Class))
	}
	b.WriteString("\nThese classes are reported separately here and in the extraction gate record; they are NOT absorbed into the aggregate not_applicable count.\n\n")
}

func renderScoreObservations(b *strings.Builder) {
	b.WriteString("## Score observations\n\n")
	fmt.Fprintf(b, "Every captured pre-fusion channel measurement is in %s, one JSON object per row: tool, group, method, count, min, max, cosine_converted, has_threshold. The extrema are recorded per channel at capture time rather than re-aggregated here.\n\n", scoresArtifactName)
	fmt.Fprintf(b, "Every captured per-candidate measurement is in %s, one JSON object per candidate: query, tool, seq, leg, uuid, score, cosine_raw, admitted. The query and tool fields join a line to its pool, and seq joins it to %s/<seq>-<tool>.json. cosine_raw appears on cosine legs only; no content fields exist.\n\n", candidatesArtifactName, envelopesDirName)
}

// renderTemporalMeasurements renders the dated-corpus measurement section. It
// states the proxy label and the recorded limitation beside the counts, so a
// reader cannot mistake a window count for raw match volume.
func renderTemporalMeasurements(b *strings.Builder, m *temporalMeasurements) {
	b.WriteString("## Temporal measurements\n\n")
	b.WriteString("Scope: operational measurements recorded on the dated corpus. They are measurements, not completeness evidence: a search result is a ranked sample, so an empty or partial result never proves that no matching fact exists.\n\n")
	fmt.Fprintf(b, "- precondition: %s\n", m.Precondition)
	c := m.ConfigCopy
	fmt.Fprintf(b, "- deployed configuration: %s (sha256 %s)\n", c.DeployedPath, orNotCaptured(c.DeployedFingerprint))
	fmt.Fprintf(b, "- loaded configuration: %s (sha256 %s)\n", c.LoadedPath, orNotCaptured(c.LoadedFingerprint))
	if c.FieldChange != "" {
		fmt.Fprintf(b, "- differing configuration: %s\n", c.FieldChange)
	}
	if c.PostLoadChange {
		b.WriteString("- post-load change: the runtime copy was edited after it was loaded; see the configuration note\n")
	}
	if len(m.PriorAttempts) == 0 {
		b.WriteString("- prior attempts in this evidence root: none\n")
	} else {
		described := make([]string, 0, len(m.PriorAttempts))
		for _, attempt := range m.PriorAttempts {
			described = append(described, fmt.Sprintf("%s (%s)", attempt.Name, attempt.Outcome))
		}
		fmt.Fprintf(b, "- prior attempts preserved: %s\n", strings.Join(described, ", "))
	}
	b.WriteString("- listing contracts: ")
	b.WriteString(m.ListingContracts)
	b.WriteString("\n")
	b.WriteString("- held fixed: ")
	b.WriteString(c.HeldFixed)
	b.WriteString("\n")
	if c.Note != "" {
		fmt.Fprintf(b, "- configuration note: %s\n", c.Note)
	}
	b.WriteString("- the configuration file was opened read-only; the deployed file was never written\n\n")

	b.WriteString("### Lexical match volume\n\n")
	fmt.Fprintf(b, "Recorded label: %s. This label appears verbatim in results.json under temporal_measurements.\n\n", m.LexicalLabel)
	if len(m.Lexical) == 0 {
		b.WriteString("No temporal search call produced a lexical channel measurement in this run.\n\n")
	} else {
		b.WriteString("| query | temporal parameters | method | provider-window lexical count (proxy) |\n")
		b.WriteString("|---|---|---|---|\n")
		for _, row := range m.Lexical {
			fmt.Fprintf(b, "| %s | %s | %s | %d |\n",
				mdCell(row.QueryID), mdCell(row.Parameters), mdCell(row.Method), row.ProviderWindow)
		}
		b.WriteString("\n")
	}
	b.WriteString(m.LexicalLimitation)
	b.WriteString("\n\n")

	b.WriteString("### Overflow behavior\n\n")
	fmt.Fprintf(b, "- temporal search calls observed: %d\n", m.Overflow.CallsObserved)
	fmt.Fprintf(b, "- Memgraph lexical overflow occurrences: %d\n", m.Overflow.Occurrences)
	for _, row := range m.Overflow.Rows {
		fmt.Fprintf(b, "  - query %s, tool %s, stage %s\n",
			mdCell(row.QueryID), mdCell(row.Tool), mdCell(row.Stage))
	}
	b.WriteString("\n")
	b.WriteString(m.Overflow.Note)
	b.WriteString("\n\n")

	b.WriteString("### Extraction coverage\n\n")
	if !m.Extraction.Evaluated {
		fmt.Fprintf(b, "dated-edge ratio: NOT-EVALUATED (episodes matched %d of %d; no edge was read)\n\n",
			m.Extraction.EpisodesMatched, m.Extraction.EpisodesExpected)
	} else {
		fmt.Fprintf(b, "- dated edges / total edges: %d / %d = %.4f\n",
			m.Extraction.DatedEdges, m.Extraction.TotalEdges, m.Extraction.Ratio)
		fmt.Fprintf(b, "- episodes matched: %d of %d\n\n",
			m.Extraction.EpisodesMatched, m.Extraction.EpisodesExpected)
	}
	b.WriteString(m.Extraction.Note)
	b.WriteString("\n\n")
}

func renderFindings(b *strings.Builder, obs []Observation) {
	b.WriteString("## Findings\n\n")
	flagged := 0
	for _, o := range obs {
		if o.Verdict != VerdictFlagged {
			continue
		}
		flagged++
		fmt.Fprintf(b, "- FLAG %s (%s): %s\n", o.Scenario, o.Tier, o.Reason)
		if len(o.Values) > 0 {
			fmt.Fprintf(b, "  - measured: %s\n", renderValues(o.Values))
		}
	}
	if flagged == 0 {
		b.WriteString("No finding: no observation was flagged in this run.\n")
	}
	b.WriteString("\n")
}

func renderFailedPaths(b *strings.Builder) {
	b.WriteString("## Failed paths\n\n")
	b.WriteString("none — no command was tried and abandoned in this run.\n\n")
}

func renderSanitization(b *strings.Builder, scan scanOutcome) {
	b.WriteString("## Sanitization\n\n")
	labels := "none"
	if len(scan.NeedleLabels) > 0 {
		labels = strings.Join(scan.NeedleLabels, ", ")
	}
	fmt.Fprintf(b, "- needle classes checked: %d (%s)\n", len(scan.NeedleLabels), labels)
	fmt.Fprintf(b, "- needles checked (non-empty): %d\n", scan.NeedlesChecked)
	fmt.Fprintf(b, "- empty-valued needles skipped: %d\n", scan.EmptySkipped)
	fmt.Fprintf(b, "- short-valued needles skipped (under %d characters): %d\n", minNeedleLength, scan.ShortSkipped)
	fmt.Fprintf(b, "- artifacts scanned: %d\n", len(scan.ArtifactsScanned))
	for _, artifact := range scan.ArtifactsScanned {
		fmt.Fprintf(b, "  - %s\n", artifact)
	}
	fmt.Fprintf(b, "- stdout scanned: %s\n", yesNo(scan.StdoutScanned))
	if len(scan.Hits) == 0 {
		b.WriteString("- hits: none\n")
	} else {
		fmt.Fprintf(b, "- hits: %d\n", len(scan.Hits))
		for _, hit := range scan.Hits {
			fmt.Fprintf(b, "  - %s — needle class %s — %s\n", hit.Artifact, hit.NeedleLabel, hit.Remediation)
		}
	}
	if scan.QuarantineDir != "" {
		fmt.Fprintf(b, "- quarantine directory: %s\n", scan.QuarantineDir)
	}
	configStatement := "not asserted for this run"
	if scan.ConfigReadOnly {
		configStatement = configReadOnlyStatement
	}
	fmt.Fprintf(b, "- SEC-2: %s\n", configStatement)
	fmt.Fprintf(b, "- terminal echo limit: %s\n\n", terminalEchoLimit)
}

func yesNo(v bool) string {
	if v {
		return "yes"
	}
	return "no"
}

func renderInventory(b *strings.Builder, inventory []artifactEntry) {
	b.WriteString("## Artifact inventory\n\n")
	if len(inventory) == 0 {
		b.WriteString("No artifact was written before this record.\n\n")
		return
	}
	b.WriteString("| artifact | bytes |\n")
	b.WriteString("|---|---|\n")
	for _, entry := range inventory {
		fmt.Fprintf(b, "| %s | %d |\n", mdCell(entry.Path), entry.Size)
	}
	fmt.Fprintf(b, "\n- %s — this record (not listed above: an artifact's size cannot include the table that names it)\n\n", evidenceRecordName)
}
