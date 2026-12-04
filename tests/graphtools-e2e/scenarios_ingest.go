// Ingestion scenarios (TASK-010): six add_memory submissions in fixture
// order, the enumeration drain with its positive-presence precondition and
// immediate failure-state exit, scheduler quiescence under the 60s in-flight
// grace, the per-episode extraction gate with its circuit breaker, and the
// episode listing check.
//
// [TASK-009] envelopeRecord, envelopeSink, callTool, classifyToolError, and
// observeSeamError live in scenarios_contract.go (E26); run.envelopeLog is
// already initialized. This file CONSUMES them — never redefine. The drain
// poll is the spec-sanctioned exception: it reads the journal directly, not
// through a tool, so it captures no envelope.
package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/neo4j/neo4j-go-driver/v5/neo4j"
)

// Declared deadlines (FR-5). The poll interval is glue-declared: 2s matches
// the overridden retry base and keeps a 65m round under ~2000 cheap scans.
// stopWaitGrace is the IN-FLIGHT wait grace, distinct from the 30s config
// drain grace that Service.Close uses in teardown — two waits, not one value.
const (
	drainRoundDeadline = 65 * time.Minute
	drainPollInterval  = 2 * time.Second
	stopWaitGrace      = 60 * time.Second

	// extractionMissingBreaker: MORE THAN this many of six missing aborts
	// the retrieval round (FR-9). Exactly two does not abort.
	extractionMissingBreaker = 2
)

// drainTerminalAbsent is the drain's own terminal token: the UUID is no
// longer enumerated, which is the drain's ONLY success terminal.
const drainTerminalAbsent = "absent"

// bikeTopic names the fixture episode whose fact text the chain-wear
// content answer is evaluated against (queries 5/11 exemption, TASK-013).
const bikeTopic = "bike"

// journalEnumerator is the narrow drain seam, mirrored exactly from
// memory.JournalStore.ForEachChatJournalRow (journal.go:33).
// *bboltstor.Repository satisfies it structurally; the offline fake
// implements one method instead of the twelve-method JournalStore.
type journalEnumerator interface {
	ForEachChatJournalRow(chatID int64, visit func(key string, raw []byte) error) error
}

// episodeRef is one accepted episode: the cluster oracle's entry.
type episodeRef struct {
	Topic      string
	Lang       string
	Name       string
	AcceptedAt time.Time
}

// extractionCounts is the gate's per-episode record. Counts only — the
// chain-wear content answer lives on ingestionState, not here.
type extractionCounts struct {
	Nodes     int
	Facts     int
	Missing   bool
	Truncated bool
}

// ingestionState is the write path's shared output. TASK-011 reads episodes
// and order; TASK-013 reads episodes (cluster oracle), extraction (emptiness
// disambiguation), and bikeChainWearPresent (queries 5/11 exemption).
type ingestionState struct {
	episodes   map[string]episodeRef // uuid -> ref
	order      []string              // uuids in fixture order
	extraction map[string]extractionCounts
	// items is the per-episode compliance item population: entity names,
	// summaries, edge fact texts, and attribute values. It is consumed in
	// memory by the compliance heuristic and never serialized.
	items                map[string][]string
	bikeChainWearPresent bool
	drain                []episodeDrainRecord
}

// episodeDrainRecord is one episode's observed drain outcome. Durations are
// observations at poll granularity; LastErrorKind is recorded, never matched.
type episodeDrainRecord struct {
	UUID            string
	Topic           string
	TerminalState   string // "absent", a journal state, or the last state at deadline
	LastErrorKind   string
	AttemptCount    int
	JobDurationMS   int64 // sum of observed in-flight spans
	TotalDurationMS int64 // acceptance -> terminal observation
	TimedOut        bool  // any observed span >= jobTimeout - pollInterval (poll-granularity tolerance)
}

// drainOptions carries the declared timing plus injectable clock halves so
// drain_test.go runs offline and fast. Production passes time.Now and a
// real timer pause; nil selects those defaults.
type drainOptions struct {
	deadline     time.Duration
	pollInterval time.Duration
	jobTimeout   time.Duration
	now          func() time.Time
	pause        func(ctx context.Context, d time.Duration) error
}

type drainResult struct {
	records []episodeDrainRecord
}

// drainTracker is one submitted UUID's running observation state across
// polls. Span fields track the current contiguous (in-flight, attempt) run:
// a span opens at the first poll observing it and closes when the state or
// attempt changes or the UUID disappears; its length is spanLast-spanStart.
type drainTracker struct {
	rec         episodeDrainRecord
	lastState   string
	lastSeen    time.Time // poll time of the last snapshot containing the UUID
	firstAbsent time.Time // poll time of the first snapshot without it
	spanOpen    bool
	spanAttempt int
	spanStart   time.Time
	spanLast    time.Time
}

// closeSpan closes the open in-flight span, adding its observed length to
// the job duration and classifying a ceiling hit against the tolerance.
func (tr *drainTracker) closeSpan(tolerance time.Duration) {
	if !tr.spanOpen {
		return
	}
	span := tr.spanLast.Sub(tr.spanStart)
	tr.rec.JobDurationMS += span.Milliseconds()
	if span >= tolerance {
		tr.rec.TimedOut = true
	}
	tr.spanOpen = false
}

// drainPause is the production pause half: one real timer, aborted by
// context cancellation.
func drainPause(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// drainJournal polls the chat's journal until no submitted UUID remains.
// Completion is absence AFTER positive presence; a failed or quarantined
// row exits immediately carrying its state; the round deadline carries the
// last observed states. It never matches error text to decide completion:
// state decisions use the bboltstor constants, and LastErrorKind is carried
// as evidence only.
func drainJournal(ctx context.Context, store journalEnumerator, chatID int64, submitted map[string]episodeRef, opts drainOptions) (drainResult, error) {
	if opts.now == nil {
		opts.now = time.Now
	}
	if opts.pause == nil {
		opts.pause = drainPause
	}
	// The one-poll tolerance compensates for the observed span being a
	// lower bound at poll granularity; the recorded duration stays the
	// authoritative evidence.
	tolerance := opts.jobTimeout - opts.pollInterval
	trackers := make(map[string]*drainTracker, len(submitted))
	for uuid, ref := range submitted {
		trackers[uuid] = &drainTracker{rec: episodeDrainRecord{UUID: uuid, Topic: ref.Topic}}
	}
	deadlineAt := opts.now().Add(opts.deadline)
	firstPoll := true

	// finalize closes every open span and fixes each record's terminal
	// state: the row's current state when still enumerated, "absent" with
	// the first-absent poll time otherwise. Records are UUID-sorted so the
	// output never depends on visit or map order.
	finalize := func(snapshot map[string]bboltstor.JournalRow) []episodeDrainRecord {
		records := make([]episodeDrainRecord, 0, len(trackers))
		for uuid, tr := range trackers {
			tr.closeSpan(tolerance)
			if row, ok := snapshot[uuid]; ok {
				tr.rec.TerminalState = row.State
				tr.rec.TotalDurationMS = tr.lastSeen.Sub(submitted[uuid].AcceptedAt).Milliseconds()
			} else {
				tr.rec.TerminalState = drainTerminalAbsent
				tr.rec.TotalDurationMS = tr.firstAbsent.Sub(submitted[uuid].AcceptedAt).Milliseconds()
			}
			records = append(records, tr.rec)
		}
		slices.SortFunc(records, func(a, b episodeDrainRecord) int { return cmp.Compare(a.UUID, b.UUID) })
		return records
	}

	for {
		pollNow := opts.now()
		snapshot := make(map[string]bboltstor.JournalRow, len(trackers))
		visits := 0
		err := store.ForEachChatJournalRow(chatID, func(key string, raw []byte) error {
			visits++
			rawCopy := bytes.Clone(raw) // mmap reuse: copy before retaining
			row, decErr := bboltstor.DecodeJournalRow(key, rawCopy)
			if decErr != nil {
				return decErr // aborts the scan, propagated
			}
			if _, ok := submitted[row.UUID]; ok {
				snapshot[row.UUID] = row
			}
			return nil
		})
		if err != nil {
			var corrupt *bboltstor.CorruptJournalRowError
			var unknown *bboltstor.UnknownJournalRowVersionError
			switch {
			case errors.As(err, &corrupt), errors.As(err, &unknown):
				return drainResult{}, fmt.Errorf(
					"journal enumeration of chat %d hit a row that does not decode: %w; a corrupt row can never reach absence — inspect the journal database and reconcile the row manually, then rerun",
					chatID, err)
			default:
				return drainResult{}, fmt.Errorf(
					"journal enumeration of chat %d failed: %w; the drain cannot observe completion without reading the journal, check the journal repository and rerun",
					chatID, err)
			}
		}

		if firstPoll && len(snapshot) == 0 {
			if visits == 0 {
				return drainResult{}, fmt.Errorf(
					"drain harness error: the first journal enumeration of chat %d visited zero rows; acceptance already created the chat's journal bucket, so an empty first scan means the poll is not reading the chat the acceptance wrote — verify the enumeration reads chat %d and that the chat bucket name is the exact decimal ID %s, then rerun",
					chatID, chatID, groupKey(chatID))
			}
			return drainResult{}, fmt.Errorf(
				"drain harness error: the first journal enumeration of chat %d visited %d row(s) but none carried a submitted episode UUID; the poll is reading a different chat than the acceptance wrote — verify the enumeration reads chat %d and that the chat bucket name is the exact decimal ID %s, then rerun",
				chatID, visits, chatID, groupKey(chatID))
		}
		firstPoll = false

		for uuid, row := range snapshot {
			tr := trackers[uuid]
			if row.State == bboltstor.JournalStateInFlight {
				if tr.spanOpen && tr.spanAttempt != row.AttemptCount {
					tr.closeSpan(tolerance)
				}
				if !tr.spanOpen {
					tr.spanOpen = true
					tr.spanAttempt = row.AttemptCount
					tr.spanStart = pollNow
				}
				tr.spanLast = pollNow
			} else if tr.spanOpen {
				tr.closeSpan(tolerance)
			}
			tr.lastState = row.State
			tr.lastSeen = pollNow
			tr.rec.AttemptCount = row.AttemptCount
			tr.rec.LastErrorKind = row.LastErrorKind
		}
		for uuid, tr := range trackers {
			if _, ok := snapshot[uuid]; !ok {
				tr.closeSpan(tolerance)
				if tr.firstAbsent.IsZero() {
					tr.firstAbsent = pollNow
				}
			}
		}

		for uuid, row := range snapshot {
			if row.State != bboltstor.JournalStateFailed && row.State != bboltstor.JournalStateNeedsReconciliation {
				continue
			}
			records := finalize(snapshot)
			var failRec episodeDrainRecord
			for _, rec := range records {
				if rec.UUID == uuid {
					failRec = rec
				}
			}
			ref := submitted[uuid]
			if row.State == bboltstor.JournalStateNeedsReconciliation {
				return drainResult{records: records}, fmt.Errorf(
					"episode %s (topic %q) ended the journal drain in state %s (last_error_kind %q, attempts %d, job_duration_ms %d, total_duration_ms %d); the quarantined row is retained and blocks the chat, so the remaining episodes can never dispatch and the round cannot complete — inspect the journal row and the model or dependency it names, then rerun",
					uuid, ref.Topic, row.State, row.LastErrorKind, row.AttemptCount, failRec.JobDurationMS, failRec.TotalDurationMS)
			}
			return drainResult{records: records}, fmt.Errorf(
				"episode %s (topic %q) ended the journal drain in state %s (last_error_kind %q, attempts %d, job_duration_ms %d, total_duration_ms %d); the failed row is retained, so its UUID can never disappear and the round cannot complete — inspect the journal row and the model or dependency it names, then rerun",
				uuid, ref.Topic, row.State, row.LastErrorKind, row.AttemptCount, failRec.JobDurationMS, failRec.TotalDurationMS)
		}

		if len(snapshot) == 0 {
			return drainResult{records: finalize(snapshot)}, nil
		}

		if !opts.now().Before(deadlineAt) {
			remaining := make([]string, 0, len(trackers))
			for uuid, tr := range trackers {
				remaining = append(remaining, fmt.Sprintf("%s=%s", uuid, tr.lastState))
			}
			slices.Sort(remaining)
			return drainResult{records: finalize(snapshot)}, fmt.Errorf(
				"the journal drain of chat %d did not reach absence within the %s round deadline; remaining episodes: %s; the deadline bounds all six sequential episodes, not one — inspect the scheduler state and the engine, then rerun only after diagnosing the stall",
				chatID, opts.deadline, strings.Join(remaining, ","))
		}

		if err := opts.pause(ctx, opts.pollInterval); err != nil {
			return drainResult{}, fmt.Errorf(
				"the journal drain of chat %d was cancelled while polling: %w; check the run's cancellation cause and rerun",
				chatID, err)
		}
	}
}

// stopAndWaitInFlight quiesces the scheduler after the drain. StopScheduling
// is permanent and taken only here; WaitIdle is unbounded, so the command
// supplies the 60s grace itself. This grace is NOT the 30s config drain
// grace used by Service.Close in teardown. On expiry the abandoned goroutine
// is harmless in a one-run process: teardown's Close drains independently.
func stopAndWaitInFlight(ctx context.Context, svc *memory.Service, grace time.Duration) error {
	svc.StopScheduling() // synchronous: blocks until the dispatcher exits
	done := make(chan struct{})
	go func() {
		svc.WaitIdle()
		close(done)
	}()
	timer := time.NewTimer(grace)
	defer timer.Stop()
	select {
	case <-done:
		return nil
	case <-timer.C:
		return fmt.Errorf(
			"the in-flight wait after StopScheduling exceeded the %s grace; a job outlived the grace — inspect the engine and the job ceiling (graph_memory.journal.job_timeout), then rerun",
			grace)
	case <-ctx.Done():
		return fmt.Errorf(
			"the in-flight wait after StopScheduling was cancelled: %w; the run is shutting down, check the cancellation cause",
			ctx.Err())
	}
}

// extractionGateDecision is the pure breaker decision, unit-tested offline.
// counts carries one entry per submitted episode.
func extractionGateDecision(counts []extractionCounts) (missing int, abort bool) {
	for _, c := range counts {
		if c.Missing {
			missing++
		}
	}
	return missing, missing > extractionMissingBreaker
}

// Minimal decode shapes for the assertions. The full envelopes are saved
// verbatim by TASK-017; these carry only the fields the gate reads.
type addMemoryAcceptance struct {
	Accepted bool   `json:"accepted"`
	UUID     string `json:"uuid"`
	Note     string `json:"note"`
}

type episodeEntitiesView struct {
	RequestedEpisodes int `json:"requested_episodes"`
	Nodes             []struct {
		UUID    string `json:"uuid"`
		Name    string `json:"name"`
		Summary string `json:"summary"`
	} `json:"nodes"`
	Edges []struct {
		UUID string `json:"uuid"`
		Text string `json:"text"`
	} `json:"edges"`
	Truncated bool `json:"truncated"`
}

// episodeListingRow is one decoded get_episodes result.
type episodeListingRow struct {
	UUID      string `json:"uuid"`
	Name      string `json:"name"`
	CreatedAt string `json:"created_at"`
	Content   string `json:"content"`
}

type episodesView struct {
	Results   []episodeListingRow `json:"results"`
	Truncated bool                `json:"truncated"`
}

// noSubmittedEpisodesError is the shared actionable guard for the scenarios
// that consume the ingestion state: a --scenarios filter that excluded
// ingest-submit leaves it nil, and a nil-deref would misreport that as a
// harness panic.
func noSubmittedEpisodesError(scenario string) error {
	return fmt.Errorf(
		"%s: no submitted episode UUIDs are on the run state; inspect the ingest-submit scenario outcome (a --scenarios filter may have excluded it) and rerun with ingestion included",
		scenario)
}

// skipSecondaryChatIngestion reports whether this run must skip the ingestion
// phase, and when it must, records the skip for the named scenario and returns
// the append result. The contract-tier liveness demonstration requires an
// UNPOPULATED group, so under --chat secondary nothing may be submitted; the
// scenarios then record a contract-tier not-applicable instead of failing on an
// empty ingestion state. The observation goes through the frozen addObservation
// seam, the only append path.
func skipSecondaryChatIngestion(r *run, scenario string) (bool, error) {
	if r.opts.ChatSelection != "secondary" {
		return false, nil
	}
	return true, r.addObservation(Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictNotApplicable,
		Reason:   "ingestion skipped: chat selection is secondary, the contract demonstration requires an unpopulated group",
	})
}

// addMemoryArgs builds the add_memory argument object for one fixture episode.
// The reference_time key is omitted when the fixture supplies no value, so an
// undated corpus sends exactly the two-key object it always has.
func addMemoryArgs(e episode) string {
	if e.ReferenceTime == "" {
		return fmt.Sprintf(`{"name":%q,"text":%q}`, e.Name, e.Body)
	}
	return fmt.Sprintf(
		`{"name":%q,"text":%q,"reference_time":%q}`,
		e.Name, e.Body, e.ReferenceTime,
	)
}

// runIngestSubmit submits the six episodes in fixture order under the
// primary chat and records the episode map. A missing or malformed UUID is
// a contract failure; the round cannot proceed without its oracle.
func runIngestSubmit(ctx context.Context, r *run) error {
	const scenario = "ingest-submit"
	if skip, err := skipSecondaryChatIngestion(r, scenario); skip {
		return err
	}
	sctx := scopeContext(ctx, r.fixture.RunChats.Primary)
	r.ingest = &ingestionState{
		episodes:   make(map[string]episodeRef, len(r.fixture.Episodes)),
		extraction: make(map[string]extractionCounts, len(r.fixture.Episodes)),
		items:      make(map[string][]string, len(r.fixture.Episodes)),
	}
	for _, e := range r.fixture.Episodes {
		args := addMemoryArgs(e)
		out, err := callTool(sctx, r, graphtools.ToolNameAddMemory, args)
		if err != nil {
			if classifyToolError(err) == "seam" {
				observeSeamError(r, scenario, graphtools.ToolNameAddMemory, err)
			}
			return fmt.Errorf(
				"ingest-submit: add_memory failed for the %q episode: %v; the round cannot proceed without its episode map, inspect the failure and rerun",
				e.Topic, err)
		}
		var acc addMemoryAcceptance
		if derr := json.Unmarshal([]byte(out), &acc); derr != nil {
			return fmt.Errorf(
				"ingest-submit: the add_memory reply for the %q episode is not the acceptance envelope: %v; report the reply from the evidence record and rerun",
				e.Topic, derr)
		}
		if !acc.Accepted {
			return fmt.Errorf(
				"ingest-submit: add_memory did not accept the %q episode (note %q); inspect the acceptance note and rerun",
				e.Topic, acc.Note)
		}
		parsed, perr := uuid.Parse(acc.UUID)
		if perr != nil || parsed.String() != acc.UUID {
			return fmt.Errorf(
				"ingest-submit: the add_memory reply for the %q episode carries a missing or malformed episode UUID %q; a canonical lowercase UUID keys the episode map, report the reply and rerun",
				e.Topic, acc.UUID)
		}
		r.ingest.episodes[acc.UUID] = episodeRef{
			Topic:      e.Topic,
			Lang:       e.Lang,
			Name:       e.Name,
			AcceptedAt: time.Now(),
		}
		r.ingest.order = append(r.ingest.order, acc.UUID)
		if oerr := r.addObservation(Observation{
			Scenario: scenario,
			Tier:     TierContract,
			Verdict:  VerdictPass,
			Values: map[string]string{
				"uuid":  acc.UUID,
				"topic": e.Topic,
				"lang":  e.Lang,
			},
		}); oerr != nil {
			return oerr
		}
	}
	return nil
}

// runIngestDrain drains the journal, then quiesces the scheduler. The
// stop/wait runs even when the drain failed, so later phases and teardown
// see a quiesced service; both errors are reported.
func runIngestDrain(ctx context.Context, r *run) error {
	const scenario = "ingest-drain"
	if skip, err := skipSecondaryChatIngestion(r, scenario); skip {
		return err
	}
	if r.ingest == nil || len(r.ingest.order) == 0 {
		return noSubmittedEpisodesError(scenario)
	}
	opts := drainOptions{
		deadline:     drainRoundDeadline,
		pollInterval: drainPollInterval,
		jobTimeout:   r.stack.durations.jobTimeout,
	}
	res, drainErr := drainJournal(ctx, r.stack.repo, r.fixture.RunChats.Primary, r.ingest.episodes, opts)
	r.ingest.drain = res.records
	stopErr := stopAndWaitInFlight(ctx, r.stack.service, stopWaitGrace)
	for _, rec := range res.records {
		if oerr := r.addObservation(Observation{
			Scenario: scenario,
			Tier:     TierContract,
			Verdict:  VerdictPass,
			Values: map[string]string{
				"uuid":              rec.UUID,
				"topic":             rec.Topic,
				"state":             rec.TerminalState,
				"attempts":          fmt.Sprintf("%d", rec.AttemptCount),
				"job_duration_ms":   fmt.Sprintf("%d", rec.JobDurationMS),
				"total_duration_ms": fmt.Sprintf("%d", rec.TotalDurationMS),
				"timed_out":         fmt.Sprintf("%t", rec.TimedOut),
			},
		}); oerr != nil {
			return oerr
		}
	}
	return errors.Join(drainErr, stopErr)
}

// runIngestExtractionGate reads per-episode associations, classifies
// extraction-missing, records the bike chain-wear content answer, and
// fires the breaker when more than two of six are missing. The per-episode
// observation with its explicit class token is the head of the E28 trail;
// the extraction map is the per-episode gate report TASK-017 surfaces as a
// distinct record section and TASK-013 derives each empty query's
// empty_class from.
func runIngestExtractionGate(ctx context.Context, r *run) error {
	const scenario = "ingest-extraction-gate"
	if skip, err := skipSecondaryChatIngestion(r, scenario); skip {
		return err
	}
	if r.ingest == nil || len(r.ingest.order) == 0 {
		return noSubmittedEpisodesError(scenario)
	}
	sctx := scopeContext(ctx, r.fixture.RunChats.Primary)
	counts := make([]extractionCounts, 0, len(r.ingest.order))
	for _, uuid := range r.ingest.order {
		ref := r.ingest.episodes[uuid]
		args := fmt.Sprintf(`{"episode_uuids":[%q]}`, uuid)
		out, err := callTool(sctx, r, graphtools.ToolNameGetEpisodeEntities, args)
		if err != nil {
			if classifyToolError(err) == "seam" {
				observeSeamError(r, scenario, graphtools.ToolNameGetEpisodeEntities, err)
			}
			return fmt.Errorf(
				"ingest-extraction-gate: get_episode_entities failed for episode %s (topic %q): %v; per-episode counts cannot be read from a failed call, inspect the failure and rerun",
				uuid, ref.Topic, err)
		}
		var view episodeEntitiesView
		if derr := json.Unmarshal([]byte(out), &view); derr != nil {
			return fmt.Errorf(
				"ingest-extraction-gate: the get_episode_entities reply for episode %s (topic %q) is not the entities envelope: %v; report the reply from the evidence record and rerun",
				uuid, ref.Topic, derr)
		}
		c := extractionCounts{
			Nodes:     len(view.Nodes),
			Facts:     len(view.Edges),
			Missing:   len(view.Nodes) == 0 && len(view.Edges) == 0,
			Truncated: view.Truncated,
		}
		items := make([]string, 0, len(view.Nodes)+len(view.Edges))
		for _, node := range view.Nodes {
			if node.Name != "" {
				items = append(items, node.Name)
			}
			if node.Summary != "" {
				items = append(items, node.Summary)
			}
		}
		for _, edge := range view.Edges {
			if edge.Text != "" {
				items = append(items, edge.Text)
			}
		}
		attributeItems, aerr := episodeAttributeItems(sctx, r, uuid, groupKey(r.fixture.RunChats.Primary))
		if aerr != nil {
			return aerr
		}
		r.ingest.items[uuid] = append(items, attributeItems...)
		r.ingest.extraction[uuid] = c
		counts = append(counts, c)
		// The chain-wear answer is CONTENT-conditional, never count-conditional:
		// the anchor in any returned bike fact text makes queries 5/11 score
		// normally even when other bike facts were lost.
		if ref.Topic == bikeTopic {
			for _, edge := range view.Edges {
				if containsAnchor(edge.Text, r.fixture.ChainWearAnchors) {
					r.ingest.bikeChainWearPresent = true
				}
			}
		}
		class := "extracted"
		if c.Missing {
			class = "EXTRACTION-MISSING"
		}
		if oerr := r.addObservation(Observation{
			Scenario: scenario,
			Tier:     TierContract,
			Verdict:  VerdictPass,
			Values: map[string]string{
				"uuid":      uuid,
				"topic":     ref.Topic,
				"nodes":     fmt.Sprintf("%d", c.Nodes),
				"facts":     fmt.Sprintf("%d", c.Facts),
				"class":     class,
				"truncated": fmt.Sprintf("%t", c.Truncated),
			},
		}); oerr != nil {
			return oerr
		}
	}
	missing, abort := extractionGateDecision(counts)
	if oerr := r.addObservation(Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"missing":         fmt.Sprintf("%d", missing),
			"bike_chain_wear": fmt.Sprintf("%t", r.ingest.bikeChainWearPresent),
		},
	}); oerr != nil {
		return oerr
	}
	if abort {
		reason := fmt.Sprintf(
			"extraction gate: %d of %d submitted episodes are EXTRACTION-MISSING, above the breaker threshold of %d; the retrieval round is aborted because its emptiness verdicts could not be attributed, inspect the extraction observations and rerun",
			missing, len(counts), extractionMissingBreaker)
		r.abort = abortIngestionInsufficient
		if oerr := r.addObservation(Observation{
			Scenario: scenario,
			Tier:     TierContract,
			Verdict:  VerdictFail,
			Reason:   reason,
		}); oerr != nil {
			return oerr
		}
		return errors.New(reason)
	}
	// Missing episodes at or below the threshold are recorded findings, not
	// a gate failure, while the round remains measurable.
	return nil
}

// listedByReference pairs a submitted episode UUID with the instant a listing
// orders it by: the fixture's declared reference, or the admission moment when
// the fixture declares none.
type listedByReference struct {
	uuid string
	at   time.Time
}

// listingOrder returns the submitted episode UUIDs newest first. When
// visibleOnly is set, a reference later than now is dropped, mirroring a
// default listing window that closes at the current moment; the covering
// window keeps every submitted episode.
func listingOrder(r *run, now time.Time, visibleOnly bool) []string {
	rows := make([]listedByReference, 0, len(r.ingest.order))
	for _, id := range r.ingest.order {
		ref := r.ingest.episodes[id]
		episode, known := r.fixture.episodeByTopic(ref.Topic)
		at, dated := referenceInstant(episode.ReferenceTime)
		if !known || !dated {
			at = now // stamped at admission, so it is inside a window closing at now
		}
		if visibleOnly && at.After(now) {
			continue
		}
		rows = append(rows, listedByReference{uuid: id, at: at})
	}
	// Admission order is oldest first; the listing reverses it, and a declared
	// reference then reorders the window by instant.
	slices.Reverse(rows)
	slices.SortStableFunc(rows, func(a, b listedByReference) int {
		return b.at.Compare(a.at)
	})
	order := make([]string, 0, len(rows))
	for _, row := range rows {
		order = append(order, row.uuid)
	}
	return order
}

// verifyListingRows checks one listing reply against the expected UUID order
// and the submitted names and bodies.
func verifyListingRows(r *run, scenario, label string, results []episodeListingRow, want []string) error {
	if len(results) != len(want) {
		return fmt.Errorf(
			"%s: the %s listing returned %d episode(s), want %d; %s",
			scenario, label, len(results), len(want), listingExpectationHint(r, label))
	}
	for i, res := range results {
		id := want[i]
		ref := r.ingest.episodes[id]
		if res.UUID != id {
			return fmt.Errorf(
				"%s: result %d of the %s listing carries UUID %s, want %s; the listing presents episodes newest first by reference time, inspect the listing order and rerun",
				scenario, i, label, res.UUID, id)
		}
		if res.Name != ref.Name {
			return fmt.Errorf(
				"%s: episode %s is listed with name %q, want the submitted %q; inspect the episode store and rerun",
				scenario, id, res.Name, ref.Name)
		}
		fixtureEpisode, ok := r.fixture.episodeByTopic(ref.Topic)
		if !ok {
			return fmt.Errorf(
				"%s: the fixture has no %q episode for listed UUID %s; the fixture and the ingestion state disagree, check the corpus and rerun",
				scenario, ref.Topic, id)
		}
		if res.Content != fixtureEpisode.Body {
			return fmt.Errorf(
				"%s: episode %s (topic %q) did not retain its body verbatim in the %s listing; inspect the episode store's content retention and rerun",
				scenario, id, ref.Topic, label)
		}
	}
	return nil
}

// listingExpectationHint explains a row-count mismatch in terms of the window
// that produced it.
func listingExpectationHint(r *run, label string) string {
	if label == "covering-window" {
		return "the covering upper bound must reach every submitted episode, inspect the episode store and rerun"
	}
	if len(r.fixture.Episodes) > 0 && r.fixture.ListingCoverBefore != "" {
		return "a default window closes at the current moment, so only episodes referenced at or before it belong here; inspect the referenced bounds and the episode store and rerun"
	}
	return "every submitted episode must remain listed, inspect the episode store and rerun"
}

// runIngestEpisodesListing confirms every submitted episode is present,
// newest first, with bodies intact. The explicit limit is the submitted
// episode count, which stays within EpisodesMaxLimit for every corpus
// profile; the omitted-limit default coverage belongs to the mutation-phase
// limit checks.
//
// A default window closes at the current moment, so an episode referenced in
// the future is legitimately absent from it. The store-loss part of this check
// therefore runs twice on such a corpus: the default window must contain
// exactly the visible episodes, and a covering window with the corpus's
// declared upper bound must contain every submitted episode.
func runIngestEpisodesListing(ctx context.Context, r *run) error {
	const scenario = "ingest-episodes-listing"
	if skip, err := skipSecondaryChatIngestion(r, scenario); skip {
		return err
	}
	if r.ingest == nil || len(r.ingest.order) == 0 {
		return noSubmittedEpisodesError(scenario)
	}
	sctx := scopeContext(ctx, r.fixture.RunChats.Primary)
	now := time.Now().UTC()
	wantVisible := listingOrder(r, now, true)
	listArgs := fmt.Sprintf(`{"limit":%d}`, len(r.ingest.order))
	out, err := callTool(sctx, r, graphtools.ToolNameGetEpisodes, listArgs)
	if err != nil {
		if classifyToolError(err) == "seam" {
			observeSeamError(r, scenario, graphtools.ToolNameGetEpisodes, err)
		}
		return fmt.Errorf(
			"ingest-episodes-listing: get_episodes failed: %v; the listing proves every submitted episode is present with bodies intact, inspect the failure and rerun",
			err)
	}
	var view episodesView
	if derr := json.Unmarshal([]byte(out), &view); derr != nil {
		return fmt.Errorf(
			"ingest-episodes-listing: the get_episodes reply is not the episodes envelope: %v; report the reply from the evidence record and rerun",
			derr)
	}
	if view.Truncated {
		return fmt.Errorf(
			"ingest-episodes-listing: the get_episodes envelope is clipped (truncated), so body integrity cannot be proven against clipped content; raise graph_memory.search.result_budget_bytes and rerun")
	}
	if err := verifyListingRows(r, scenario, "default-window", view.Results, wantVisible); err != nil {
		return err
	}
	future := len(r.ingest.order) - len(wantVisible)
	values := map[string]string{
		"count":     fmt.Sprintf("%d", len(view.Results)),
		"truncated": fmt.Sprintf("%t", view.Truncated),
	}
	if future > 0 {
		if r.fixture.ListingCoverBefore == "" {
			return fmt.Errorf(
				"ingest-episodes-listing: %d of the %d submitted episodes are referenced later than now, so a default window legitimately omits them, but the corpus declares no listing_cover_before; declare a covering upper bound and rerun",
				future, len(r.ingest.order))
		}
		coverArgs := fmt.Sprintf(`{"limit":%d,"before":%q}`, len(r.ingest.order), r.fixture.ListingCoverBefore)
		coverOut, coverErr := callTool(sctx, r, graphtools.ToolNameGetEpisodes, coverArgs)
		if coverErr != nil {
			if classifyToolError(coverErr) == "seam" {
				observeSeamError(r, scenario, graphtools.ToolNameGetEpisodes, coverErr)
			}
			return fmt.Errorf(
				"ingest-episodes-listing: the covering-window get_episodes call with before=%s failed: %v; the covering bound must be accepted so every submitted episode can be proven present",
				r.fixture.ListingCoverBefore, coverErr)
		}
		var coverView episodesView
		if derr := json.Unmarshal([]byte(coverOut), &coverView); derr != nil {
			return fmt.Errorf(
				"ingest-episodes-listing: the covering-window reply is not the episodes envelope: %v; report the reply from the evidence record and rerun",
				derr)
		}
		if coverView.Truncated {
			return fmt.Errorf(
				"ingest-episodes-listing: the covering-window envelope is clipped (truncated), so body integrity cannot be proven against clipped content; raise graph_memory.search.result_budget_bytes and rerun")
		}
		if err := verifyListingRows(r, scenario, "covering-window", coverView.Results, listingOrder(r, now, false)); err != nil {
			return err
		}
		values["visible"] = fmt.Sprintf("%d", len(view.Results))
		values["future_referenced"] = fmt.Sprintf("%d", future)
	}
	return r.addObservation(Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values:   values,
	})
}

// --- Database-side assertions (TASK-011): the write path reached the graph.
//
// These reads are one of the two spec-sanctioned exceptions to the
// everything-through-Call rule (the drain poll is the other). They run on the
// verification connection, never the engine's own handle, through TASK-008's
// queryRecords: one session per statement, opened and closed by that helper.
// Reads only — no statement here writes, installs schema, or probes readiness.

// Group-scoped read statements. Every statement carries the group as a
// parameter; none interpolates it into query text. The group is the exact
// decimal chat identifier with no prefix.
const (
	episodicByUUIDsCypher = `MATCH (e:Episodic {group_id: $group})
WHERE e.uuid IN $uuids RETURN e.uuid AS uuid`

	entityCountCypher = `MATCH (n:Entity {group_id: $group}) RETURN count(n) AS n`

	mentionsCountCypher = `MATCH (e:Episodic {group_id: $group})-[r:MENTIONS {group_id: $group}]->(n:Entity {group_id: $group})
RETURN count(r) AS n`

	relatesToCountCypher = `MATCH (a:Entity {group_id: $group})-[r:RELATES_TO {group_id: $group}]->(b:Entity {group_id: $group})
RETURN count(r) AS n`

	factProjectionCountCypher = `MATCH (f:GraphMemoryFact {group_id: $group}) RETURN count(f) AS n`

	// foreignGroupCountCypher is the leakage half of group scoping: the
	// database is fresh, so anything carrying another group belongs to no
	// run and names a scoping defect.
	foreignGroupCountCypher = `MATCH (n)
WHERE n.group_id IS NOT NULL AND n.group_id <> $group RETURN count(n) AS n`

	groupNodeCountCypher = `MATCH (n) WHERE n.group_id = $group RETURN count(n) AS n`

	// Per-episode attribute reads for the compliance item population. Both
	// are scoped by the run group and one episode UUID and return properties
	// only; the compliance measurement keeps them in memory, never in a
	// report artifact.
	episodeNodeAttributesCypher = `MATCH (ep:Episodic)-[:MENTIONS]->(n:Entity)
WHERE ep.group_id = $group AND ep.uuid = $uuid AND n.group_id = $group
RETURN DISTINCT properties(n) AS attributes`

	episodeEdgeAttributesCypher = `MATCH (ep:Episodic)
WHERE ep.group_id = $group AND ep.uuid = $uuid
UNWIND coalesce(ep.entity_edges, []) AS edge_uuid
MATCH (a:Entity)-[e:RELATES_TO]-(b:Entity)
WHERE e.uuid = edge_uuid AND e.group_id = $group
RETURN DISTINCT properties(e) AS attributes`
)

// nodeBaseProperties and edgeBaseProperties mirror the store's base property
// sets. Any other property is a custom attribute value; the compliance item
// population reads those values and ignores embeddings and record metadata.
var nodeBaseProperties = []string{"uuid", "name", "group_id", "name_embedding", "summary", "created_at", "labels"}

var edgeBaseProperties = []string{"uuid", "source_node_uuid", "target_node_uuid", "fact", "fact_embedding", "name", "group_id", "episodes", "created_at", "expired_at", "valid_at", "invalid_at", "reference_time"}

// recordProperties reads the properties() map column of an attribute read.
func recordProperties(rec *neo4j.Record) (map[string]any, error) {
	v, ok := rec.Get("attributes")
	if !ok {
		return nil, fmt.Errorf(
			"the attribute read result is missing its %q column; the statement returns a different shape than the gate expects — inspect the statement and rerun", "attributes")
	}
	properties, ok := v.(map[string]any)
	if !ok {
		return nil, fmt.Errorf(
			"the attribute read result's %q column holds a %T value, want a property map; the statement returns a different shape than the gate expects — inspect the statement and rerun", "attributes", v)
	}
	return properties, nil
}

// attributeStringValues returns the string-valued custom attributes of one
// stored record, leaving out the base fields and non-string values.
func attributeStringValues(properties map[string]any, baseKeys []string) []string {
	base := make(map[string]struct{}, len(baseKeys))
	for _, key := range baseKeys {
		base[key] = struct{}{}
	}
	var values []string
	for key, value := range properties {
		if _, skip := base[key]; skip {
			continue
		}
		switch v := value.(type) {
		case string:
			if v != "" {
				values = append(values, v)
			}
		case []any:
			for _, item := range v {
				if text, ok := item.(string); ok && text != "" {
					values = append(values, text)
				}
			}
		case []string:
			for _, text := range v {
				if text != "" {
					values = append(values, text)
				}
			}
		}
	}
	return values
}

// episodeAttributeItems reads one episode's entity and edge attribute values
// over the verification connection. A read failure fails the gate: a missing
// operand would silently shrink the compliance population.
func episodeAttributeItems(ctx context.Context, r *run, uuid, group string) ([]string, error) {
	items := make([]string, 0)
	nodeRecords, err := queryRecords(ctx, r.stack.verifyDriver, r.stack.verifyDatabase, episodeNodeAttributesCypher,
		map[string]any{"group": group, "uuid": uuid})
	if err != nil {
		return nil, fmt.Errorf(
			"the node attribute read for episode %s failed on the verification connection (database %q): %v; the compliance item population cannot be measured without reading the store — check the database container is up and rerun",
			uuid, r.stack.verifyDatabase, err)
	}
	for _, rec := range nodeRecords {
		properties, perr := recordProperties(rec)
		if perr != nil {
			return nil, perr
		}
		items = append(items, attributeStringValues(properties, nodeBaseProperties)...)
	}
	edgeRecords, err := queryRecords(ctx, r.stack.verifyDriver, r.stack.verifyDatabase, episodeEdgeAttributesCypher,
		map[string]any{"group": group, "uuid": uuid})
	if err != nil {
		return nil, fmt.Errorf(
			"the edge attribute read for episode %s failed on the verification connection (database %q): %v; the compliance item population cannot be measured without reading the store — check the database container is up and rerun",
			uuid, r.stack.verifyDatabase, err)
	}
	for _, rec := range edgeRecords {
		properties, perr := recordProperties(rec)
		if perr != nil {
			return nil, perr
		}
		items = append(items, attributeStringValues(properties, edgeBaseProperties)...)
	}
	return items, nil
}

// searchResultsView counts rows in a search envelope without decoding the
// rows themselves; the verbatim envelope is already captured by callTool.
// Mirrors the production readEnvelope shape (search.go:17-19).
type searchResultsView struct {
	Results []json.RawMessage `json:"results"`
}

// recordString reads one string column, naming the column and the observed
// shape so a failed assertion says what the statement actually returned.
func recordString(rec *neo4j.Record, key string) (string, error) {
	v, ok := rec.Get(key)
	if !ok {
		return "", fmt.Errorf(
			"the query result is missing its %q column; the statement returns a different shape than the assertion expects — inspect the statement and rerun",
			key)
	}
	s, ok := v.(string)
	if !ok {
		return "", fmt.Errorf(
			"the query result's %q column holds a %T value, want a string; the statement returns a different shape than the assertion expects — inspect the statement and rerun",
			key, v)
	}
	return s, nil
}

// recordInt64 reads one count column.
func recordInt64(rec *neo4j.Record, key string) (int64, error) {
	v, ok := rec.Get(key)
	if !ok {
		return 0, fmt.Errorf(
			"the query result is missing its %q column; the statement returns a different shape than the assertion expects — inspect the statement and rerun",
			key)
	}
	n, ok := v.(int64)
	if !ok {
		return 0, fmt.Errorf(
			"the query result's %q column holds a %T value, want an int64 count; the statement returns a different shape than the assertion expects — inspect the statement and rerun",
			key, v)
	}
	return n, nil
}

// recordQuery is the verification read seam: TASK-008's queryRecords in
// production, a fake in the offline pin. Nothing else opens a session.
type recordQuery func(ctx context.Context, driver neo4j.DriverWithContext, database, cypher string, params map[string]any) ([]*neo4j.Record, error)

// countQuery runs one single-row count statement over the verification
// connection; purpose names the statement in a failure. A failed read is
// never reported as a zero count: reading a failure as "nothing is there"
// would green a false isolation pass.
func countQuery(ctx context.Context, r *run, query recordQuery, purpose, cypher string, params map[string]any) (int64, error) {
	recs, err := query(ctx, r.stack.verifyDriver, r.stack.verifyDatabase, cypher, params)
	if err != nil {
		return 0, fmt.Errorf(
			"the %s count query failed on the verification connection (database %q): %v; the container may be down or the statement was rejected — check the database container is up and rerun",
			purpose, r.stack.verifyDatabase, err)
	}
	if len(recs) != 1 {
		return 0, fmt.Errorf(
			"the %s count query returned %d rows, want exactly one; a count aggregate must produce a single row — inspect the statement and rerun",
			purpose, len(recs))
	}
	return recordInt64(recs[0], "n")
}

// runIngestDBVerify asserts the write path reached the database, scoped to
// the primary group. It runs after the listing even when the extraction gate
// aborted: the write path is verifiable independently of retrieval.
//
// The episodic set is matched exactly; entities, MENTIONS, RELATES_TO, and
// the fact projection are presence checks only — entity names and counts are
// model-generated, and pinning them would be a golden test in disguise.
func runIngestDBVerify(ctx context.Context, r *run) error {
	const scenario = "ingest-db-verify"
	if skip, err := skipSecondaryChatIngestion(r, scenario); skip {
		return err
	}
	if r.ingest == nil || len(r.ingest.order) == 0 {
		return noSubmittedEpisodesError(scenario)
	}
	group := groupKey(r.fixture.RunChats.Primary)
	uuids := r.ingest.order

	recs, err := queryRecords(ctx, r.stack.verifyDriver, r.stack.verifyDatabase, episodicByUUIDsCypher,
		map[string]any{"group": group, "uuids": uuids})
	if err != nil {
		return fmt.Errorf(
			"ingest-db-verify: the episodic-node lookup failed on the verification connection (database %q, group %s): %v; the write path cannot be verified without reading the graph — check the database container is up and rerun",
			r.stack.verifyDatabase, group, err)
	}
	seen := make(map[string]int, len(recs))
	for _, rec := range recs {
		id, serr := recordString(rec, "uuid")
		if serr != nil {
			return fmt.Errorf("ingest-db-verify: %v", serr)
		}
		seen[id]++
	}
	for _, id := range uuids {
		n := seen[id]
		if n == 0 {
			return fmt.Errorf(
				"ingest-db-verify: episode %s (topic %q) has no Episodic node in group %s although it was accepted; the episode was accepted but never reached the graph — inspect the write path and the drain outcome, then rerun",
				id, r.ingest.episodes[id].Topic, group)
		}
		if n > 1 {
			return fmt.Errorf(
				"ingest-db-verify: episode %s has %d Episodic nodes in group %s, want exactly one; the write path stored the episode more than once — inspect the store and rerun",
				id, n, group)
		}
	}
	if len(recs) != len(uuids) {
		return fmt.Errorf(
			"ingest-db-verify: the episodic-node lookup returned %d rows for the %d submitted UUIDs, want one row each; the graph holds an episode set this run did not submit — inspect the group-scoped nodes and rerun",
			len(recs), len(uuids))
	}

	entities, err := countQuery(ctx, r, queryRecords, "entity-node", entityCountCypher, map[string]any{"group": group})
	if err != nil {
		return err
	}
	if entities == 0 {
		return fmt.Errorf(
			"ingest-db-verify: group %s holds no Entity nodes after the %d episodes drained; extraction produced no graph content, so an empty retrieval would say nothing about search — inspect the extraction observations and the model output, then rerun",
			group, len(uuids))
	}
	mentions, err := countQuery(ctx, r, queryRecords, "MENTIONS-edge", mentionsCountCypher, map[string]any{"group": group})
	if err != nil {
		return err
	}
	if mentions == 0 {
		return fmt.Errorf(
			"ingest-db-verify: group %s holds no MENTIONS edges from episodes to entities; the extraction path never linked an episode to a node — inspect the write path and rerun",
			group)
	}
	relates, err := countQuery(ctx, r, queryRecords, "RELATES_TO-edge", relatesToCountCypher, map[string]any{"group": group})
	if err != nil {
		return err
	}
	if relates == 0 {
		return fmt.Errorf(
			"ingest-db-verify: group %s holds no RELATES_TO edges between entities; the fact write path produced no relationship — inspect the write path and rerun",
			group)
	}
	facts, err := countQuery(ctx, r, queryRecords, "GraphMemoryFact-projection", factProjectionCountCypher, map[string]any{"group": group})
	if err != nil {
		return err
	}
	if facts == 0 {
		return fmt.Errorf(
			"ingest-db-verify: group %s holds no GraphMemoryFact projection nodes; the projection that mirrors canonical relationships never ran — inspect the projection write and rerun",
			group)
	}
	foreign, err := countQuery(ctx, r, queryRecords, "foreign-group leakage", foreignGroupCountCypher, map[string]any{"group": group})
	if err != nil {
		return err
	}
	if foreign != 0 {
		return fmt.Errorf(
			"ingest-db-verify: %d node(s) carry a group_id other than the primary group %s; the fresh database must hold this run's data only, so the group scoping leaked — inspect how the write path derives the group and rerun",
			foreign, group)
	}

	// relates_to and fact_projection are recorded, never gated: the
	// projection mirrors each canonical relationship, but their equality is
	// not a verified invariant.
	return r.addObservation(Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"episodic":        fmt.Sprintf("%d", len(uuids)),
			"entities":        fmt.Sprintf("%d", entities),
			"mentions":        fmt.Sprintf("%d", mentions),
			"relates_to":      fmt.Sprintf("%d", relates),
			"fact_projection": fmt.Sprintf("%d", facts),
			"foreign_group":   fmt.Sprintf("%d", foreign),
		},
	})
}

// runIngestCrossScope proves the never-populated secondary group sees
// nothing, through the real tools and on the database. Deterministic by the
// group-scoping contract, not a relevance prediction: TASK-019's
// contract-tier demonstration rests on exactly this property.
func runIngestCrossScope(ctx context.Context, r *run) error {
	const scenario = "ingest-cross-scope"
	if skip, err := skipSecondaryChatIngestion(r, scenario); skip {
		return err
	}
	if r.ingest == nil || len(r.ingest.order) == 0 {
		return noSubmittedEpisodesError(scenario)
	}
	secondary := r.fixture.RunChats.Secondary
	secondaryGroup := groupKey(secondary)
	sctx := scopeContext(ctx, secondary)
	const probe = `{"query":"cross-scope isolation probe"}`

	nodesOut, err := callTool(sctx, r, graphtools.ToolNameSearchNodes, probe)
	if err != nil {
		if classifyToolError(err) == "seam" {
			observeSeamError(r, scenario, graphtools.ToolNameSearchNodes, err)
		}
		return fmt.Errorf(
			"ingest-cross-scope: search_nodes failed under the secondary chat %d: %v; an empty result is the expected isolation evidence and a failed call is not — inspect the failure and rerun",
			secondary, err)
	}
	var nodes searchResultsView
	if derr := json.Unmarshal([]byte(nodesOut), &nodes); derr != nil {
		return fmt.Errorf(
			"ingest-cross-scope: the search_nodes reply under the secondary chat %d is not the results envelope: %v; report the reply from the evidence record and rerun",
			secondary, derr)
	}
	if len(nodes.Results) != 0 {
		return fmt.Errorf(
			"ingest-cross-scope: search_nodes returned %d node(s) under the secondary chat %d, want none; group %s was never populated, so any row here is a scoping leak — inspect how the tool derives the group from the chat identifier and rerun",
			len(nodes.Results), secondary, secondaryGroup)
	}

	factsOut, err := callTool(sctx, r, graphtools.ToolNameSearchMemoryFacts, probe)
	if err != nil {
		if classifyToolError(err) == "seam" {
			observeSeamError(r, scenario, graphtools.ToolNameSearchMemoryFacts, err)
		}
		return fmt.Errorf(
			"ingest-cross-scope: search_memory_facts failed under the secondary chat %d: %v; an empty result is the expected isolation evidence and a failed call is not — inspect the failure and rerun",
			secondary, err)
	}
	var facts searchResultsView
	if derr := json.Unmarshal([]byte(factsOut), &facts); derr != nil {
		return fmt.Errorf(
			"ingest-cross-scope: the search_memory_facts reply under the secondary chat %d is not the results envelope: %v; report the reply from the evidence record and rerun",
			secondary, derr)
	}
	if len(facts.Results) != 0 {
		return fmt.Errorf(
			"ingest-cross-scope: search_memory_facts returned %d fact(s) under the secondary chat %d, want none; group %s was never populated, so any row here is a scoping leak — inspect how the tool derives the group from the chat identifier and rerun",
			len(facts.Results), secondary, secondaryGroup)
	}

	episodesOut, err := callTool(sctx, r, graphtools.ToolNameGetEpisodes, `{"limit":6}`)
	if err != nil {
		if classifyToolError(err) == "seam" {
			observeSeamError(r, scenario, graphtools.ToolNameGetEpisodes, err)
		}
		return fmt.Errorf(
			"ingest-cross-scope: get_episodes failed under the secondary chat %d: %v; an empty listing is the expected isolation evidence and a failed call is not — inspect the failure and rerun",
			secondary, err)
	}
	var episodes episodesView
	if derr := json.Unmarshal([]byte(episodesOut), &episodes); derr != nil {
		return fmt.Errorf(
			"ingest-cross-scope: the get_episodes reply under the secondary chat %d is not the episodes envelope: %v; report the reply from the evidence record and rerun",
			secondary, derr)
	}
	if len(episodes.Results) != 0 {
		return fmt.Errorf(
			"ingest-cross-scope: get_episodes returned %d episode(s) under the secondary chat %d, want none; group %s was never populated, so any row here is a scoping leak — inspect how the tool derives the group from the chat identifier and rerun",
			len(episodes.Results), secondary, secondaryGroup)
	}

	// Submitting the PRIMARY UUIDs under the secondary scope is the strong
	// form of the check: the scoped lookup must omit cross-chat episodes,
	// not merely return an empty group's own data.
	quoted := make([]string, 0, len(r.ingest.order))
	for _, id := range r.ingest.order {
		quoted = append(quoted, fmt.Sprintf("%q", id))
	}
	assocArgs := fmt.Sprintf(`{"episode_uuids":[%s]}`, strings.Join(quoted, ","))
	assocOut, err := callTool(sctx, r, graphtools.ToolNameGetEpisodeEntities, assocArgs)
	if err != nil {
		if classifyToolError(err) == "seam" {
			observeSeamError(r, scenario, graphtools.ToolNameGetEpisodeEntities, err)
		}
		return fmt.Errorf(
			"ingest-cross-scope: get_episode_entities failed under the secondary chat %d for the primary UUIDs: %v; empty nodes and edges are the expected isolation evidence and a failed call is not — inspect the failure and rerun",
			secondary, err)
	}
	var assoc episodeEntitiesView
	if derr := json.Unmarshal([]byte(assocOut), &assoc); derr != nil {
		return fmt.Errorf(
			"ingest-cross-scope: the get_episode_entities reply under the secondary chat %d is not the entities envelope: %v; report the reply from the evidence record and rerun",
			secondary, derr)
	}
	if len(assoc.Nodes) != 0 || len(assoc.Edges) != 0 {
		return fmt.Errorf(
			"ingest-cross-scope: get_episode_entities returned %d node(s) and %d edge(s) under the secondary chat %d for the primary chat's episodes, want none; the scoped lookup must omit cross-chat episodes — inspect the episode lookup's group filter and rerun",
			len(assoc.Nodes), len(assoc.Edges), secondary)
	}
	if assoc.RequestedEpisodes != len(r.ingest.order) {
		return fmt.Errorf(
			"ingest-cross-scope: get_episode_entities reports %d requested episodes under the secondary chat %d, want the %d submitted UUIDs; the envelope must echo the canonical input count even when it returns nothing — inspect the reply and rerun",
			assoc.RequestedEpisodes, secondary, len(r.ingest.order))
	}

	dbNodes, err := countQuery(ctx, r, queryRecords, "secondary-group node", groupNodeCountCypher, map[string]any{"group": secondaryGroup})
	if err != nil {
		return err
	}
	if dbNodes != 0 {
		return fmt.Errorf(
			"ingest-cross-scope: the database holds %d node(s) in the secondary group %s, want none; the secondary chat was never populated, so any row here is a scoping leak — inspect how the write path derives the group and rerun",
			dbNodes, secondaryGroup)
	}

	return r.addObservation(Observation{
		Scenario: scenario,
		Tier:     TierContract,
		Verdict:  VerdictPass,
		Values: map[string]string{
			"secondary_nodes":        fmt.Sprintf("%d", len(nodes.Results)),
			"secondary_facts":        fmt.Sprintf("%d", len(facts.Results)),
			"secondary_episodes":     fmt.Sprintf("%d", len(episodes.Results)),
			"secondary_associations": fmt.Sprintf("%d", len(assoc.Nodes)+len(assoc.Edges)),
			"secondary_db_nodes":     fmt.Sprintf("%d", dbNodes),
		},
	})
}
