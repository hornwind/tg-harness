package conformance

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// Journal and destination gates. The journal half of each gate runs over a
// real bbolt namespace at a temporary path; the graph half runs against the
// pinned server through the production stack. Mutation counts come from the
// observation connection, never from the system under test.

// journalTarget copies the factory identity into the journal package's
// destination type.
func journalTarget(t *testing.T, env *matrixEnv) memory.TargetIdentity {
	t.Helper()
	identity := env.identity
	if identity.Provider == "" || identity.Endpoint == "" || identity.Database == "" || identity.Routing == "" {
		t.Fatalf("the factory returned an incomplete storage target identity: %+v", identity)
	}
	return memory.TargetIdentity{
		Provider: identity.Provider,
		Endpoint: identity.Endpoint,
		Database: identity.Database,
		Routing:  identity.Routing,
	}
}

// openJournal opens a journal namespace at path and registers its close.
func openJournal(t *testing.T, path string) *bboltstor.Repository {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(path, "")
	if err != nil {
		t.Fatalf("opening the journal namespace at %q failed: %v", path, err)
	}
	t.Cleanup(repo.Close)
	return repo
}

// journalLimits bounds admission for the fixtures.
func journalLimits() bboltstor.JournalAdmissionLimits {
	return bboltstor.JournalAdmissionLimits{PerChatLimit: 20, GlobalLimit: 200, MaxEntryBytes: 1 << 20}
}

// fixtureSchedulerConfig keeps retries short so a failed job settles fast.
func fixtureSchedulerConfig() memory.SchedulerConfig {
	return memory.SchedulerConfig{
		WorkerConcurrency: 1,
		RetryBase:         20 * time.Millisecond,
		RetryCap:          200 * time.Millisecond,
		MaxAttempts:       1,
		JobTimeout:        30 * time.Second,
	}
}

// newJournalService constructs the memory service over the supplied
// namespace and destination. The engine is borrowed: the service never
// closes it here, so the matrix environment owns that lifecycle.
func newJournalService(t *testing.T, env *matrixEnv, repo *bboltstor.Repository, target memory.TargetIdentity) (*memory.Service, error) {
	t.Helper()
	return memory.NewService(memory.NewEngineAdapter(env.gm), repo, journalLimits(), fixtureSchedulerConfig(),
		memory.ServiceOptions{Repo: repo, Target: target})
}

// submitFixture admits one episode through the journal and returns the
// verdict.
func submitFixture(t *testing.T, svc *memory.Service, chatID int64, uuid string) memory.SubmitResult {
	t.Helper()
	return svc.Submit(t.Context(), memory.SubmitRequest{
		ChatID:            chatID,
		UUID:              uuid,
		Name:              corpusHarborEpisode.Name,
		Content:           corpusHarborEpisode.Content,
		SourceDescription: corpusHarborEpisode.SourceDescription,
		Actor:             bboltstor.JournalActor{Kind: "conformance", ID: "matrix"},
	})
}

// plantJournalRow writes one row in a chosen state straight into the
// namespace, standing in for work a previous process left behind.
func plantJournalRow(t *testing.T, repo *bboltstor.Repository, chatID int64, uuid, state string, marker bool) {
	t.Helper()
	if err := repo.InitJournalBucket(chatID); err != nil {
		t.Fatalf("initializing the journal bucket for chat %d failed: %v", chatID, err)
	}
	now := time.Now().UTC()
	row := bboltstor.JournalRow{
		Version:         bboltstor.JournalEntryVersion,
		UUID:            uuid,
		Group:           fmt.Sprintf("%d", chatID),
		Sequence:        1,
		Name:            corpusHarborEpisode.Name,
		Content:         corpusHarborEpisode.Content,
		ReferenceTime:   corpusHarborReferenceTime,
		Actor:           bboltstor.JournalActor{Kind: "conformance", ID: "matrix"},
		State:           state,
		MutationStarted: new(marker),
		AttemptCount:    1,
		NextAttemptAt:   now,
		CreatedAt:       now,
		UpdatedAt:       now,
	}
	if err := repo.PutJournalRow(chatID, row); err != nil {
		t.Fatalf("planting a %s journal row for chat %d failed: %v", state, chatID, err)
	}
}

// journalInventory reads every row's state keyed by UUID.
func journalInventory(t *testing.T, repo *bboltstor.Repository) map[string]string {
	t.Helper()
	out := make(map[string]string)
	err := memory.ScanJournal(repo, func(record memory.ScanRecord) error {
		if record.Row != nil {
			out[record.Key] = record.Row.State
		}
		return nil
	})
	if err != nil {
		t.Fatalf("scanning the journal namespace failed: %v", err)
	}
	return out
}

// newProxiedEnv builds the production stack with its endpoint pointing at a
// fault proxy while the observation connection stays direct to the server.
func newProxiedEnv(t *testing.T, tgt target, fault proxyConfig) (*matrixEnv, *faultProxy) {
	t.Helper()
	upstream, err := tgt.dialAddress()
	if err != nil {
		t.Fatalf("the %s endpoint %q is not addressable: %v", tgt.provider, tgt.endpoint, err)
	}
	proxy := startFaultProxy(t, upstream, fault)

	rt := newScriptedRuntime(t)
	cfg := configForTarget(tgt, rt, endpointForListener(tgt, proxy.Addr()))
	gm, identity, err := rt.build(t, cfg)
	if err != nil {
		t.Fatalf("building the %s stack over the fault proxy failed: %v", tgt.provider, err)
	}

	observer := newObservationClient(t, tgt)
	t.Cleanup(func() {
		observer.Reset(t)
		observer.Close(t)
	})
	t.Cleanup(func() {
		if closeErr := gm.Close(); closeErr != nil {
			t.Errorf("closing the proxied %s stack reported: %v", tgt.provider, closeErr)
		}
	})
	return &matrixEnv{target: tgt, gm: gm, identity: identity, model: rt.model, observer: observer}, proxy
}

// TestAC07_MarkerBeforeWritesMutationCounts proves the mutation-boundary
// hook fires before the first semantic write, that no write happened yet at
// that moment, and that refusing at the boundary leaves the server untouched.
func TestAC07_MarkerBeforeWritesMutationCounts(t *testing.T) {
	runEnvGate(t, gateAC07, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "marker")
		env.observer.purgeGroupOnCleanup(t, group)
		before := env.observer.countNodesInGroup(t, group)

		hookCalls := 0
		var atHook int64 = -1
		_, err := env.gm.AddEpisode(t.Context(), graphmemory.AddEpisodeRequest{
			Name:                 corpusHarborEpisode.Name,
			Content:              corpusHarborEpisode.Content,
			Source:               models.SourceMessage,
			SourceDescription:    corpusHarborEpisode.SourceDescription,
			ReferenceTime:        new(corpusHarborReferenceTime),
			PreviousEpisodeUUIDs: []string{},
			EpisodeUUID:          new(corpusHarborEpisode.UUID),
			GroupID:              &group,
			BeforePersist: func(context.Context) error {
				hookCalls++
				atHook = env.observer.countNodesInGroup(t, group)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("the ingestion with a mutation-boundary hook on %s failed: %v", env.target.provider, err)
		}
		if hookCalls != 1 {
			t.Fatalf("the mutation-boundary hook fired %d times on %s, want exactly 1", hookCalls, env.target.provider)
		}
		if atHook != before {
			t.Fatalf("the %s server held %d nodes at the mutation boundary, want the pre-call %d: a semantic write preceded the marker",
				env.target.provider, atHook, before)
		}
		if after := env.observer.countNodesInGroup(t, group); after <= before {
			t.Fatalf("the successful ingestion on %s left the partition at %d nodes, want more than %d", env.target.provider, after, before)
		}

		refused := env.observer.countNodesInGroup(t, group)
		_, err = env.gm.AddEpisode(t.Context(), graphmemory.AddEpisodeRequest{
			Name:                 "refused episode",
			Content:              "a body the boundary hook refuses",
			Source:               models.SourceMessage,
			SourceDescription:    "refusal fixture",
			ReferenceTime:        new(corpusHarborReferenceTime),
			PreviousEpisodeUUIDs: []string{},
			EpisodeUUID:          new(corpusEpisodeBetaUUID),
			GroupID:              &group,
			BeforePersist: func(context.Context) error {
				return errors.New("the test refuses this write at the mutation boundary")
			},
		})
		if err == nil {
			t.Fatalf("the %s engine ignored a refusing mutation-boundary hook", env.target.provider)
		}
		if after := env.observer.countNodesInGroup(t, group); after != refused {
			t.Fatalf("a refused write changed the %s partition from %d to %d nodes", env.target.provider, refused, after)
		}
	})
}

// TestAC07_AckLossProxyFaults proves the client survives a transparent
// proxy, that a severed acknowledgement leaves a coherent server state, and
// that a later attempt does not duplicate the uncertain work.
func TestAC07_AckLossProxyFaults(t *testing.T) {
	runTargetGate(t, gateAC07, func(t *testing.T, tgt target) {
		const (
			sourceName = "ackloss source"
			targetName = "ackloss target"
			relation   = "ACKLOSS"
		)
		// One payload builder serves both legs, so the sever boundary is
		// measured on exactly the operation shape it is later applied to.
		payload := func(group string) (models.EntityNode, models.EntityNode, models.EntityEdge) {
			return models.EntityNode{UUID: nodeUUID(sourceName), Name: sourceName, GroupID: group},
				models.EntityNode{UUID: nodeUUID(targetName), Name: targetName, GroupID: group},
				models.EntityEdge{GroupID: group, Name: relation,
					Fact:    "the acknowledgement-loss source meets the acknowledgement-loss target",
					ValidAt: new(corpusHarborReferenceTime)}
		}
		group := testGroup(t, "ackloss")

		passive, passiveProxy := newProxiedEnv(t, tgt, proxyConfig{fault: proxyPassive})
		passive.observer.purgeGroupOnCleanup(t, group)
		passive.observer.purgeGroup(t, group)
		source, target, edge := payload(group)
		if _, err := passive.gm.AddTriplet(t.Context(), source, target, edge, nil); err != nil {
			t.Fatalf("the transparent-proxy write on %s failed: %v", tgt.provider, err)
		}
		if nodes := passive.observer.countNodesInGroup(t, group); nodes != 2 {
			t.Fatalf("a write through the transparent proxy left %d nodes on %s, want 2", nodes, tgt.provider)
		}
		boundary := passiveProxy.ForwardedWrites()
		if boundary <= 0 {
			t.Fatalf("the passive proxy on %s forwarded no client write", tgt.provider)
		}

		// Start the severed leg from the same empty partition and the same
		// payload, so the only difference is the injected fault.
		passive.observer.purgeGroup(t, group)
		severed, _ := newProxiedEnv(t, tgt, proxyConfig{fault: proxySeverAfterForward, after: boundary})
		severed.observer.purgeGroupOnCleanup(t, group)
		before := severed.observer.countNodesInGroup(t, group)
		source, target, edge = payload(group)
		_, err := severed.gm.AddTriplet(t.Context(), source, target, edge, nil)
		after := severed.observer.countNodesInGroup(t, group)
		delta := after - before
		t.Logf("%s acknowledgement-loss: instrument=sever-after-forward boundary=%d client_error=%v mutation_delta=%d",
			tgt.provider, boundary, err != nil, delta)

		switch {
		case delta == 0:
			// The server never crossed the entity batch, so the client error
			// is a proven no-mutation outcome.
		case delta == 2:
			// The server crossed the entity batch; the client may or may not
			// have seen the acknowledgement, which is exactly the uncertain
			// window the journal quarantines.
		case delta == 1:
			t.Fatalf("the severed acknowledgement on %s left exactly one of the two entity records; the entity batch is not an all-or-nothing unit", tgt.provider)
		default:
			t.Fatalf("the severed acknowledgement on %s left an unexpected mutation delta of %d nodes, want 0 or 2", tgt.provider, delta)
		}
		if err == nil {
			t.Fatalf("the proxy never severed a write: no fault was injected on %s", tgt.provider)
		}

		// A later attempt against the direct endpoint must not duplicate
		// whatever the uncertain call may have written.
		retry := newMatrixEnv(t, tgt)
		retry.observer.purgeGroupOnCleanup(t, group)
		writeTriplet(t, retry, group, sourceName, targetName, relation)
		if nodes := retry.observer.countNodesNamed(t, group, sourceName); nodes != 1 {
			t.Fatalf("the retry after an uncertain acknowledgement left %d copies of the source entity on %s, want exactly 1", nodes, tgt.provider)
		}
	})
}

// TestAC07_InterleavedRMWAndEndpointChecks proves a delete and an update
// released together on the same fact leave one coherent state and only
// typed unknown-outcome errors.
func TestAC07_InterleavedRMWAndEndpointChecks(t *testing.T) {
	runEnvGate(t, gateAC07, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "rmw")
		env.observer.purgeGroupOnCleanup(t, group)

		result := writeTriplet(t, env, group, "rmw source", "rmw target", "RMW_FACT")
		edgeUUID := result.Edges[0].UUID

		const workers = 4
		var wg sync.WaitGroup
		var mu sync.Mutex
		var failures []error
		start := make(chan struct{})
		for i := range workers {
			wg.Go(func() {
				<-start
				if i%2 == 0 {
					if _, err := env.gm.DeleteEntityEdge(t.Context(), &group, edgeUUID); err != nil {
						mu.Lock()
						failures = append(failures, err)
						mu.Unlock()
					}
					return
				}
				if _, err := env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
					GroupID:    group,
					SourceName: "rmw source",
					TargetName: "rmw target",
					EdgeName:   "RMW_UPDATE",
					Fact:       "the rmw source keeps meeting the rmw target",
				}); err != nil {
					mu.Lock()
					failures = append(failures, err)
					mu.Unlock()
				}
			})
		}
		close(start)
		wg.Wait()

		for _, err := range failures {
			var unknown *graphmemory.DeleteEntityEdgeError
			if errors.As(err, &unknown) {
				continue
			}
			t.Errorf("an interleaved write on %s failed with an unclassified error: %v", env.target.provider, err)
		}

		if nodes := env.observer.countNodesNamed(t, group, "rmw source"); nodes > 1 {
			t.Fatalf("the interleaved writers left %d copies of the source entity on %s", nodes, env.target.provider)
		}
		if nodes := env.observer.countNodesNamed(t, group, "rmw target"); nodes > 1 {
			t.Fatalf("the interleaved writers left %d copies of the target entity on %s", nodes, env.target.provider)
		}
	})
}

// TestAC07_PartialBatches proves a batch with one invalid input writes
// nothing and a valid batch writes all of its episodes.
func TestAC07_PartialBatches(t *testing.T) {
	runEnvGate(t, gateAC07, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "batch")
		env.observer.purgeGroupOnCleanup(t, group)
		before := env.observer.countNodesInGroup(t, group)

		first := corpusHarborEpisode.UUID
		second := corpusEpisodeBetaUUID
		_, err := env.gm.BulkAddEpisodes(t.Context(), &group, []graphmemory.BulkEpisodeInput{
			{EpisodeUUID: &first, Name: "valid batch entry", Content: corpusHarborEpisode.Content,
				Source: models.SourceMessage, ReferenceTime: new(corpusHarborReferenceTime)},
			{EpisodeUUID: &second, Name: "invalid batch entry", Content: corpusHarborEpisode.Content,
				Source: models.SourceMessage},
		})
		if err == nil {
			t.Fatalf("the %s engine accepted a batch whose second input carries no reference time", env.target.provider)
		}
		if after := env.observer.countNodesInGroup(t, group); after != before {
			t.Fatalf("the rejected batch changed the %s partition from %d to %d nodes", env.target.provider, before, after)
		}

		valid, err := env.gm.BulkAddEpisodes(t.Context(), &group, []graphmemory.BulkEpisodeInput{{
			EpisodeUUID: &first, Name: "valid batch entry", Content: corpusHarborEpisode.Content,
			Source: models.SourceMessage, SourceDescription: "batch fixture",
			ReferenceTime: new(corpusHarborReferenceTime),
		}})
		if err != nil {
			t.Fatalf("the valid batch on %s failed: %v", env.target.provider, err)
		}
		if len(valid.Episodes) != 1 || valid.Episodes[0].UUID != first {
			t.Fatalf("the valid batch on %s stored %d episodes, want the identified one", env.target.provider, len(valid.Episodes))
		}
	})
}

// TestAC07_CancellationPhases proves a caller cancellation before dispatch
// and at the mutation boundary both leave the server untouched.
func TestAC07_CancellationPhases(t *testing.T) {
	runEnvGate(t, gateAC07, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "cancel")
		env.observer.purgeGroupOnCleanup(t, group)
		before := env.observer.countNodesInGroup(t, group)

		canceled, cancel := context.WithCancel(t.Context())
		cancel()
		_, err := env.gm.AddEpisode(canceled, graphmemory.AddEpisodeRequest{
			Name: "canceled episode", Content: "a body that never dispatches",
			Source: models.SourceMessage, ReferenceTime: new(corpusHarborReferenceTime),
			PreviousEpisodeUUIDs: []string{}, EpisodeUUID: new(corpusHarborEpisode.UUID),
			GroupID: &group,
		})
		if err == nil {
			t.Fatalf("the %s engine ignored a canceled caller context", env.target.provider)
		}
		if after := env.observer.countNodesInGroup(t, group); after != before {
			t.Fatalf("a canceled call changed the %s partition from %d to %d nodes", env.target.provider, before, after)
		}

		hookRan := false
		_, err = env.gm.AddEpisode(t.Context(), graphmemory.AddEpisodeRequest{
			Name: "boundary canceled episode", Content: "a body canceled at the mutation boundary",
			Source: models.SourceMessage, ReferenceTime: new(corpusHarborReferenceTime),
			PreviousEpisodeUUIDs: []string{}, EpisodeUUID: new(corpusHarborEpisode.UUID),
			GroupID: &group,
			BeforePersist: func(ctx context.Context) error {
				hookRan = true
				return context.Canceled
			},
		})
		if err == nil {
			t.Fatalf("the %s engine ignored a cancellation raised at the mutation boundary", env.target.provider)
		}
		if !hookRan {
			t.Fatalf("the %s pipeline never reached the mutation boundary", env.target.provider)
		}
		if after := env.observer.countNodesInGroup(t, group); after != before {
			t.Fatalf("the boundary cancellation changed the %s partition from %d to %d nodes", env.target.provider, before, after)
		}
	})
}

// TestAC07_RestartRecoveryBlocksOnlyOwnChat proves a restart quarantines
// the chat holding an unresolved row while another chat keeps working.
func TestAC07_RestartRecoveryBlocksOnlyOwnChat(t *testing.T) {
	runEnvGate(t, gateAC07, func(t *testing.T, env *matrixEnv) {
		const blockedChat = 910001
		const workingChat = 910002
		blockedGroup := fmt.Sprintf("%d", blockedChat)
		workingGroup := fmt.Sprintf("%d", workingChat)
		env.observer.purgeGroupOnCleanup(t, blockedGroup, workingGroup)

		path := filepath.Join(t.TempDir(), "journal.db")
		repo := openJournal(t, path)
		// The namespace binds while it is still empty; the unresolved row is
		// planted afterwards, which is what a previous process leaves behind.
		bound, err := newJournalService(t, env, repo, journalTarget(t, env))
		if err != nil {
			t.Fatalf("binding the empty restart namespace on %s failed: %v", env.target.provider, err)
		}
		if err := bound.Close(); err != nil {
			t.Fatalf("closing the binding pass on %s failed: %v", env.target.provider, err)
		}
		plantJournalRow(t, repo, blockedChat, "f88c0000-0000-4000-8000-000000000008",
			bboltstor.JournalStateNeedsReconciliation, true)

		svc, err := newJournalService(t, env, repo, journalTarget(t, env))
		if err != nil {
			t.Fatalf("constructing the restart service on %s failed: %v", env.target.provider, err)
		}
		t.Cleanup(func() { _ = svc.Close() })
		if err := svc.Start(t.Context()); err != nil {
			t.Fatalf("starting the restart service on %s failed: %v", env.target.provider, err)
		}

		if !svc.MutationsBlocked(blockedChat) {
			t.Fatalf("the %s service did not quarantine the chat holding an unresolved row", env.target.provider)
		}
		if svc.MutationsBlocked(workingChat) {
			t.Fatalf("the %s service quarantined a chat with no unresolved row", env.target.provider)
		}

		accepted := submitFixture(t, svc, workingChat, "f99c0000-0000-4000-8000-000000000009")
		if accepted.Outcome != memory.SubmitAccepted {
			t.Fatalf("the working chat submission on %s was not accepted: %v", env.target.provider, accepted.Err)
		}
		refused := submitFixture(t, svc, blockedChat, "faac0000-0000-4000-8000-00000000000a")
		if refused.Outcome == memory.SubmitAccepted {
			t.Fatalf("the %s journal admitted work for a quarantined chat", env.target.provider)
		}

		svc.WaitIdle()
		if nodes := env.observer.countNodesInGroup(t, workingGroup); nodes == 0 {
			t.Fatalf("the working chat's accepted work never reached the %s server", env.target.provider)
		}
		if nodes := env.observer.countNodesInGroup(t, blockedGroup); nodes != 0 {
			t.Fatalf("the quarantined chat wrote %d nodes to the %s server", nodes, env.target.provider)
		}
	})
}

// TestAC08_BindingRulesLive proves the binding gate: an empty namespace
// binds automatically, a changed destination blocks while a
// credential-free repeat of the same destination proceeds, and an unbound
// namespace that still holds replayable work refuses to bind.
func TestAC08_BindingRulesLive(t *testing.T) {
	runEnvGate(t, gateAC08, func(t *testing.T, env *matrixEnv) {
		target := journalTarget(t, env)
		path := filepath.Join(t.TempDir(), "binding.db")

		repo := openJournal(t, path)
		svc, err := newJournalService(t, env, repo, target)
		if err != nil {
			t.Fatalf("binding an empty namespace on %s failed: %v", env.target.provider, err)
		}
		record, err := repo.GetJournalTarget()
		if err != nil {
			t.Fatalf("reading the automatic binding on %s failed: %v", env.target.provider, err)
		}
		if record.Provider != target.Provider || record.Endpoint != target.Endpoint ||
			record.Database != target.Database || record.Routing != target.Routing {
			t.Fatalf("the automatic binding on %s does not match the configured destination: %+v", env.target.provider, record)
		}
		if err := svc.Close(); err != nil {
			t.Fatalf("closing the bound service on %s failed: %v", env.target.provider, err)
		}

		same, err := newJournalService(t, env, repo, target)
		if err != nil {
			t.Fatalf("re-opening the same destination on %s was refused: %v", env.target.provider, err)
		}
		if err := same.Close(); err != nil {
			t.Fatalf("closing the re-opened service on %s failed: %v", env.target.provider, err)
		}

		changed := target
		changed.Provider = "a-different-provider"
		blocked, err := newJournalService(t, env, repo, changed)
		if err == nil {
			_ = blocked.Close()
			t.Fatalf("the %s journal accepted a changed storage destination", env.target.provider)
		}
		if !containsAll(err.Error(), target.Provider, changed.Provider) {
			t.Errorf("the binding refusal on %s does not name both destinations: %v", env.target.provider, err)
		}

		legacyPath := filepath.Join(t.TempDir(), "legacy.db")
		legacy := openJournal(t, legacyPath)
		plantJournalRow(t, legacy, 910003, "fbbc0000-0000-4000-8000-00000000000b",
			bboltstor.JournalStatePending, false)
		unbound, err := newJournalService(t, env, legacy, target)
		if err == nil {
			_ = unbound.Close()
			t.Fatalf("the %s journal bound an unbound namespace that still holds replayable work", env.target.provider)
		}
		if !containsAll(err.Error(), "no durable storage target binding") {
			t.Errorf("the unbound-namespace refusal on %s is not actionable: %v", env.target.provider, err)
		}
	})
}

// containsAll reports whether every fragment appears in text.
func containsAll(text string, fragments ...string) bool {
	for _, fragment := range fragments {
		if !strings.Contains(text, fragment) {
			return false
		}
	}
	return true
}

// TestAC08_PairedRestoreDrill executes the paired checkpoint and restore
// scenario: work captured by the checkpoint is what comes back, and the
// service resumes against the restored pair.
func TestAC08_PairedRestoreDrill(t *testing.T) {
	runEnvGate(t, gateAC08, func(t *testing.T, env *matrixEnv) {
		group := fmt.Sprintf("%d", 920001)
		env.observer.purgeGroupOnCleanup(t, group)
		target := journalTarget(t, env)

		dir := t.TempDir()
		path := filepath.Join(dir, "journal.db")
		checkpointPath := filepath.Join(dir, "journal.checkpoint.db")

		repo := openJournal(t, path)
		svc, err := newJournalService(t, env, repo, target)
		if err != nil {
			t.Fatalf("constructing the checkpoint service on %s failed: %v", env.target.provider, err)
		}
		if err := svc.Start(t.Context()); err != nil {
			t.Fatalf("starting the checkpoint service on %s failed: %v", env.target.provider, err)
		}
		if result := submitFixture(t, svc, 920001, corpusHarborEpisode.UUID); result.Outcome != memory.SubmitAccepted {
			t.Fatalf("the checkpoint submission on %s was not accepted: %v", env.target.provider, result.Err)
		}
		svc.WaitIdle()

		checkpointNodes := env.observer.countNodesInGroup(t, group)
		if checkpointNodes == 0 {
			t.Fatalf("the checkpoint on %s captured no graph content", env.target.provider)
		}
		if err := svc.Close(); err != nil {
			t.Fatalf("stopping the checkpoint service on %s failed: %v", env.target.provider, err)
		}
		repo.Close()
		copyFile(t, path, checkpointPath)

		// The system runs and accepts new work after the checkpoint.
		repo = openJournal(t, path)
		svc, err = newJournalService(t, env, repo, target)
		if err != nil {
			t.Fatalf("restarting the service on %s failed: %v", env.target.provider, err)
		}
		if err := svc.Start(t.Context()); err != nil {
			t.Fatalf("starting the post-checkpoint service on %s failed: %v", env.target.provider, err)
		}
		writeTriplet(t, env, group, "post checkpoint source", "post checkpoint target", "POST_CHECKPOINT")
		svc.WaitIdle()
		if err := svc.Close(); err != nil {
			t.Fatalf("stopping the post-checkpoint service on %s failed: %v", env.target.provider, err)
		}
		repo.Close()

		// Operator-owned restore: put the journal back and roll the graph
		// back to the same named checkpoint.
		copyFile(t, checkpointPath, path)
		env.observer.execWrite(t, group,
			"MATCH (n) WHERE n.group_id = $group AND n.name IN $names DETACH DELETE n",
			map[string]any{"group": group, "names": []string{"post checkpoint source", "post checkpoint target"}})

		repo = openJournal(t, path)
		svc, err = newJournalService(t, env, repo, target)
		if err != nil {
			t.Fatalf("the restored pair on %s did not construct: %v", env.target.provider, err)
		}
		if err := svc.Start(t.Context()); err != nil {
			t.Fatalf("the restored pair on %s did not start: %v", env.target.provider, err)
		}
		svc.WaitIdle()
		t.Cleanup(func() { _ = svc.Close() })

		restoredNodes := env.observer.countNodesInGroup(t, group)
		t.Logf("%s paired restore: checkpoint_nodes=%d restored_nodes=%d", env.target.provider, checkpointNodes, restoredNodes)
		if restoredNodes != checkpointNodes {
			t.Fatalf("the restored pair on %s holds %d nodes, want the checkpoint's %d", env.target.provider, restoredNodes, checkpointNodes)
		}
		if found := env.observer.countNodesNamed(t, group, "post checkpoint source"); found != 0 {
			t.Fatalf("the post-checkpoint entity survived the restore on %s", env.target.provider)
		}
	})
}

// copyFile copies src over dst.
func copyFile(t *testing.T, src, dst string) {
	t.Helper()
	body, err := os.ReadFile(src)
	if err != nil {
		t.Fatalf("reading %q failed: %v", src, err)
	}
	if err := os.WriteFile(dst, body, 0o600); err != nil {
		t.Fatalf("writing %q failed: %v", dst, err)
	}
}

// TestAC08_StaleGraphNewerJournal executes the graph-rollback scenario: the
// binding still matches, nothing detects the rollback, and post-checkpoint
// graph content is simply gone while the journal keeps its newer rows.
func TestAC08_StaleGraphNewerJournal(t *testing.T) {
	runEnvGate(t, gateAC08, func(t *testing.T, env *matrixEnv) {
		group := fmt.Sprintf("%d", 920002)
		env.observer.purgeGroupOnCleanup(t, group)
		target := journalTarget(t, env)

		dir := t.TempDir()
		path := filepath.Join(dir, "journal.db")

		repo := openJournal(t, path)
		svc, err := newJournalService(t, env, repo, target)
		if err != nil {
			t.Fatalf("constructing the stale-graph service on %s failed: %v", env.target.provider, err)
		}
		if err := svc.Start(t.Context()); err != nil {
			t.Fatalf("starting the stale-graph service on %s failed: %v", env.target.provider, err)
		}
		if result := submitFixture(t, svc, 920002, corpusHarborEpisode.UUID); result.Outcome != memory.SubmitAccepted {
			t.Fatalf("the checkpoint submission on %s was not accepted: %v", env.target.provider, result.Err)
		}
		svc.WaitIdle()
		checkpointNodes := env.observer.countNodesInGroup(t, group)

		// After the checkpoint the system accepts more durably journaled
		// work, so the newer journal genuinely references graph content the
		// rollback will erase.
		if result := submitFixture(t, svc, 920002, corpusEpisodeBetaUUID); result.Outcome != memory.SubmitAccepted {
			t.Fatalf("the post-checkpoint submission on %s was not accepted: %v", env.target.provider, result.Err)
		}
		svc.WaitIdle()

		writeTriplet(t, env, group, "rollback victim source", "rollback victim target", "ROLLBACK_VICTIM")
		postCheckpointNodes := env.observer.countNodesInGroup(t, group)
		if postCheckpointNodes <= checkpointNodes {
			t.Fatalf("the post-checkpoint write did not reach the %s server", env.target.provider)
		}
		journalBefore := journalInventory(t, repo)
		if len(journalBefore) < 2 {
			t.Fatalf("the newer journal on %s holds %d row(s), want the checkpoint row and the post-checkpoint row", env.target.provider, len(journalBefore))
		}
		if err := svc.Close(); err != nil {
			t.Fatalf("stopping the stale-graph service on %s failed: %v", env.target.provider, err)
		}
		repo.Close()

		// Only the graph side is rolled back; the newer journal stays. The
		// operator's restore tooling removes every node created after the
		// checkpoint: the direct triplet and the journaled post-checkpoint
		// episode.
		env.observer.execWrite(t, group,
			"MATCH (n) WHERE n.group_id = $group AND (n.name IN $names OR n.uuid IN $uuids) DETACH DELETE n",
			map[string]any{
				"group": group,
				"names": []string{"rollback victim source", "rollback victim target"},
				"uuids": []string{corpusEpisodeBetaUUID},
			})

		repo = openJournal(t, path)
		svc, err = newJournalService(t, env, repo, target)
		if err != nil {
			t.Fatalf("the stale-graph pair on %s did not construct; a matching binding must not block: %v", env.target.provider, err)
		}
		if err := svc.Start(t.Context()); err != nil {
			t.Fatalf("the stale-graph pair on %s did not start: %v", env.target.provider, err)
		}
		svc.WaitIdle()
		t.Cleanup(func() { _ = svc.Close() })

		rolledBackNodes := env.observer.countNodesInGroup(t, group)
		t.Logf("%s stale-graph rollback: checkpoint_nodes=%d post_checkpoint_nodes=%d rolled_back_nodes=%d",
			env.target.provider, checkpointNodes, postCheckpointNodes, rolledBackNodes)
		if rolledBackNodes != checkpointNodes {
			t.Fatalf("the %s service repaired the rolled-back graph (now %d nodes, checkpoint %d); no automatic history detection exists",
				env.target.provider, rolledBackNodes, checkpointNodes)
		}
		if found := env.observer.countNodesNamed(t, group, "rollback victim source"); found != 0 {
			t.Fatalf("the rolled-back entity reappeared on %s", env.target.provider)
		}
		// The rows that recorded the rolled-back work are terminal cleanup rows,
		// and the startup scan deletes them locally: the journal legitimately
		// keeps no memory of graph content it no longer has. Nothing else may be
		// rewritten to compensate.
		journalAfter := journalInventory(t, repo)
		t.Logf("%s newer journal: rows_before_start=%d rows_after_start=%d", env.target.provider, len(journalBefore), len(journalAfter))
		if len(journalAfter) != 0 {
			t.Fatalf("the newer journal on %s still holds %d row(s) after startup; terminal cleanup rows are deleted deliberately and no other row may be invented",
				env.target.provider, len(journalAfter))
		}
	})
}

// TestAC08_OfflineCutoverEmptyBind proves a cutover needs an empty
// namespace: the old namespace refuses the new destination, a fresh one
// binds to it automatically, and the old destination keeps its content.
func TestAC08_OfflineCutoverEmptyBind(t *testing.T) {
	runEnvGate(t, gateAC08, func(t *testing.T, env *matrixEnv) {
		group := fmt.Sprintf("%d", 920003)
		env.observer.purgeGroupOnCleanup(t, group)
		source := journalTarget(t, env)
		destination := source
		destination.Provider = "a-different-provider"

		dir := t.TempDir()
		sourcePath := filepath.Join(dir, "source.db")
		repo := openJournal(t, sourcePath)
		svc, err := newJournalService(t, env, repo, source)
		if err != nil {
			t.Fatalf("constructing the source service on %s failed: %v", env.target.provider, err)
		}
		if err := svc.Start(t.Context()); err != nil {
			t.Fatalf("starting the source service on %s failed: %v", env.target.provider, err)
		}
		if result := submitFixture(t, svc, 920003, corpusHarborEpisode.UUID); result.Outcome != memory.SubmitAccepted {
			t.Fatalf("the source submission on %s was not accepted: %v", env.target.provider, result.Err)
		}
		svc.WaitIdle()
		sourceNodes := env.observer.countNodesInGroup(t, group)
		if err := svc.Close(); err != nil {
			t.Fatalf("stopping the source service on %s failed: %v", env.target.provider, err)
		}

		blocked, err := newJournalService(t, env, repo, destination)
		if err == nil {
			_ = blocked.Close()
			t.Fatalf("the %s source namespace accepted a cutover without reconciliation", env.target.provider)
		}
		repo.Close()

		freshPath := filepath.Join(dir, "destination.db")
		fresh := openJournal(t, freshPath)
		bound, err := newJournalService(t, env, fresh, destination)
		if err != nil {
			t.Fatalf("an empty destination namespace on %s did not bind automatically: %v", env.target.provider, err)
		}
		record, err := fresh.GetJournalTarget()
		if err != nil {
			t.Fatalf("reading the destination binding on %s failed: %v", env.target.provider, err)
		}
		if record.Provider != destination.Provider || record.Endpoint != destination.Endpoint {
			t.Fatalf("the destination binding on %s does not name the cutover destination: %+v", env.target.provider, record)
		}
		if err := bound.Close(); err != nil {
			t.Fatalf("closing the destination service on %s failed: %v", env.target.provider, err)
		}

		if after := env.observer.countNodesInGroup(t, group); after != sourceNodes {
			t.Fatalf("the cutover changed the source destination from %d to %d nodes; a configuration change moves no data",
				sourceNodes, after)
		}
	})
}
