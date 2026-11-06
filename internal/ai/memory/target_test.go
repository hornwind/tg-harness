package memory

import (
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// testTargetIdentity is the storage destination every fixture binds the
// journal to: a FalkorDB-shaped identity with a credential-free endpoint.
func testTargetIdentity() TargetIdentity {
	return TargetIdentity{
		Provider: "falkordb",
		Endpoint: "127.0.0.1:6379",
		Database: "graph-keys",
		Routing:  "falkordb-graph-keys.v1",
	}
}

func testTargetRecord() bboltstor.JournalTargetRecord {
	at := time.Date(2026, 5, 6, 7, 8, 9, 0, time.UTC)
	return bboltstor.JournalTargetRecord{
		Version:   bboltstor.JournalTargetEntryVersion,
		Provider:  testTargetIdentity().Provider,
		Endpoint:  testTargetIdentity().Endpoint,
		Database:  testTargetIdentity().Database,
		Routing:   testTargetIdentity().Routing,
		CreatedAt: at,
		UpdatedAt: at,
	}
}

// bindTestTarget pre-writes the fixture binding so a test can exercise a
// later lifecycle stage without depending on the automatic bind.
func bindTestTarget(t *testing.T, repo *bboltstor.Repository) {
	t.Helper()
	require.NoError(t, repo.PutJournalTarget(testTargetRecord()))
}

func openRepoAt(t *testing.T, path string) *bboltstor.Repository {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(path, "")
	require.NoError(t, err)
	return repo
}

// newBindingService constructs a service with the fixture identity and
// registers its close, so a test that is not about shutdown does not have
// to manage the lifecycle.
func newBindingService(t *testing.T, eng EnginePort, store JournalStore, repo *bboltstor.Repository) *Service {
	t.Helper()
	svc, err := NewService(eng, store, testLimits(), fastCfg(2), ServiceOptions{
		Repo:   repo,
		Target: testTargetIdentity(),
	})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, svc.Close()) })
	return svc
}

// overwriteTargetRecord replaces the stored binding bytes with raw,
// bypassing the codec, so a test can plant shapes this build refuses to
// produce.
func overwriteTargetRecord(t *testing.T, repo *bboltstor.Repository, raw []byte) {
	t.Helper()
	require.NoError(t, repo.GetDB().Update(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(bboltstor.JournalTargetBucketName))
		require.NotNil(t, bucket, "the binding bucket must exist before its record can be replaced")
		key, _ := bucket.Cursor().First()
		require.NotNil(t, key, "the binding bucket must hold one record")
		return bucket.Put(key, raw)
	}))
}

// rawTargetRecord reads the stored binding bytes verbatim.
func rawTargetRecord(t *testing.T, repo *bboltstor.Repository) []byte {
	t.Helper()
	var raw []byte
	require.NoError(t, repo.GetDB().View(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(bboltstor.JournalTargetBucketName))
		if bucket == nil {
			return nil
		}
		key, value := bucket.Cursor().First()
		if key != nil {
			raw = slices.Clone(value)
		}
		return nil
	}))
	return raw
}

// orderedStore records the binding and admission operations it observes
// so a test can assert their relative order rather than mere presence.
type orderedStore struct {
	JournalStore
	mu  sync.Mutex
	ops []string
}

func (o *orderedStore) note(op string) {
	o.mu.Lock()
	o.ops = append(o.ops, op)
	o.mu.Unlock()
}

func (o *orderedStore) opIndex(op string) int {
	o.mu.Lock()
	defer o.mu.Unlock()
	return slices.Index(o.ops, op)
}

func (o *orderedStore) GetJournalTarget() (bboltstor.JournalTargetRecord, error) {
	o.note("GetJournalTarget")
	return o.JournalStore.GetJournalTarget()
}

func (o *orderedStore) PutJournalTarget(rec bboltstor.JournalTargetRecord) error {
	o.note("PutJournalTarget")
	return o.JournalStore.PutJournalTarget(rec)
}

func (o *orderedStore) AdmitJournalRow(chatID int64, adm bboltstor.JournalAdmission, limits bboltstor.JournalAdmissionLimits, now time.Time) (uint64, error) {
	o.note("AdmitJournalRow")
	return o.JournalStore.AdmitJournalRow(chatID, adm, limits, now)
}

// swapStore serves a substituted binding record once the test asks for
// it, modeling a store whose durable record changes under a live service.
type swapStore struct {
	JournalStore
	mu      sync.Mutex
	swapped bool
	other   bboltstor.JournalTargetRecord
}

func (s *swapStore) swapTo(rec bboltstor.JournalTargetRecord) {
	s.mu.Lock()
	s.swapped = true
	s.other = rec
	s.mu.Unlock()
}

func (s *swapStore) GetJournalTarget() (bboltstor.JournalTargetRecord, error) {
	s.mu.Lock()
	swapped, other := s.swapped, s.other
	s.mu.Unlock()
	if swapped {
		return other, nil
	}
	return s.JournalStore.GetJournalTarget()
}

func TestBindEmptyNamespaceAutoBinds(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "auto.db")
	repo := openRepoAt(t, dbPath)
	eng := newFakeEngine(repo, map[string]int64{})
	svc := newBindingService(t, eng, repo, repo)

	stored, err := repo.GetJournalTarget()
	require.NoError(t, err, "an empty namespace binds automatically")
	assert.Equal(t, bboltstor.JournalTargetEntryVersion, stored.Version)
	assert.Equal(t, testTargetIdentity().Provider, stored.Provider)
	assert.Equal(t, testTargetIdentity().Endpoint, stored.Endpoint)
	assert.Equal(t, testTargetIdentity().Database, stored.Database)
	assert.Equal(t, testTargetIdentity().Routing, stored.Routing)
	assert.False(t, stored.CreatedAt.IsZero())
	assert.True(t, stored.CreatedAt.Equal(stored.UpdatedAt))
	firstBytes := rawTargetRecord(t, repo)

	require.NoError(t, svc.Close())
	repo.Close()

	// A second identical construction matches and rewrites nothing.
	reopened := openRepoAt(t, dbPath)
	t.Cleanup(reopened.Close)
	eng2 := newFakeEngine(reopened, map[string]int64{})
	svc2 := newBindingService(t, eng2, reopened, reopened)
	assert.Equal(t, firstBytes, rawTargetRecord(t, reopened),
		"a matching identity leaves the stored record byte-identical")
	require.NoError(t, svc2.Start(t.Context()))
}

func TestBindEmptyTargetIdentityRejected(t *testing.T) {
	repo := openRepoAt(t, filepath.Join(t.TempDir(), "missing.db"))
	t.Cleanup(repo.Close)
	eng := newFakeEngine(repo, map[string]int64{})

	_, err := NewService(eng, repo, testLimits(), fastCfg(1), ServiceOptions{Repo: repo})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "storage target identity is required")
	assert.Nil(t, rawTargetRecord(t, repo), "a rejected construction writes no binding")
}

// TestLimitsFailureLeavesJournalUnbound pins the construction order: a
// service rejected for invalid submitter limits leaves no durable binding
// behind, so a later corrected construction still binds on its own terms.
func TestLimitsFailureLeavesJournalUnbound(t *testing.T) {
	repo := openRepoAt(t, filepath.Join(t.TempDir(), "limits.db"))
	t.Cleanup(repo.Close)
	eng := newFakeEngine(repo, map[string]int64{})

	_, err := NewService(eng, repo, bboltstor.JournalAdmissionLimits{}, fastCfg(1), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.Error(t, err, "zero limits must fail construction")
	assert.Contains(t, err.Error(), "limits are invalid")

	_, err = repo.GetJournalTarget()
	assert.ErrorIs(t, err, bboltstor.ErrJournalTargetNotBound,
		"a limits-rejected construction must not have written a binding, got %v", err)

	svc := newBindingService(t, eng, repo, repo)
	stored, err := repo.GetJournalTarget()
	require.NoError(t, err, "the corrected construction binds normally")
	assert.Equal(t, testTargetIdentity().Provider, stored.Provider)
	assert.NotNil(t, svc)
}

func TestBindMismatchBlocksConstruction(t *testing.T) {
	const chat = int64(8101)
	const uuid = "ep-pending"
	tests := []struct {
		name  string
		alter func(*TargetIdentity)
	}{
		{name: "provider", alter: func(id *TargetIdentity) { id.Provider = "neo4j" }},
		{name: "endpoint different port", alter: func(id *TargetIdentity) { id.Endpoint = "bolt://127.0.0.1:7687" }},
		{name: "endpoint host alias of loopback", alter: func(id *TargetIdentity) { id.Endpoint = "localhost:6379" }},
		{name: "database", alter: func(id *TargetIdentity) { id.Database = "other-graph" }},
		{name: "routing", alter: func(id *TargetIdentity) { id.Routing = "bolt-group-partitions.v1" }},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			repo := openRepoAt(t, filepath.Join(t.TempDir(), "mismatch.db"))
			t.Cleanup(repo.Close)
			bindTestTarget(t, repo)
			putPendingRow(t, repo, chat, uuid, 1, nil)
			before := readScanRaw(t, repo, chat, uuid)
			require.NotNil(t, before)
			boundBytes := rawTargetRecord(t, repo)

			eng := newFakeEngine(repo, map[string]int64{uuid: chat})
			configured := testTargetIdentity()
			tc.alter(&configured)

			_, err := NewService(eng, repo, testLimits(), fastCfg(1), ServiceOptions{Repo: repo, Target: configured})
			require.Error(t, err, "a differing identity must block construction")
			assert.Contains(t, err.Error(), "durably bound to a different storage target")
			assert.Contains(t, err.Error(), testTargetIdentity().Endpoint, "the error names the stored identity")
			assert.Contains(t, err.Error(), configured.Endpoint, "the error names the configured identity")
			assert.Contains(t, err.Error(), "mutation marker is false",
				"the error states that even false-marker jobs stay blocked")
			assert.Contains(t, err.Error(), "operator", "the error states the cutover remedy")

			assert.Equal(t, boundBytes, rawTargetRecord(t, repo), "the stored binding is untouched")
			assert.Equal(t, before, readScanRaw(t, repo, chat, uuid), "the retained row is untouched")
			assert.Zero(t, eng.entryCount(), "a blocked construction never reaches the engine")

			// The ownership claim was released: the matching identity
			// constructs over the same repository immediately.
			matching := newBindingService(t, eng, repo, repo)
			assert.NotNil(t, matching)
		})
	}
}

func TestBindCredentialOnlyChangeKeepsRecord(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "cred.db")
	repo := openRepoAt(t, dbPath)
	eng := newFakeEngine(repo, map[string]int64{})
	svc := newBindingService(t, eng, repo, repo)
	bound := rawTargetRecord(t, repo)
	require.NotEmpty(t, bound)
	require.NoError(t, svc.Close())
	repo.Close()

	reopened := openRepoAt(t, dbPath)
	t.Cleanup(reopened.Close)
	eng2 := newFakeEngine(reopened, map[string]int64{})
	// The identity carries no credential field at all, so a credential
	// rotation reaches this construction as an identical identity.
	newBindingService(t, eng2, reopened, reopened)
	assert.Equal(t, bound, rawTargetRecord(t, reopened),
		"a credential-only change rewrites nothing: the record has no credential and UpdatedAt is unchanged")
	assert.NotContains(t, string(bound), "password")
}

func TestBindLegacyUnresolvedRowsRequireOperator(t *testing.T) {
	tests := []struct {
		name string
		seed func(*bboltstor.JournalRow)
	}{
		{name: "pending with false marker", seed: func(*bboltstor.JournalRow) {}},
		{name: "needs reconciliation", seed: func(r *bboltstor.JournalRow) {
			r.State = bboltstor.JournalStateNeedsReconciliation
			r.MutationStarted = new(true)
		}},
		{name: "in flight", seed: func(r *bboltstor.JournalRow) {
			r.State = bboltstor.JournalStateInFlight
			r.AttemptCount = 1
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			const chat = int64(8201)
			repo := openRepoAt(t, filepath.Join(t.TempDir(), "legacy.db"))
			t.Cleanup(repo.Close)
			putPendingRow(t, repo, chat, "ep-legacy", 1, tc.seed)
			before := readScanRaw(t, repo, chat, "ep-legacy")

			eng := newFakeEngine(repo, map[string]int64{"ep-legacy": chat})
			_, err := NewService(eng, repo, testLimits(), fastCfg(1), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
			require.Error(t, err, "an unbound namespace holding unresolved work blocks construction")
			assert.Contains(t, err.Error(), "no durable storage target binding")
			assert.Contains(t, err.Error(), "operator", "the error names the reconciliation remedy")
			assert.Nil(t, rawTargetRecord(t, repo), "no binding is guessed onto an unresolved namespace")
			assert.Equal(t, before, readScanRaw(t, repo, chat, "ep-legacy"), "the retained row is untouched")
			assert.Zero(t, eng.entryCount())
		})
	}
}

func TestBindTerminalRowsAreSafelyDrained(t *testing.T) {
	const chat = int64(8301)
	repo := openRepoAt(t, filepath.Join(t.TempDir(), "terminal.db"))
	t.Cleanup(repo.Close)
	putPendingRow(t, repo, chat, "ep-failed", 1, func(r *bboltstor.JournalRow) {
		r.State = bboltstor.JournalStateFailed
	})
	putPendingRow(t, repo, chat, "ep-done", 2, func(r *bboltstor.JournalRow) {
		r.State = bboltstor.JournalStateCompletedCleanup
		r.MutationStarted = new(true)
	})

	eng := newFakeEngine(repo, map[string]int64{})
	svc := newBindingService(t, eng, repo, repo)
	stored, err := repo.GetJournalTarget()
	require.NoError(t, err, "terminal-only rows are a safely drained namespace")
	assert.Equal(t, testTargetIdentity().Provider, stored.Provider)

	require.NoError(t, svc.Start(t.Context()))
	assert.Zero(t, eng.entryCount(), "a terminal namespace dispatches nothing")

	_, err = repo.GetJournalRow(chat, "ep-done")
	assert.Error(t, err, "the completed-cleanup row is deleted as local bookkeeping")
	failed, err := repo.GetJournalRow(chat, "ep-failed")
	require.NoError(t, err, "the failed row is retained: it is terminal and inert under the binding")
	assert.Equal(t, bboltstor.JournalStateFailed, failed.State)
}

func TestBindDrainedVerdictTable(t *testing.T) {
	const chat = int64(8401)
	const misplacedChat = int64(8402)
	corruptRow := []byte(`{"version":1,"uuid":"ep-corrupt","state":"pending"}`)
	unknownVersion := []byte(`{"version":9,"uuid":"ep-future","group":"8401","sequence":1,"name":"n","content":"c","reference_time":"2026-03-04T05:06:07Z","actor":{"kind":"character"},"state":"pending","attempt_count":0,"next_attempt_at":"0001-01-01T00:00:00Z","created_at":"2026-03-04T05:06:07Z","updated_at":"2026-03-04T05:06:07Z"}`)

	tests := []struct {
		name   string
		seed   func(*testing.T, *bboltstor.Repository)
		drains bool
	}{
		{name: "empty", seed: func(*testing.T, *bboltstor.Repository) {}, drains: true},
		{name: "failed row", seed: func(t *testing.T, repo *bboltstor.Repository) {
			putPendingRow(t, repo, chat, "ep-failed", 1, func(r *bboltstor.JournalRow) {
				r.State = bboltstor.JournalStateFailed
			})
		}, drains: true},
		{name: "completed cleanup row", seed: func(t *testing.T, repo *bboltstor.Repository) {
			putPendingRow(t, repo, chat, "ep-done", 1, func(r *bboltstor.JournalRow) {
				r.State = bboltstor.JournalStateCompletedCleanup
				r.MutationStarted = new(true)
			})
		}, drains: true},
		{name: "pending row", seed: func(t *testing.T, repo *bboltstor.Repository) {
			putPendingRow(t, repo, chat, "ep-pending", 1, nil)
		}},
		{name: "in flight row", seed: func(t *testing.T, repo *bboltstor.Repository) {
			putPendingRow(t, repo, chat, "ep-flight", 1, func(r *bboltstor.JournalRow) {
				r.State = bboltstor.JournalStateInFlight
			})
		}},
		{name: "needs reconciliation row", seed: func(t *testing.T, repo *bboltstor.Repository) {
			putPendingRow(t, repo, chat, "ep-recon", 1, func(r *bboltstor.JournalRow) {
				r.State = bboltstor.JournalStateNeedsReconciliation
			})
		}},
		{name: "corrupt row", seed: func(t *testing.T, repo *bboltstor.Repository) {
			putRawJournalRow(t, repo, chat, "ep-corrupt", corruptRow)
		}},
		{name: "unknown version row", seed: func(t *testing.T, repo *bboltstor.Repository) {
			putRawJournalRow(t, repo, chat, "ep-future", unknownVersion)
		}},
		{name: "group mismatch row", seed: func(t *testing.T, repo *bboltstor.Repository) {
			putPendingRow(t, repo, misplacedChat, "ep-misplaced", 1, func(r *bboltstor.JournalRow) {
				r.Group = "8401"
			})
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			repo := openRepoAt(t, filepath.Join(t.TempDir(), "drained.db"))
			t.Cleanup(repo.Close)
			tc.seed(t, repo)
			eng := newFakeEngine(repo, map[string]int64{})

			svc, err := NewService(eng, repo, testLimits(), fastCfg(1), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
			if !tc.drains {
				require.Error(t, err, "unresolved work blocks the automatic binding")
				assert.Contains(t, err.Error(), "no durable storage target binding")
				assert.Nil(t, rawTargetRecord(t, repo))
				assert.Zero(t, eng.entryCount())
				return
			}
			require.NoError(t, err)
			require.NoError(t, svc.Close())
		})
	}
}

// globalScanFailingStore fails the streaming journal scan, modeling a
// journal that cannot be read in full.
type globalScanFailingStore struct {
	JournalStore
	err error
}

func (g *globalScanFailingStore) ForEachJournalRow(func(int64, string, []byte) error) error {
	return g.err
}

// putRawJournalRow stores arbitrary bytes as a journal row of one chat.
func putRawJournalRow(t *testing.T, repo *bboltstor.Repository, chatID int64, key string, raw []byte) {
	t.Helper()
	require.NoError(t, repo.GetDB().Update(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte(fmt.Sprintf("%d", chatID)))
		if root == nil {
			var err error
			root, err = tx.CreateBucket([]byte(fmt.Sprintf("%d", chatID)))
			if err != nil {
				return err
			}
		}
		journal, err := root.CreateBucketIfNotExists([]byte(bboltstor.JournalBucketName))
		if err != nil {
			return err
		}
		return journal.Put([]byte(key), raw)
	}))
}

func TestBindCorruptRecordBlocks(t *testing.T) {
	tests := []struct {
		name string
		raw  []byte
		want string
	}{
		{name: "garbage bytes", raw: []byte("this is not a binding"), want: "corrupt"},
		{name: "future version", raw: []byte(`{"version":2,"provider":"falkordb","endpoint":"h:1","database":"db","routing":"r","created_at":"2026-03-04T05:06:07Z","updated_at":"2026-03-04T05:06:07Z"}`), want: "unknown schema version"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			repo := openRepoAt(t, filepath.Join(t.TempDir(), "corrupt-target.db"))
			t.Cleanup(repo.Close)
			bindTestTarget(t, repo)
			overwriteTargetRecord(t, repo, tc.raw)

			eng := newFakeEngine(repo, map[string]int64{})
			_, err := NewService(eng, repo, testLimits(), fastCfg(1), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
			require.Error(t, err, "an unreadable binding blocks construction")
			assert.Contains(t, err.Error(), tc.want)
			assert.Contains(t, err.Error(), "never treated as an absent binding")
			assert.Equal(t, tc.raw, rawTargetRecord(t, repo), "the unreadable record is preserved untouched")
			assert.Zero(t, eng.entryCount())
		})
	}
}

func TestBindWritesRecordBeforeAnyAdmission(t *testing.T) {
	const chat = int64(8501)
	repo := openRepoAt(t, filepath.Join(t.TempDir(), "order.db"))
	t.Cleanup(repo.Close)
	store := &orderedStore{JournalStore: repo}
	eng := newFakeEngine(store, map[string]int64{})

	svc := newBindingService(t, eng, store, repo)

	bindAt := store.opIndex("PutJournalTarget")
	require.GreaterOrEqual(t, bindAt, 0, "construction writes the binding")
	assert.Less(t, store.opIndex("GetJournalTarget"), bindAt,
		"the binding is read before it is written")

	res := svc.Submit(t.Context(), SubmitRequest{
		ChatID:  chat,
		UUID:    "ep-admitted",
		Name:    "admitted episode",
		Content: "admitted content",
		Actor:   bboltstor.JournalActor{Kind: "character", ID: "1"},
	})
	require.Equal(t, SubmitAccepted, res.Outcome, "admission succeeds: %v", res.Err)
	admitAt := store.opIndex("AdmitJournalRow")
	require.GreaterOrEqual(t, admitAt, 0, "the submit ran the admission")
	assert.Less(t, bindAt, admitAt,
		"the durable binding is written before the first admission, not merely somewhere in the log")
}

func TestStartReverifiesBinding(t *testing.T) {
	const chat = int64(8601)
	const uuid = "ep-blocked-start"
	repo := openRepoAt(t, filepath.Join(t.TempDir(), "reverify.db"))
	t.Cleanup(repo.Close)
	store := &swapStore{JournalStore: repo}
	eng := newFakeEngine(store, map[string]int64{uuid: chat})

	svc, err := NewService(eng, store, testLimits(), fastCfg(1), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.NoError(t, err, "construction binds the empty namespace")
	t.Cleanup(func() { require.NoError(t, svc.Close()) })

	putPendingRow(t, repo, chat, uuid, 1, nil)
	eng.scripts[uuid] = successScript()

	other := testTargetRecord()
	other.Provider = "neo4j"
	other.Endpoint = "bolt://127.0.0.1:7687"
	other.Routing = "bolt-group-partitions.v1"
	store.swapTo(other)

	err = svc.Start(t.Context())
	require.Error(t, err, "a binding that changed after construction refuses startup")
	assert.Contains(t, err.Error(), "changed after this service was constructed")
	assert.Contains(t, err.Error(), "the scheduler was not launched")
	assert.Zero(t, eng.entryCount(), "the retained pending row is never dispatched")
	require.Never(t, func() bool { return eng.entryCount() > 0 }, 150*time.Millisecond, 10*time.Millisecond,
		"no dispatch happens later either: the refused startup launches no scheduler")

	// The once-guard was reset: once the store serves the bound record
	// again, the service starts and dispatches the row.
	store.mu.Lock()
	store.swapped = false
	store.mu.Unlock()
	require.NoError(t, svc.Start(t.Context()))
	require.Eventually(t, func() bool { return eng.entryCount() == 1 }, 3*time.Second, 5*time.Millisecond)
}

func TestStartReverifiesBindingUnreadableRecord(t *testing.T) {
	repo := openRepoAt(t, filepath.Join(t.TempDir(), "reverify-corrupt.db"))
	t.Cleanup(repo.Close)
	store := &swapStore{JournalStore: repo}
	eng := newFakeEngine(store, map[string]int64{})

	svc, err := NewService(eng, store, testLimits(), fastCfg(1), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, svc.Close()) })

	overwriteTargetRecord(t, repo, []byte("not a binding"))
	err = svc.Start(t.Context())
	require.Error(t, err, "an unreadable binding refuses startup")
	assert.Contains(t, err.Error(), "could not be read")
	assert.Contains(t, err.Error(), "the scheduler was not launched")
}

// TestTargetComparisonIsExactField pins the comparison itself: no
// normalization, no alias equivalence, no timestamp influence.
func TestTargetComparisonIsExactField(t *testing.T) {
	base := testTargetRecord()
	assert.True(t, targetsMatch(base, testTargetIdentity()))

	id := testTargetIdentity()
	id.Endpoint = "bolt://localhost:7687"
	assert.False(t, targetsMatch(base, id), "host aliases are never assumed equivalent")

	id = testTargetIdentity()
	id.Endpoint = "bolt://127.0.0.1:7687"
	assert.False(t, targetsMatch(base, id), "a scheme difference is a mismatch")

	id = testTargetIdentity()
	id.Routing = "bolt-group-partitions.v1"
	assert.False(t, targetsMatch(base, id), "a routing-scheme change is a mismatch")

	other := base
	other.CreatedAt = base.CreatedAt.Add(time.Hour)
	other.UpdatedAt = base.UpdatedAt.Add(time.Hour)
	assert.True(t, targetRecordsEqual(base, other), "timestamps never decide identity")

	other.Provider = "memgraph"
	assert.False(t, targetRecordsEqual(base, other))
}

// TestBindingErrorsCarryNoCredentials proves the operator-facing text
// never echoes endpoint userinfo even when a caller supplies it.
func TestBindingErrorsCarryNoCredentials(t *testing.T) {
	repo := openRepoAt(t, filepath.Join(t.TempDir(), "creds.db"))
	t.Cleanup(repo.Close)
	bindTestTarget(t, repo)
	eng := newFakeEngine(repo, map[string]int64{})

	configured := testTargetIdentity()
	configured.Endpoint = "bolt://svc:hunter2@127.0.0.1:7687"
	_, err := NewService(eng, repo, testLimits(), fastCfg(1), ServiceOptions{Repo: repo, Target: configured})
	require.Error(t, err)
	assert.NotContains(t, err.Error(), "hunter2", "the endpoint userinfo never reaches the operator error")
	assert.Contains(t, err.Error(), "127.0.0.1:7687")
}

// TestNamespaceSafelyDrainedStoreErrorIsNotDrained proves a store failure
// is never guessed into a bind.
func TestNamespaceSafelyDrainedStoreErrorIsNotDrained(t *testing.T) {
	repo := openRepoAt(t, filepath.Join(t.TempDir(), "scan-error.db"))
	t.Cleanup(repo.Close)
	failing := &globalScanFailingStore{JournalStore: repo, err: errors.New("scripted scan failure")}

	drained, unresolved, err := namespaceSafelyDrained(failing)
	require.Error(t, err, "a scan error surfaces to the caller")
	assert.False(t, drained)
	assert.Zero(t, unresolved)

	eng := newFakeEngine(failing, map[string]int64{})
	_, err = NewService(eng, failing, testLimits(), fastCfg(1), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.Error(t, err, "an unreadable journal is not a bind basis")
	assert.True(t, strings.Contains(err.Error(), "could not be read"), "got %v", err)
	assert.Nil(t, rawTargetRecord(t, repo))
	assert.Zero(t, eng.entryCount())
}
