package tgrouter

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
	tele "gopkg.in/telebot.v4"
)

// The foundation tests of this file pass synthetic explicit lists or
// explicit temp paths: nothing registers commands into the process-global
// registry. The seeding-pass section additionally mutates the
// menuInventoryPath package var through withMenuInventoryPath, which rules
// out parallel test runs for every helper driving registerHandlers.

func TestComputeMenuDesiredState_DefaultFromPublicList(t *testing.T) {
	public := []menuCommand{
		{Command: "compact", Description: "Compress the chat context now (archives history)"},
		{Command: "cleanup_context", Description: "Summarize the whole chat context into a fresh summary (archives all history)"},
	}
	full := slices.Concat(public, []menuCommand{{Command: "ping", Description: "Health probe (admin only)"}})

	state := computeMenuDesiredState(public, full, nil, nil)

	assert.Equal(t, public, state.Default)
	assert.Empty(t, state.AdminScopes)
	assert.Equal(t, full, state.Full)
}

func TestComputeMenuDesiredState_EmptyPublicList_DefaultNil(t *testing.T) {
	full := []menuCommand{{Command: "ping", Description: "Health probe (admin only)"}}

	for _, public := range [][]menuCommand{nil, {}} {
		state := computeMenuDesiredState(public, full, []int64{7}, []int64{-3})
		assert.Nil(t, state.Default, "an empty public list must signal delete-default, not an empty set")
	}
}

func TestComputeMenuDesiredState_AdminScopes_OrderedAndDeduped(t *testing.T) {
	public := []menuCommand{{Command: "compact", Description: "first"}}
	full := slices.Concat(public, []menuCommand{{Command: "ping", Description: "second"}})

	state := computeMenuDesiredState(public, full, []int64{7, 1, 7}, []int64{-3, -3})

	want := []menuScope{
		{Kind: menuScopeChat, ChatID: 1},
		{Kind: menuScopeChat, ChatID: 7},
		{Kind: menuScopeChatMember, ChatID: -3, UserID: 1},
		{Kind: menuScopeChatMember, ChatID: -3, UserID: 7},
	}
	assert.Equal(t, want, state.AdminScopes)
	assert.Equal(t, full, state.Full)
}

func TestComputeMenuDesiredState_EmptyAdminIDs_NoAdminScopes(t *testing.T) {
	public := []menuCommand{{Command: "compact", Description: "first"}}
	full := slices.Concat(public, []menuCommand{{Command: "ping", Description: "second"}})

	for _, admins := range [][]int64{nil, {}} {
		state := computeMenuDesiredState(public, full, admins, []int64{-3})
		assert.Empty(t, state.AdminScopes, "no admin IDs means no admin scopes, even with groups present")
	}
}

func TestComputeMenuDesiredState_EmptyAdminCommandSet_NoAdminScopes(t *testing.T) {
	list := []menuCommand{
		{Command: "compact", Description: "first"},
		{Command: "cleanup_context", Description: "second"},
	}

	state := computeMenuDesiredState(list, list, []int64{7}, []int64{-3})

	assert.Empty(t, state.AdminScopes, "an empty admin command set means no admin scopes, even with admins present")
	assert.Equal(t, list, state.Default)
}

func TestComputeMenuDesiredState_EmptyGroups_PrivateOnly(t *testing.T) {
	public := []menuCommand{{Command: "compact", Description: "first"}}
	full := slices.Concat(public, []menuCommand{{Command: "ping", Description: "second"}})

	state := computeMenuDesiredState(public, full, []int64{7, 1}, nil)

	want := []menuScope{
		{Kind: menuScopeChat, ChatID: 1},
		{Kind: menuScopeChat, ChatID: 7},
	}
	assert.Equal(t, want, state.AdminScopes)
}

func TestMenuContentHash_CanonicalShape(t *testing.T) {
	list := []menuCommand{
		{Command: "compact", Description: "Compress the chat context now (archives history)"},
		{Command: "ping", Description: "Health probe (admin only)"},
	}
	payload, err := json.Marshal(list)
	require.NoError(t, err)
	sum := sha256.Sum256(payload)
	want := hex.EncodeToString(sum[:])

	assert.Equal(t, want, menuContentHash(list))
	assert.Equal(t, menuContentHash(list), menuContentHash(list))
}

func TestMenuContentHash_OrderSensitive(t *testing.T) {
	a := []menuCommand{
		{Command: "compact", Description: "first"},
		{Command: "ping", Description: "second"},
	}
	b := []menuCommand{
		{Command: "ping", Description: "second"},
		{Command: "compact", Description: "first"},
	}

	assert.NotEqual(t, menuContentHash(a), menuContentHash(b))
	assert.Equal(t, menuContentHash(nil), menuContentHash([]menuCommand{}))
}

func TestMenuScope_MapKeyAndString(t *testing.T) {
	scopes := []menuScope{
		{Kind: menuScopeDefault},
		{Kind: menuScopeChat, ChatID: 7},
		{Kind: menuScopeChat, ChatID: 9},
		{Kind: menuScopeChatMember, ChatID: -3, UserID: 7},
		{Kind: menuScopeChatMember, ChatID: -3, UserID: 9},
	}
	seen := make(map[menuScope]struct{})
	for _, scope := range scopes {
		seen[scope] = struct{}{}
	}
	assert.Len(t, seen, len(scopes), "distinct kinds/IDs must be distinct map keys")

	seen[scopes[1]] = struct{}{}
	assert.Len(t, seen, len(scopes), "equal values must collide onto one key")

	rendered := scopes[3].String()
	assert.Contains(t, rendered, "chat_member")
	assert.Contains(t, rendered, "-3")
	assert.Contains(t, rendered, "7")
}

func TestMenuInventory_RoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "inv.json")
	confirmedScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	markerScope := menuScope{Kind: menuScopeChatMember, ChatID: -3, UserID: 7}
	inv := emptyMenuInventory(42)
	inv.Entries[confirmedScope] = menuScopeEntry{Scope: confirmedScope, Hash: "abc123"}
	inv.Entries[markerScope] = menuScopeEntry{Scope: markerScope, Unknown: true}
	require.NoError(t, saveMenuInventory(path, inv))

	loaded := loadMenuInventory(path, 42)
	assert.Equal(t, int64(42), loaded.BotID)
	assert.Len(t, loaded.Entries, 2)

	confirmed, ok := loaded.entry(confirmedScope)
	require.True(t, ok)
	assert.Equal(t, "abc123", confirmed.Hash)
	assert.False(t, confirmed.Unknown)

	marker, ok := loaded.entry(markerScope)
	require.True(t, ok)
	assert.True(t, marker.Unknown)
	assert.Empty(t, marker.Hash)
}

func TestLoadMenuInventory_MissingFile_Empty(t *testing.T) {
	inv := loadMenuInventory(filepath.Join(t.TempDir(), "absent.json"), 5)

	assert.Equal(t, int64(5), inv.BotID)
	assert.NotNil(t, inv.Entries)
	assert.Empty(t, inv.Entries)
}

func TestLoadMenuInventory_CorruptFile_Empty(t *testing.T) {
	path := filepath.Join(t.TempDir(), "inv.json")
	require.NoError(t, os.WriteFile(path, []byte("{not json"), 0o600))

	inv := loadMenuInventory(path, 5)

	assert.NotNil(t, inv.Entries)
	assert.Empty(t, inv.Entries)
}

func TestLoadMenuInventory_UnknownVersion_Empty(t *testing.T) {
	path := filepath.Join(t.TempDir(), "inv.json")
	data, err := json.Marshal(menuInventoryFile{
		Version: 2,
		BotID:   5,
		// One foreign entry: with an empty file, deleting the version
		// guard would still pass this test vacuously.
		Entries: []menuScopeEntry{{Scope: menuScope{Kind: menuScopeChat, ChatID: 7}, Hash: "foreign"}},
	})
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(path, data, 0o600))

	inv := loadMenuInventory(path, 5)

	assert.NotNil(t, inv.Entries)
	assert.Empty(t, inv.Entries)
}

func TestLoadMenuInventory_BotIDMismatch_Empty(t *testing.T) {
	path := filepath.Join(t.TempDir(), "inv.json")
	data, err := json.Marshal(menuInventoryFile{
		Version: menuInventoryVersion,
		BotID:   42,
		// One foreign entry: with an empty file, deleting the identity
		// guard would still pass this test vacuously.
		Entries: []menuScopeEntry{{Scope: menuScope{Kind: menuScopeChat, ChatID: 7}, Hash: "foreign"}},
	})
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(path, data, 0o600))

	inv := loadMenuInventory(path, 999)

	assert.NotNil(t, inv.Entries)
	assert.Empty(t, inv.Entries)
	assert.Equal(t, int64(999), inv.BotID)
}

func TestSaveMenuInventory_AtomicNoTempLeftovers(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "admin_menu_scopes.json")
	chatMember := menuScope{Kind: menuScopeChatMember, ChatID: -3, UserID: 9}
	chat := menuScope{Kind: menuScopeChat, ChatID: 4}
	inv := emptyMenuInventory(11)
	inv.Entries[chatMember] = menuScopeEntry{Scope: chatMember, Hash: "h2"}
	inv.Entries[chat] = menuScopeEntry{Scope: chat, Hash: "h1"}
	require.NoError(t, saveMenuInventory(path, inv))

	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, entries, 1, "the directory must hold exactly the inventory file")
	assert.Equal(t, "admin_menu_scopes.json", entries[0].Name())

	data, err := os.ReadFile(path)
	require.NoError(t, err)
	var file menuInventoryFile
	require.NoError(t, json.Unmarshal(data, &file))
	assert.Equal(t, menuInventoryVersion, file.Version)
	assert.Equal(t, int64(11), file.BotID)
	require.Len(t, file.Entries, 2)
	assert.Equal(t, chat, file.Entries[0].Scope, "entries must be sorted by kind, then chat ID, then user ID")
	assert.Equal(t, chatMember, file.Entries[1].Scope)
}

func TestSaveMenuInventory_WriteFailure_PreviousFileIntact(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("running as root: chmod 0o500 cannot restrict directory writes, so the write-failure path is untestable")
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "admin_menu_scopes.json")
	first := emptyMenuInventory(21)
	firstScope := menuScope{Kind: menuScopeChat, ChatID: 4}
	first.Entries[firstScope] = menuScopeEntry{Scope: firstScope, Hash: "original"}
	require.NoError(t, saveMenuInventory(path, first))
	before, err := os.ReadFile(path)
	require.NoError(t, err)

	t.Cleanup(func() {
		require.NoError(t, os.Chmod(dir, 0o700))
	})
	require.NoError(t, os.Chmod(dir, 0o500))

	second := emptyMenuInventory(21)
	secondScope := menuScope{Kind: menuScopeChat, ChatID: 5}
	second.Entries[secondScope] = menuScopeEntry{Scope: secondScope, Hash: "second"}
	assert.Error(t, saveMenuInventory(path, second))

	after, err := os.ReadFile(path)
	require.NoError(t, err)
	assert.Equal(t, before, after, "a failed save must leave the previous file content unchanged")

	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, entries, 1, "a failed save must leave no temp file behind")
	assert.Equal(t, "admin_menu_scopes.json", entries[0].Name())
}

func TestMenuRealSleeper_CtxCancel_ReturnsFalse(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	assert.False(t, menuRealSleeper(ctx, 10*time.Second))

	assert.True(t, menuRealSleeper(t.Context(), time.Millisecond))
}

// withMenuInventoryPath points the inventory path at a temp file for one
// test, mirroring withImagesDir. Mutating the package variable rules out
// parallel test runs.
func withMenuInventoryPath(t *testing.T) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "admin_menu_scopes.json")
	orig := menuInventoryPath
	menuInventoryPath = path
	t.Cleanup(func() { menuInventoryPath = orig })
}

// recordedMenuSet is one observed set call.
type recordedMenuSet struct {
	cmds  []menuCommand
	scope menuScope
}

// menuCallEvent is one uploader call in arrival order, for order-sensitive
// assertions across sets and deletes.
type menuCallEvent struct {
	op    string // "set" or "delete"
	scope menuScope
}

// fakeMenuUploader records sets and deletes in order; per-scope error
// queues pop one error per call, so retry attempt counts are directly
// assertable.
type fakeMenuUploader struct {
	mu      sync.Mutex
	sets    []recordedMenuSet
	deletes []menuScope
	events  []menuCallEvent
	setFail map[menuScope][]error
	delFail map[menuScope][]error
}

func newFakeMenuUploader() *fakeMenuUploader {
	return &fakeMenuUploader{
		setFail: make(map[menuScope][]error),
		delFail: make(map[menuScope][]error),
	}
}

func (u *fakeMenuUploader) SetCommands(cmds []menuCommand, scope menuScope) error {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.sets = append(u.sets, recordedMenuSet{cmds: slices.Clone(cmds), scope: scope})
	u.events = append(u.events, menuCallEvent{op: "set", scope: scope})
	if queue := u.setFail[scope]; len(queue) > 0 {
		u.setFail[scope] = queue[1:]
		return queue[0]
	}
	return nil
}

func (u *fakeMenuUploader) DeleteCommands(scope menuScope) error {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.deletes = append(u.deletes, scope)
	u.events = append(u.events, menuCallEvent{op: "delete", scope: scope})
	if queue := u.delFail[scope]; len(queue) > 0 {
		u.delFail[scope] = queue[1:]
		return queue[0]
	}
	return nil
}

func (u *fakeMenuUploader) setsSnapshot() []recordedMenuSet {
	u.mu.Lock()
	defer u.mu.Unlock()
	return append([]recordedMenuSet(nil), u.sets...)
}

func (u *fakeMenuUploader) deletesSnapshot() []menuScope {
	u.mu.Lock()
	defer u.mu.Unlock()
	return append([]menuScope(nil), u.deletes...)
}

func (u *fakeMenuUploader) eventsSnapshot() []menuCallEvent {
	u.mu.Lock()
	defer u.mu.Unlock()
	return append([]menuCallEvent(nil), u.events...)
}

func (u *fakeMenuUploader) setAttempts(scope menuScope) int {
	u.mu.Lock()
	defer u.mu.Unlock()
	count := 0
	for _, set := range u.sets {
		if set.scope == scope {
			count++
		}
	}
	return count
}

func (u *fakeMenuUploader) deleteAttempts(scope menuScope) int {
	u.mu.Lock()
	defer u.mu.Unlock()
	count := 0
	for _, deleted := range u.deletes {
		if deleted == scope {
			count++
		}
	}
	return count
}

// failOnce queues exactly one failing call.
func failOnce(err error) []error { return []error{err} }

// failAlways queues enough copies for every call sequence one pass can
// issue (a set exhausts its budget at three attempts).
func failAlways(err error) []error {
	return []error{err, err, err, err, err, err, err, err}
}

// recordingMenuSleeper appends every requested duration and returns true
// immediately: the pass is synchronous, so real sleeps would stall tests.
type recordingMenuSleeper struct {
	mu    sync.Mutex
	waits []time.Duration
}

func (s *recordingMenuSleeper) sleep(_ context.Context, d time.Duration) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.waits = append(s.waits, d)
	return true
}

func (s *recordingMenuSleeper) waitsSnapshot() []time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]time.Duration(nil), s.waits...)
}

// steppingClock returns the current time, then advances a fixed step per
// call, so a test walks the pass deadline deterministically without any
// real waiting.
type steppingClock struct {
	mu   sync.Mutex
	now  time.Time
	step time.Duration
}

func (c *steppingClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	current := c.now
	c.now = c.now.Add(c.step)
	return current
}

// menuPassFixture bundles the fakes and fresh parameters for one pass test.
type menuPassFixture struct {
	uploader *fakeMenuUploader
	sleeper  *recordingMenuSleeper
	params   menuPassParams
}

// newMenuPassFixture builds fresh parameters against recording fakes: a
// temp-dir inventory path, a fixed bot identity, and an injected sleeper.
// The clock stays nil (production time.Now) unless a test replaces it.
func newMenuPassFixture(t *testing.T, adminIDs, groupIDs []int64) *menuPassFixture {
	t.Helper()
	f := &menuPassFixture{
		uploader: newFakeMenuUploader(),
		sleeper:  &recordingMenuSleeper{},
	}
	f.params = menuPassParams{
		AdminIDs: adminIDs,
		GroupIDs: groupIDs,
		BotID:    501,
		Uploader: f.uploader,
		Path:     filepath.Join(t.TempDir(), "admin_menu_scopes.json"),
		Sleeper:  f.sleeper.sleep,
	}
	return f
}

// writeMenuInventoryFile writes an exact on-disk inventory document.
func writeMenuInventoryFile(t *testing.T, path string, file menuInventoryFile) {
	t.Helper()
	data, err := json.Marshal(file)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(path, data, 0o600))
}

// readMenuInventoryFile reads back the on-disk inventory document.
func readMenuInventoryFile(t *testing.T, path string) menuInventoryFile {
	t.Helper()
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	var file menuInventoryFile
	require.NoError(t, json.Unmarshal(data, &file))
	return file
}

// writeConfirmedInventory persists confirmed entries for the given scopes
// derived from the live registry views.
func writeConfirmedInventory(t *testing.T, f *menuPassFixture, scopes []menuScope) {
	t.Helper()
	publicHash := menuContentHash(menuCommands(false))
	fullHash := menuContentHash(menuCommands(true))
	inv := emptyMenuInventory(f.params.BotID)
	for _, scope := range scopes {
		hash := fullHash
		if scope.Kind == menuScopeDefault {
			hash = publicHash
		}
		inv.Entries[scope] = menuScopeEntry{Scope: scope, Hash: hash}
	}
	require.NoError(t, saveMenuInventory(f.params.Path, inv))
}

func TestRunMenuPass_FirstRun_SeedsAllScopes(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, []int64{-2})

	result := runMenuPass(t.Context(), f.params)

	want := []menuScope{
		{Kind: menuScopeDefault},
		{Kind: menuScopeChat, ChatID: 7},
		{Kind: menuScopeChatMember, ChatID: -2, UserID: 7},
	}
	sets := f.uploader.setsSnapshot()
	require.Len(t, sets, 3)
	for i, scope := range want {
		assert.Equal(t, scope, sets[i].scope, "set order must be default, chat, then chat_member")
	}
	assert.Equal(t, menuCommands(false), sets[0].cmds, "the default scope carries the public list")
	assert.Equal(t, menuCommands(true), sets[1].cmds, "admin scopes carry the full list")
	assert.Equal(t, menuCommands(true), sets[2].cmds, "admin scopes carry the full list")
	assert.Empty(t, f.uploader.deletesSnapshot())
	assert.Empty(t, f.sleeper.waitsSnapshot())
	assert.Equal(t, menuPassResult{Seeded: 3}, result)

	inv := loadMenuInventory(f.params.Path, f.params.BotID)
	for _, scope := range want {
		entry, ok := inv.entry(scope)
		require.True(t, ok, "each seeded scope must persist an entry: %s", scope)
		assert.False(t, entry.Unknown)
	}
}

func TestRunMenuPass_UnchangedRestart_ZeroCalls(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, []int64{-2})
	require.Equal(t, menuPassResult{Seeded: 3}, runMenuPass(t.Context(), f.params))

	second := newFakeMenuUploader()
	params := f.params
	params.Uploader = second

	result := runMenuPass(t.Context(), params)

	assert.Empty(t, second.setsSnapshot(), "an all-confirmed restart must issue zero set calls")
	assert.Empty(t, second.deletesSnapshot(), "an all-confirmed restart must issue zero delete calls")
	assert.Equal(t, menuPassResult{Skipped: 3}, result)
}

func TestRunMenuPass_MarkerEntry_RetriedNextRun(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, []int64{-2})
	chatScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	f.uploader.setFail[chatScope] = failAlways(errors.New("telegram: bad request (400)"))
	require.Equal(t, menuPassResult{Seeded: 2, Failed: 1, FailedScopes: []menuScope{chatScope}},
		runMenuPass(t.Context(), f.params))

	second := newFakeMenuUploader()
	params := f.params
	params.Uploader = second

	result := runMenuPass(t.Context(), params)

	sets := second.setsSnapshot()
	require.Len(t, sets, 1, "only the marker-marked scope may be retried")
	assert.Equal(t, chatScope, sets[0].scope)
	assert.Equal(t, menuPassResult{Seeded: 1, Skipped: 2}, result)
}

func TestRunMenuPass_MarkerEntry_RemovalStillDeletes(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, nil)
	chatScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	f.uploader.setFail[chatScope] = failAlways(errors.New("telegram: bad request (400)"))
	runMenuPass(t.Context(), f.params) // leaves a marker entry for chat(7)

	second := newFakeMenuUploader()
	params := f.params
	params.Uploader = second
	params.AdminIDs = nil

	result := runMenuPass(t.Context(), params)

	deletes := second.deletesSnapshot()
	require.Len(t, deletes, 1)
	assert.Equal(t, chatScope, deletes[0], "a marker on a now-undesired scope must still drive its deletion")
	assert.Equal(t, menuPassResult{Skipped: 1, Deleted: 1}, result)
}

func TestRunMenuPass_ExtraEntry_Deleted(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, nil)
	staleScope := menuScope{Kind: menuScopeChatMember, ChatID: -2, UserID: 7}
	writeConfirmedInventory(t, f, []menuScope{
		{Kind: menuScopeDefault},
		{Kind: menuScopeChat, ChatID: 7},
		staleScope, // confirmed but not desired: groups are empty
	})

	result := runMenuPass(t.Context(), f.params)

	deletes := f.uploader.deletesSnapshot()
	require.Len(t, deletes, 1)
	assert.Equal(t, staleScope, deletes[0])
	assert.Empty(t, f.uploader.setsSnapshot(), "every desired scope is confirmed; zero sets expected")
	assert.Equal(t, menuPassResult{Skipped: 2, Deleted: 1}, result)
}

func TestRunMenuPass_EmptyPublicList_OnlyUnconditionalDefaultDelete(t *testing.T) {
	fullList := []menuCommand{{Command: "ping", Description: "Health probe (admin only)"}}
	adminScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	defaultScope := menuScope{Kind: menuScopeDefault}
	// An empty public list cannot be expressed as a set, so the default
	// scope must be deleted unconditionally - whatever the inventory says.
	runCase := func(t *testing.T, seedFile func(path string)) {
		t.Helper()
		f := newMenuPassFixture(t, nil, nil)
		seedFile(f.params.Path)
		params := menuPassParams{
			AdminIDs: []int64{7},
			BotID:    f.params.BotID,
			Uploader: f.uploader,
			Path:     f.params.Path,
			Sleeper:  f.sleeper.sleep,
			Desired: &menuDesiredState{
				AdminScopes: []menuScope{adminScope},
				Full:        fullList,
			},
		}

		result := runMenuPass(t.Context(), params)

		deletes := f.uploader.deletesSnapshot()
		require.Len(t, deletes, 1, "exactly the default-scope delete must fire")
		assert.Equal(t, defaultScope, deletes[0])
		sets := f.uploader.setsSnapshot()
		require.Len(t, sets, 1, "the admin set must still fire")
		assert.Equal(t, adminScope, sets[0].scope)
		for _, set := range sets {
			assert.NotEmpty(t, set.cmds, "no set call may ever carry an empty command list")
		}
		assert.Equal(t, menuPassResult{Seeded: 1, Deleted: 1}, result)
	}
	t.Run("fresh path", func(t *testing.T) {
		runCase(t, func(string) {})
	})
	t.Run("corrupt file", func(t *testing.T) {
		runCase(t, func(path string) {
			require.NoError(t, os.WriteFile(path, []byte("{not json"), 0o600))
		})
	})
	t.Run("foreign bot file", func(t *testing.T) {
		runCase(t, func(path string) {
			writeMenuInventoryFile(t, path, menuInventoryFile{
				Version: menuInventoryVersion,
				BotID:   42,
				Entries: []menuScopeEntry{{Scope: menuScope{Kind: menuScopeChat, ChatID: 5}, Hash: "foreign"}},
			})
		})
	})
}

func TestRunMenuPass_DescriptionChange_OnlyAffectedScopes(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, []int64{-2})
	changedScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	inv := emptyMenuInventory(f.params.BotID)
	inv.Entries[menuScope{Kind: menuScopeDefault}] = menuScopeEntry{
		Scope: menuScope{Kind: menuScopeDefault}, Hash: menuContentHash(menuCommands(false)),
	}
	inv.Entries[changedScope] = menuScopeEntry{Scope: changedScope, Hash: "stale"}
	memberScope := menuScope{Kind: menuScopeChatMember, ChatID: -2, UserID: 7}
	inv.Entries[memberScope] = menuScopeEntry{Scope: memberScope, Hash: menuContentHash(menuCommands(true))}
	require.NoError(t, saveMenuInventory(f.params.Path, inv))

	result := runMenuPass(t.Context(), f.params)

	sets := f.uploader.setsSnapshot()
	require.Len(t, sets, 1, "only the hash-changed scope may be re-set")
	assert.Equal(t, changedScope, sets[0].scope)
	assert.Empty(t, f.uploader.deletesSnapshot())
	assert.Equal(t, menuPassResult{Seeded: 1, Skipped: 2}, result)
}

func TestRunMenuPass_RemovedAdmin_ExactDeletions(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7, 8}, []int64{-2})
	require.Equal(t, menuPassResult{Seeded: 5}, runMenuPass(t.Context(), f.params))

	second := newFakeMenuUploader()
	params := f.params
	params.Uploader = second
	params.AdminIDs = []int64{7}

	result := runMenuPass(t.Context(), params)

	want := []menuScope{
		{Kind: menuScopeChat, ChatID: 8},
		{Kind: menuScopeChatMember, ChatID: -2, UserID: 8},
	}
	assert.Equal(t, want, second.deletesSnapshot(), "exactly the removed admin's scopes must be deleted")
	assert.Empty(t, second.setsSnapshot(), "every remaining scope is confirmed; zero sets expected")
	assert.Equal(t, menuPassResult{Skipped: 3, Deleted: 2}, result)
}

func TestRunMenuPass_DeletionsRunLast(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, nil)
	fullHash := menuContentHash(menuCommands(true))
	inv := emptyMenuInventory(f.params.BotID)
	inv.Entries[menuScope{Kind: menuScopeDefault}] = menuScopeEntry{
		Scope: menuScope{Kind: menuScopeDefault}, Hash: "stale-default", // changed: must be re-set
	}
	chatScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	inv.Entries[chatScope] = menuScopeEntry{Scope: chatScope, Hash: fullHash} // confirmed
	staleScope := menuScope{Kind: menuScopeChat, ChatID: 9}
	inv.Entries[staleScope] = menuScopeEntry{Scope: staleScope, Hash: fullHash} // undesired
	require.NoError(t, saveMenuInventory(f.params.Path, inv))

	runMenuPass(t.Context(), f.params)

	events := f.uploader.eventsSnapshot()
	require.Len(t, events, 2)
	assert.Equal(t, "set", events[0].op, "every set must run before any delete")
	assert.Equal(t, menuScope{Kind: menuScopeDefault}, events[0].scope)
	assert.Equal(t, "delete", events[1].op)
	assert.Equal(t, staleScope, events[1].scope)
}

func TestRunMenuPass_EmptyAdminSet_NoAdminScopes_CleansOld(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, []int64{-2})
	require.Equal(t, menuPassResult{Seeded: 3}, runMenuPass(t.Context(), f.params))

	second := newFakeMenuUploader()
	params := f.params
	params.Uploader = second
	params.AdminIDs = nil

	result := runMenuPass(t.Context(), params)

	assert.Empty(t, second.setsSnapshot(), "no admin IDs means no admin scopes, so no admin sets")
	want := []menuScope{
		{Kind: menuScopeChat, ChatID: 7},
		{Kind: menuScopeChatMember, ChatID: -2, UserID: 7},
	}
	assert.Equal(t, want, second.deletesSnapshot(), "all previously seeded admin scopes must be cleaned")
	assert.Equal(t, menuPassResult{Skipped: 1, Deleted: 2}, result)
}

func TestRunMenuPass_FailedSet_RecordsMarker(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, []int64{-2})
	chatScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	f.uploader.setFail[chatScope] = failAlways(errors.New("telegram: bad request (400)"))

	result := runMenuPass(t.Context(), f.params)

	assert.Equal(t, 3, f.uploader.setAttempts(chatScope), "a failing set must consume exactly its three attempts")
	inv := loadMenuInventory(f.params.Path, f.params.BotID)
	entry, ok := inv.entry(chatScope)
	require.True(t, ok, "a failed set must leave a marker, never a silent omission")
	assert.True(t, entry.Unknown)
	assert.Empty(t, entry.Hash)
	assert.Equal(t, []menuScope{chatScope}, result.FailedScopes)
	assert.Equal(t, menuPassResult{Seeded: 2, Failed: 1, FailedScopes: []menuScope{chatScope}}, result)
}

func TestRunMenuPass_FailedDelete_SingleAttempt_EntryKept(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, nil)
	fullHash := menuContentHash(menuCommands(true))
	inv := emptyMenuInventory(f.params.BotID)
	inv.Entries[menuScope{Kind: menuScopeDefault}] = menuScopeEntry{
		Scope: menuScope{Kind: menuScopeDefault}, Hash: menuContentHash(menuCommands(false)),
	}
	chatScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	inv.Entries[chatScope] = menuScopeEntry{Scope: chatScope, Hash: fullHash}
	staleScope := menuScope{Kind: menuScopeChat, ChatID: 9}
	inv.Entries[staleScope] = menuScopeEntry{Scope: staleScope, Hash: fullHash}
	require.NoError(t, saveMenuInventory(f.params.Path, inv))
	// A flood-class delete failure pins the single-attempt rule under BOTH
	// error classes, not just the generic one.
	f.uploader.delFail[staleScope] = failAlways(tele.FloodError{RetryAfter: 5})

	result := runMenuPass(t.Context(), f.params)

	assert.Equal(t, 1, f.uploader.deleteAttempts(staleScope), "a deletion must stay single-attempt even under flood")
	inv = loadMenuInventory(f.params.Path, f.params.BotID)
	entry, ok := inv.entry(staleScope)
	require.True(t, ok, "a failed deletion must keep its entry for the next restart")
	assert.Equal(t, fullHash, entry.Hash)
	assert.False(t, entry.Unknown)
	assert.Equal(t, menuPassResult{Skipped: 2, Failed: 1, FailedScopes: []menuScope{staleScope}}, result)
}

func TestRunMenuPass_Flood_WaitsRetryAfter(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, nil)
	chatScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	f.uploader.setFail[chatScope] = failOnce(tele.FloodError{RetryAfter: 2})

	result := runMenuPass(t.Context(), f.params)

	assert.Equal(t, 2, f.uploader.setAttempts(chatScope), "one flood failure then success")
	assert.Equal(t, []time.Duration{2 * time.Second}, f.sleeper.waitsSnapshot(),
		"the sleeper must wait exactly the server retry-after")
	inv := loadMenuInventory(f.params.Path, f.params.BotID)
	entry, ok := inv.entry(chatScope)
	require.True(t, ok)
	assert.False(t, entry.Unknown)
	assert.Equal(t, menuContentHash(menuCommands(true)), entry.Hash)
	assert.Equal(t, menuPassResult{Seeded: 2}, result)
}

func TestRunMenuPass_FloodRetryAfter_AtCap_Waits(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, nil)
	chatScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	f.uploader.setFail[chatScope] = failOnce(tele.FloodError{RetryAfter: 30})

	result := runMenuPass(t.Context(), f.params)

	assert.Equal(t, 2, f.uploader.setAttempts(chatScope), "a retry-after at exactly the cap is still honored")
	assert.Equal(t, []time.Duration{30 * time.Second}, f.sleeper.waitsSnapshot())
	inv := loadMenuInventory(f.params.Path, f.params.BotID)
	entry, ok := inv.entry(chatScope)
	require.True(t, ok)
	assert.False(t, entry.Unknown)
	assert.Equal(t, menuPassResult{Seeded: 2}, result)
}

func TestRunMenuPass_FloodRetryAfterOverCap_SkipsWithMarker(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, []int64{-2})
	chatScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	f.uploader.setFail[chatScope] = failAlways(tele.FloodError{RetryAfter: 31})

	result := runMenuPass(t.Context(), f.params)

	assert.Equal(t, 1, f.uploader.setAttempts(chatScope), "an over-cap retry-after must skip after the first attempt")
	assert.Empty(t, f.sleeper.waitsSnapshot(), "an over-cap retry-after must never be waited")
	inv := loadMenuInventory(f.params.Path, f.params.BotID)
	entry, ok := inv.entry(chatScope)
	require.True(t, ok)
	assert.True(t, entry.Unknown, "the skipped scope must carry a marker for the next restart")
	assert.Equal(t, menuPassResult{Seeded: 2, Failed: 1, FailedScopes: []menuScope{chatScope}}, result)
}

func TestRunMenuPass_OtherErrors_ThreeAttemptsBackoffBounds(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, nil)
	chatScope := menuScope{Kind: menuScopeChat, ChatID: 7}
	f.uploader.setFail[chatScope] = failAlways(errors.New("telegram: internal server error (500)"))

	result := runMenuPass(t.Context(), f.params)

	assert.Equal(t, 3, f.uploader.setAttempts(chatScope), "a generic error must consume exactly three attempts")
	assert.Equal(t, []time.Duration{time.Second, 2 * time.Second}, f.sleeper.waitsSnapshot(),
		"backoff waits must be exactly the base interval then its double")
	inv := loadMenuInventory(f.params.Path, f.params.BotID)
	entry, ok := inv.entry(chatScope)
	require.True(t, ok)
	assert.True(t, entry.Unknown)
	assert.Equal(t, menuPassResult{Seeded: 1, Failed: 1, FailedScopes: []menuScope{chatScope}}, result)
}

func TestRunMenuPass_DeadlineExceeded_RemainingSkippedWithMarkers(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, []int64{-2})
	fullHash := menuContentHash(menuCommands(true))
	inv := emptyMenuInventory(f.params.BotID)
	staleScope := menuScope{Kind: menuScopeChat, ChatID: 9}
	inv.Entries[staleScope] = menuScopeEntry{Scope: staleScope, Hash: fullHash}
	require.NoError(t, saveMenuInventory(f.params.Path, inv))
	// Step 61s per clock read: the deadline lands at t0+120s, so the first
	// proceed passes and the second already exceeds it.
	clock := &steppingClock{now: time.Unix(0, 0), step: 61 * time.Second}
	f.params.Clock = clock.Now

	result := runMenuPass(t.Context(), f.params)

	sets := f.uploader.setsSnapshot()
	require.Len(t, sets, 1, "only the first operation may run before the deadline")
	assert.Equal(t, menuScope{Kind: menuScopeDefault}, sets[0].scope)
	assert.Empty(t, f.uploader.deletesSnapshot(), "deadline-skipped deletions keep their entries unattempted")
	assert.Empty(t, f.sleeper.waitsSnapshot(), "no wait may start after the deadline")
	inv = loadMenuInventory(f.params.Path, f.params.BotID)
	for _, scope := range []menuScope{
		{Kind: menuScopeChat, ChatID: 7},
		{Kind: menuScopeChatMember, ChatID: -2, UserID: 7},
	} {
		entry, ok := inv.entry(scope)
		require.True(t, ok, "deadline-skipped sets must leave markers: %s", scope)
		assert.True(t, entry.Unknown)
	}
	kept, ok := inv.entry(staleScope)
	require.True(t, ok, "the deadline-skipped deletion must keep its entry")
	assert.False(t, kept.Unknown)
	assert.Equal(t, fullHash, kept.Hash)
	assert.Equal(t, menuPassResult{Seeded: 1, Failed: 3, FailedScopes: []menuScope{
		{Kind: menuScopeChat, ChatID: 7},
		{Kind: menuScopeChatMember, ChatID: -2, UserID: 7},
		staleScope,
	}}, result)
}

func TestRunMenuPass_DuplicateIDs_SingleCallPerScope(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7, 7, 9}, []int64{-2, -2})

	result := runMenuPass(t.Context(), f.params)

	want := []menuScope{
		{Kind: menuScopeDefault},
		{Kind: menuScopeChat, ChatID: 7},
		{Kind: menuScopeChat, ChatID: 9},
		{Kind: menuScopeChatMember, ChatID: -2, UserID: 7},
		{Kind: menuScopeChatMember, ChatID: -2, UserID: 9},
	}
	sets := f.uploader.setsSnapshot()
	require.Len(t, sets, 5, "duplicate config IDs must not cause duplicate calls")
	for i, scope := range want {
		assert.Equal(t, scope, sets[i].scope)
	}
	assert.Equal(t, menuPassResult{Seeded: 5}, result)
}

func TestRunMenuPass_BotIDMismatch_FullReseed_NoCrossBotDeletes(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, nil)
	foreignScope := menuScope{Kind: menuScopeChat, ChatID: 5}
	writeMenuInventoryFile(t, f.params.Path, menuInventoryFile{
		Version: menuInventoryVersion,
		BotID:   42,
		Entries: []menuScopeEntry{{Scope: foreignScope, Hash: "foreign"}},
	})
	f.params.BotID = 999

	result := runMenuPass(t.Context(), f.params)

	sets := f.uploader.setsSnapshot()
	require.Len(t, sets, 2, "a foreign inventory must trigger a full re-seed for this bot")
	assert.Equal(t, menuScope{Kind: menuScopeDefault}, sets[0].scope)
	assert.Equal(t, menuScope{Kind: menuScopeChat, ChatID: 7}, sets[1].scope)
	assert.Empty(t, f.uploader.deletesSnapshot(), "no scope read from a foreign inventory may be deleted")
	file := readMenuInventoryFile(t, f.params.Path)
	assert.Equal(t, int64(999), file.BotID, "the rewritten inventory must carry this bot's identity")
	for _, entry := range file.Entries {
		assert.NotEqual(t, foreignScope, entry.Scope, "the foreign bot's entry must not be carried over")
	}
	assert.Equal(t, menuPassResult{Seeded: 2}, result)
}

func TestRunMenuPass_CorruptInventory_Reseeds(t *testing.T) {
	t.Run("garbage bytes", func(t *testing.T) {
		f := newMenuPassFixture(t, []int64{7}, nil)
		require.NoError(t, os.WriteFile(f.params.Path, []byte("{not json"), 0o600))

		result := runMenuPass(t.Context(), f.params)

		sets := f.uploader.setsSnapshot()
		require.Len(t, sets, 2, "a corrupt inventory must trigger a full re-seed")
		assert.Empty(t, f.uploader.deletesSnapshot())
		assert.Equal(t, menuPassResult{Seeded: 2}, result)
	})
	t.Run("unknown version", func(t *testing.T) {
		f := newMenuPassFixture(t, []int64{7}, nil)
		foreignScope := menuScope{Kind: menuScopeChat, ChatID: 5}
		writeMenuInventoryFile(t, f.params.Path, menuInventoryFile{
			Version: 2,
			BotID:   f.params.BotID,
			Entries: []menuScopeEntry{{Scope: foreignScope, Hash: "foreign"}},
		})

		result := runMenuPass(t.Context(), f.params)

		sets := f.uploader.setsSnapshot()
		require.Len(t, sets, 2, "an unknown format version must trigger a full re-seed")
		assert.Empty(t, f.uploader.deletesSnapshot(), "entries of an unparseable inventory must never be deleted")
		assert.Equal(t, menuPassResult{Seeded: 2}, result)
	})
}

func TestRunMenuPass_WriteFailure_WarnsAndContinues(t *testing.T) {
	t.Run("parent is a regular file", func(t *testing.T) {
		f := newMenuPassFixture(t, nil, nil)
		blocker := filepath.Join(t.TempDir(), "blocker")
		require.NoError(t, os.WriteFile(blocker, []byte("x"), 0o600))
		f.params.Path = filepath.Join(blocker, "admin_menu_scopes.json")

		result := runMenuPass(t.Context(), f.params)

		assert.Equal(t, menuPassResult{Seeded: 1}, result, "the pass completes and returns its result despite the write failure")
		assert.Len(t, f.uploader.setsSnapshot(), 1)
		info, err := os.Stat(blocker)
		require.NoError(t, err)
		assert.False(t, info.IsDir(), "the blocking file stays a regular file; nothing was created through it")
	})
	t.Run("path is a directory", func(t *testing.T) {
		f := newMenuPassFixture(t, nil, nil)
		dir := t.TempDir()
		invDir := filepath.Join(dir, "invdir")
		require.NoError(t, os.Mkdir(invDir, 0o700))
		f.params.Path = invDir

		result := runMenuPass(t.Context(), f.params)

		assert.Equal(t, menuPassResult{Seeded: 1}, result)
		entries, err := os.ReadDir(dir)
		require.NoError(t, err)
		require.Len(t, entries, 1, "no temp file residue may remain next to the inventory path")
		assert.Equal(t, "invdir", entries[0].Name())
		inside, err := os.ReadDir(invDir)
		require.NoError(t, err)
		assert.Empty(t, inside, "the directory at the inventory path stays untouched")
	})
}

func TestRunMenuPass_SummaryCounts(t *testing.T) {
	f := newMenuPassFixture(t, []int64{7}, []int64{-2})

	first := runMenuPass(t.Context(), f.params)
	assert.Equal(t, menuPassResult{Seeded: 3, Skipped: 0, Deleted: 0, Failed: 0}, first)

	second := newFakeMenuUploader()
	params := f.params
	params.Uploader = second
	secondRun := runMenuPass(t.Context(), params)
	assert.Equal(t, menuPassResult{Seeded: 0, Skipped: 3, Deleted: 0, Failed: 0}, secondRun)
}

// captureMenuLogs swaps the global logging singleton's underlying zap
// logger for an observer-backed one; restored on cleanup. The menu
// component fetches the logger at call time, so its records land in the
// observer. Tests using it must not run in parallel.
func captureMenuLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
}

// menuLogRecords returns the captured records at level whose component
// field equals the given value.
func menuLogRecords(logs *observer.ObservedLogs, level zapcore.Level, component string) []observer.LoggedEntry {
	var matched []observer.LoggedEntry
	for _, entry := range logs.All() {
		if entry.Level != level {
			continue
		}
		for _, field := range entry.Context {
			if field.Key == "component" && field.Type == zapcore.StringType && field.String == component {
				matched = append(matched, entry)
				break
			}
		}
	}
	return matched
}

// recordFields maps a record's fields by key.
func recordFields(entry observer.LoggedEntry) map[string]zap.Field {
	fields := make(map[string]zap.Field, len(entry.Context))
	for _, field := range entry.Context {
		fields[field.Key] = field
	}
	return fields
}

func TestRunMenuPass_AuditWarnings_Emitted(t *testing.T) {
	t.Run("corrupt inventory load warns", func(t *testing.T) {
		logs := captureMenuLogs(t)
		f := newMenuPassFixture(t, nil, nil)
		require.NoError(t, os.WriteFile(f.params.Path, []byte("{not json"), 0o600))
		runMenuPass(t.Context(), f.params)

		records := menuLogRecords(logs, zapcore.WarnLevel, "commandmenu")
		require.NotEmpty(t, records, "the corrupt inventory load warning must be emitted")
		fields := recordFields(records[0])
		require.Contains(t, fields, "path")
		assert.Equal(t, f.params.Path, fields["path"].String)
	})
	t.Run("bot id mismatch warns with identities", func(t *testing.T) {
		logs := captureMenuLogs(t)
		f := newMenuPassFixture(t, nil, nil)
		writeMenuInventoryFile(t, f.params.Path, menuInventoryFile{
			Version: menuInventoryVersion,
			BotID:   42,
			Entries: []menuScopeEntry{{Scope: menuScope{Kind: menuScopeChat, ChatID: 7}, Hash: "foreign"}},
		})
		runMenuPass(t.Context(), f.params)

		records := menuLogRecords(logs, zapcore.WarnLevel, "commandmenu")
		require.NotEmpty(t, records, "the identity mismatch warning must be emitted")
		fields := recordFields(records[0])
		require.Contains(t, fields, "bot_id")
		assert.Equal(t, int64(42), fields["bot_id"].Integer)
		require.Contains(t, fields, "expected_bot_id")
		assert.Equal(t, f.params.BotID, fields["expected_bot_id"].Integer)
		require.Contains(t, fields, "path")
	})
	t.Run("write failure warns and pass completes", func(t *testing.T) {
		logs := captureMenuLogs(t)
		f := newMenuPassFixture(t, nil, nil)
		blocker := filepath.Join(t.TempDir(), "blocker")
		require.NoError(t, os.WriteFile(blocker, []byte("x"), 0o600))
		f.params.Path = filepath.Join(blocker, "admin_menu_scopes.json")

		result := runMenuPass(t.Context(), f.params)

		records := menuLogRecords(logs, zapcore.WarnLevel, "menu_pass")
		require.NotEmpty(t, records, "the inventory write failure warning must be emitted")
		found := false
		for _, record := range records {
			fields := recordFields(record)
			if path, ok := fields["path"]; ok && path.String == f.params.Path {
				found = true
			}
		}
		assert.True(t, found, "the write-failure warning must carry the inventory path")
		assert.Equal(t, menuPassResult{Seeded: 1}, result)
	})
	t.Run("deadline skip warns", func(t *testing.T) {
		logs := captureMenuLogs(t)
		f := newMenuPassFixture(t, []int64{7}, nil)
		clock := &steppingClock{now: time.Unix(0, 0), step: 121 * time.Second}
		f.params.Clock = clock.Now

		runMenuPass(t.Context(), f.params)

		records := menuLogRecords(logs, zapcore.WarnLevel, "menu_pass")
		require.NotEmpty(t, records, "each deadline-skipped operation must emit a warning")
		for _, record := range records {
			fields := recordFields(record)
			require.Contains(t, fields, "scope", "a deadline-skip warning must name its scope")
		}
	})
	t.Run("clean first run emits the summary", func(t *testing.T) {
		logs := captureMenuLogs(t)
		f := newMenuPassFixture(t, []int64{7}, []int64{-2})

		runMenuPass(t.Context(), f.params)

		records := menuLogRecords(logs, zapcore.InfoLevel, "menu_pass")
		require.Len(t, records, 1, "exactly one summary record must be emitted")
		fields := recordFields(records[0])
		wantInts := map[string]int64{
			"seeded":            3,
			"skipped_unchanged": 0,
			"deleted":           0,
			"failed":            0,
		}
		for key, want := range wantInts {
			require.Contains(t, fields, key)
			assert.Equal(t, want, fields[key].Integer, "summary field %s", key)
		}
	})
	t.Run("unknown version warns with the version field", func(t *testing.T) {
		logs := captureMenuLogs(t)
		f := newMenuPassFixture(t, nil, nil)
		writeMenuInventoryFile(t, f.params.Path, menuInventoryFile{
			Version: 2,
			BotID:   f.params.BotID,
			Entries: []menuScopeEntry{{Scope: menuScope{Kind: menuScopeChat, ChatID: 7}, Hash: "foreign"}},
		})
		runMenuPass(t.Context(), f.params)

		records := menuLogRecords(logs, zapcore.WarnLevel, "commandmenu")
		require.NotEmpty(t, records, "the unknown-version warning must be emitted")
		fields := recordFields(records[0])
		require.Contains(t, fields, "version")
		assert.Equal(t, int64(2), fields["version"].Integer)
		require.Contains(t, fields, "path")
		assert.Equal(t, f.params.Path, fields["path"].String)
	})
}

func TestRegisterHandlers_RunsDefaultScopeMenuPass(t *testing.T) {
	_, api, _ := newNativeIntakeRouter(t, &fakeDownloader{})

	sets := api.requestsFor("setMyCommands")
	require.Len(t, sets, 1, "registerHandlers must run exactly one default-scope menu set")

	var payload struct {
		Commands []menuCommand `json:"commands"`
	}
	require.NoError(t, json.Unmarshal(sets[0].body, &payload))
	assert.Equal(t, menuCommands(false), payload.Commands,
		"the default-scope menu is the public view; admin entries are excluded")
}
