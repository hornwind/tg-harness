package tgrouter

// The menu component reconciles the bot's Telegram command menus with the
// command registry at startup. This file holds the registry list views,
// desired-state computation, the canonical content hash, the
// bot-identity-keyed inventory store, the seeding pass with its retry and
// deadline policy, and the seams between them. The production adapter at
// the bottom is the component's only code issuing Bot API calls; the pass
// detects flood errors by type and never parses error strings.

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/cenkalti/backoff/v5"
	"github.com/hornwind/tg-harness/internal/commands"
	"github.com/hornwind/tg-harness/pkg/logging"
	tele "gopkg.in/telebot.v4"
)

// menuScopeKind enumerates the Telegram command-menu scope kinds in use.
type menuScopeKind string

const (
	menuScopeDefault    menuScopeKind = "default"
	menuScopeChat       menuScopeKind = "chat"
	menuScopeChatMember menuScopeKind = "chat_member"
)

// menuScope identifies one Telegram command-menu scope. It is a comparable
// value type: map-keyable and passed BY VALUE everywhere, never a pointer.
// The telebot option extractor matches scope values only, and a dropped
// scope silently retargets the DEFAULT scope, so the value discipline is a
// correctness requirement, not a style choice.
type menuScope struct {
	Kind   menuScopeKind `json:"kind"`
	ChatID int64         `json:"chat_id,omitempty"` // chat, chat_member
	UserID int64         `json:"user_id,omitempty"` // chat_member only
}

// String renders the identity for logs and test messages.
func (s menuScope) String() string {
	return fmt.Sprintf("%s(chatID=%d, userID=%d)", s.Kind, s.ChatID, s.UserID)
}

// menuCommand is one ordered menu entry in the exact API payload shape.
type menuCommand struct {
	Command     string `json:"command"`
	Description string `json:"description"`
}

// menuCommands returns the registry contents as ordered menu pairs in
// registration order. includeAdmin=false is the public view (non-admin
// entries only); true is the full view. commands.IsAdmin is the single
// source of truth for the flag, and the registration order is never
// altered so content hashes stay stable across restarts.
func menuCommands(includeAdmin bool) []menuCommand {
	list := commands.List()
	menu := make([]menuCommand, 0, len(list))
	for _, cmd := range list {
		if !includeAdmin && commands.IsAdmin(cmd.Name()) {
			continue
		}
		menu = append(menu, menuCommand{
			Command:     cmd.Name(),
			Description: cmd.Description(),
		})
	}
	return menu
}

// menuDesiredState is the computed desired remote-menu state.
type menuDesiredState struct {
	Default     []menuCommand // nil => the default scope must be DELETED
	AdminScopes []menuScope   // chat scopes first (admin ID ascending), then chat_member (group ascending outer, admin ascending inner)
	Full        []menuCommand // the list every admin scope carries
}

// computeMenuDesiredState derives the desired state from explicit menu
// views and ID lists. public is the default-scope menu (nil or empty =>
// delete-default, because the API cannot express an empty command set);
// full is every admin scope's list.
func computeMenuDesiredState(public, full []menuCommand, adminIDs, groupIDs []int64) menuDesiredState {
	state := menuDesiredState{Full: full}
	if len(public) > 0 {
		state.Default = public
	}
	// The admin command set is full minus public. public is a sublist of
	// full by construction, so the set is non-empty exactly when full is
	// longer; comparing lengths avoids rebuilding both lists as sets.
	if len(adminIDs) == 0 || len(full) <= len(public) {
		return state
	}
	admins := normalizeMenuIDs(adminIDs)
	groups := normalizeMenuIDs(groupIDs)
	for _, adminID := range admins {
		// A positive admin ID is also that admin's private chat ID; group
		// IDs are negative, so this chat scope can never match a group view.
		state.AdminScopes = append(state.AdminScopes, menuScope{
			Kind:   menuScopeChat,
			ChatID: adminID,
		})
	}
	for _, groupID := range groups {
		// A zero group ID stays desired: the pass reports the malformed
		// scope through the warn path instead of hiding it here.
		for _, adminID := range admins {
			state.AdminScopes = append(state.AdminScopes, menuScope{
				Kind:   menuScopeChatMember,
				ChatID: groupID,
				UserID: adminID,
			})
		}
	}
	return state
}

// normalizeMenuIDs returns a deduplicated ascending copy of ids so callers
// may pass raw config lists while the pass iterates each scope once.
func normalizeMenuIDs(ids []int64) []int64 {
	normalized := slices.Clone(ids)
	slices.Sort(normalized)
	return slices.Compact(normalized)
}

// menuContentHash returns the hex SHA-256 over the JSON array of
// {command, description} objects in list order - the same bytes the
// setMyCommands payload carries.
func menuContentHash(cmds []menuCommand) string {
	list := cmds
	if len(list) == 0 {
		// An empty input must hash as [], not null, so the digest of any
		// input is defined and stable.
		list = []menuCommand{}
	}
	payload, err := json.Marshal(list)
	if err != nil {
		// menuCommand holds two string fields; marshaling cannot fail.
		return ""
	}
	sum := sha256.Sum256(payload)
	return hex.EncodeToString(sum[:])
}

// menuInventoryVersion is the inventory file format version.
const menuInventoryVersion = 1

// menuScopeEntry is one scope's persisted state: a confirmed content hash,
// or the unknown-state marker. Exactly one representation is set by the
// writer; the reader treats any entry that neither carries a matching
// confirmed hash nor the marker as needing action.
type menuScopeEntry struct {
	Scope   menuScope `json:"scope"`
	Hash    string    `json:"hash,omitempty"`    // confirmed content hash (hex)
	Unknown bool      `json:"unknown,omitempty"` // unknown-state marker
}

// menuInventoryFile is the on-disk JSON layout. Entries are a SLICE (not a
// map): JSON map keys must be strings, and a flat entry list stays
// hand-editable for operators pruning stale scopes.
type menuInventoryFile struct {
	Version int              `json:"version"`
	BotID   int64            `json:"bot_id"`
	Entries []menuScopeEntry `json:"entries"`
}

// menuInventory is the in-memory confirmed-state map.
type menuInventory struct {
	BotID   int64
	Entries map[menuScope]menuScopeEntry
}

// menuInventoryPath is the inventory location. A package var (not const) so
// tests can override it with a temp path, mirroring imagesDir.
var menuInventoryPath = "./admin_menu_scopes.json"

// emptyMenuInventory is the shared load-failure shape: no confirmed state,
// but a usable Entries map so callers never nil-deref.
func emptyMenuInventory(botID int64) menuInventory {
	return menuInventory{BotID: botID, Entries: make(map[menuScope]menuScopeEntry)}
}

// loadMenuInventory reads the inventory at path for the given bot identity.
// A missing file is a first run and returns an empty inventory silently. An
// unreadable file, corrupt JSON, an unknown format version, or a bot-ID
// mismatch warns and returns an empty inventory; entries from a foreign
// inventory are dropped here, so no deletions can follow from them.
func loadMenuInventory(path string, botID int64) menuInventory {
	data, err := os.ReadFile(path)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			logging.GetLogger().
				WithString("component", "commandmenu").
				WithString("path", path).
				WithError(err).
				Warn("menu inventory unreadable; continuing with an empty inventory")
		}
		return emptyMenuInventory(botID)
	}
	var file menuInventoryFile
	if err := json.Unmarshal(data, &file); err != nil {
		logging.GetLogger().
			WithString("component", "commandmenu").
			WithString("path", path).
			WithError(err).
			Warn("menu inventory is not valid JSON; continuing with an empty inventory")
		return emptyMenuInventory(botID)
	}
	if file.Version != menuInventoryVersion {
		logging.GetLogger().
			WithString("component", "commandmenu").
			WithString("path", path).
			WithInt("version", file.Version).
			Warn("menu inventory format version is unsupported; continuing with an empty inventory")
		return emptyMenuInventory(botID)
	}
	if file.BotID != botID {
		logging.GetLogger().
			WithString("component", "commandmenu").
			WithString("path", path).
			WithInt64("bot_id", file.BotID).
			WithInt64("expected_bot_id", botID).
			Warn("menu inventory belongs to a different bot; continuing with an empty inventory and making no deletions from it")
		return emptyMenuInventory(botID)
	}
	inv := emptyMenuInventory(botID)
	for _, entry := range file.Entries {
		inv.Entries[entry.Scope] = entry
	}
	return inv
}

// entry returns the stored state for one scope.
func (inv menuInventory) entry(scope menuScope) (menuScopeEntry, bool) {
	stored, ok := inv.Entries[scope]
	return stored, ok
}

// saveMenuInventory atomically writes the inventory: a temp file in the same
// directory, then rename. Entries are written sorted by (Kind, ChatID,
// UserID) so the file bytes are stable. A failure returns an error and
// leaves whatever was at path untouched; no temp file is left behind.
func saveMenuInventory(path string, inv menuInventory) error {
	file := menuInventoryFile{
		Version: menuInventoryVersion,
		BotID:   inv.BotID,
		Entries: make([]menuScopeEntry, 0, len(inv.Entries)),
	}
	for _, entry := range inv.Entries {
		file.Entries = append(file.Entries, entry)
	}
	slices.SortFunc(file.Entries, func(a, b menuScopeEntry) int {
		return cmp.Or(
			cmp.Compare(a.Scope.Kind, b.Scope.Kind),
			cmp.Compare(a.Scope.ChatID, b.Scope.ChatID),
			cmp.Compare(a.Scope.UserID, b.Scope.UserID),
		)
	})
	data, err := json.MarshalIndent(file, "", "  ")
	if err != nil {
		return fmt.Errorf("menu inventory: cannot encode %d entries: %w", len(file.Entries), err)
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), fmt.Sprintf("%s.tmp", filepath.Base(path)))
	if err != nil {
		return fmt.Errorf("menu inventory: cannot create a temp file next to %s: %w", path, err)
	}
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		removeMenuInventoryTemp(tmp.Name())
		return fmt.Errorf("menu inventory: cannot write temp file %s: %w", tmp.Name(), err)
	}
	if err := tmp.Close(); err != nil {
		removeMenuInventoryTemp(tmp.Name())
		return fmt.Errorf("menu inventory: cannot close temp file %s: %w", tmp.Name(), err)
	}
	if err := os.Rename(tmp.Name(), path); err != nil {
		removeMenuInventoryTemp(tmp.Name())
		return fmt.Errorf("menu inventory: cannot move temp file %s over %s: %w", tmp.Name(), path, err)
	}
	return nil
}

// removeMenuInventoryTemp is best-effort cleanup of a temp file after a
// failed save; the primary error, not the cleanup result, is what the
// caller reports.
func removeMenuInventoryTemp(name string) {
	if err := os.Remove(name); err != nil && !errors.Is(err, os.ErrNotExist) {
		logging.GetLogger().
			WithString("component", "commandmenu").
			WithString("path", name).
			WithError(err).
			Warn("menu inventory temp file could not be removed")
	}
}

// menuUploader is the typed seam between the menu component and Telegram.
// Scope values are passed BY VALUE; no telebot type crosses this seam. No
// context parameter: telebot's Raw accepts no caller context, so accepting
// one would be a false promise. No language parameter: menus are
// language-neutral.
type menuUploader interface {
	SetCommands(cmds []menuCommand, scope menuScope) error
	DeleteCommands(scope menuScope) error
}

// menuSleeper waits for d, selecting on ctx; false means ctx fired first.
// Injected so pass tests never really sleep.
type menuSleeper func(ctx context.Context, d time.Duration) bool

// menuRealSleeper is the production menuSleeper.
func menuRealSleeper(ctx context.Context, d time.Duration) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return true
	case <-ctx.Done():
		return false
	}
}

// Pinned retry and deadline constants of the startup menu pass.
const (
	menuSetMaxAttempts = 3                 // total SET attempts per scope
	menuBackoffBase    = 1 * time.Second   // exponential backoff initial interval
	menuBackoffCap     = 10 * time.Second  // exponential backoff cap
	menuFloodWaitCap   = 30 * time.Second  // flood retry-after cap; a longer wait skips the scope
	menuPassDeadline   = 120 * time.Second // overall pass deadline
)

// menuPassParams are the explicit parameters of the startup menu pass: the
// component never reads global config. Run resolves configuration into
// router state; registerHandlers passes the state through.
type menuPassParams struct {
	AdminIDs []int64           // deduplicated, sorted; empty means no admin scopes
	GroupIDs []int64           // deduplicated, sorted
	BotID    int64             // inventory identity (the bot's own user ID)
	Uploader menuUploader      // the production adapter in normal operation
	Path     string            // inventory file location
	Sleeper  menuSleeper       // nil means menuRealSleeper
	Clock    func() time.Time  // nil means time.Now; injected for deadline tests
	Desired  *menuDesiredState // nil means computed from the ID lists and the registry views; test override for future states
}

// menuPassResult feeds the summary log and makes pass outcomes assertable.
type menuPassResult struct {
	Seeded       int
	Skipped      int
	Deleted      int
	Failed       int
	FailedScopes []menuScope
}

// runMenuPass reconciles remote menus with the desired state before polling
// begins. It never returns an error: every failure warns and continues,
// because a menu problem must never block startup.
func runMenuPass(ctx context.Context, p menuPassParams) menuPassResult {
	if p.Sleeper == nil {
		p.Sleeper = menuRealSleeper
	}
	if p.Clock == nil {
		p.Clock = time.Now
	}
	deadline := p.Clock().Add(menuPassDeadline)
	// proceed gates every uploader call and every wait: a canceled startup
	// context behaves exactly like deadline expiry.
	proceed := func() bool {
		return ctx.Err() == nil && p.Clock().Before(deadline)
	}

	inv := loadMenuInventory(p.Path, p.BotID)
	defaultScope := menuScope{Kind: menuScopeDefault}
	// The pass works on its own copy so recording markers and dropping
	// entries never mutates the loaded inventory snapshot.
	entries := make(map[menuScope]menuScopeEntry, len(inv.Entries))
	maps.Copy(entries, inv.Entries)

	desired := computeMenuDesiredState(menuCommands(false), menuCommands(true), p.AdminIDs, p.GroupIDs)
	if p.Desired != nil {
		desired = *p.Desired
	}
	defaultHash := ""
	if desired.Default != nil {
		defaultHash = menuContentHash(desired.Default)
	}
	fullHash := menuContentHash(desired.Full)

	var result menuPassResult
	recordSet := func(scope menuScope, cmds []menuCommand, hash string) {
		if menuSetWithRetry(ctx, p, proceed, cmds, scope) {
			entries[scope] = menuScopeEntry{Scope: scope, Hash: hash}
			result.Seeded++
			return
		}
		entries[scope] = menuScopeEntry{Scope: scope, Unknown: true}
		result.Failed++
		result.FailedScopes = append(result.FailedScopes, scope)
	}

	// Default scope first. A non-empty public list is a normal set-or-skip;
	// an empty one is deleted unconditionally - the API cannot express an
	// empty command set, and this idempotent delete fires regardless of the
	// inventory state (missing, corrupt, or foreign).
	if desired.Default != nil {
		if entry, ok := entries[defaultScope]; ok && !entry.Unknown && entry.Hash == defaultHash {
			result.Skipped++
		} else {
			recordSet(defaultScope, desired.Default, defaultHash)
		}
	} else if proceed() {
		if err := p.Uploader.DeleteCommands(defaultScope); err != nil {
			warnMenuDeleteFailed(defaultScope, err)
			result.Failed++
			result.FailedScopes = append(result.FailedScopes, defaultScope)
		} else {
			delete(entries, defaultScope)
			result.Deleted++
		}
	} else {
		warnMenuPassSkipped(defaultScope)
		result.Failed++
		result.FailedScopes = append(result.FailedScopes, defaultScope)
	}

	// Admin-scope sets in desired order, before any cleanup deletion, so a
	// delete backlog can never starve them.
	for _, scope := range desired.AdminScopes {
		if entry, ok := entries[scope]; ok && !entry.Unknown && entry.Hash == fullHash {
			result.Skipped++
			continue
		}
		recordSet(scope, desired.Full, fullHash)
	}

	// Cleanup deletions last, one attempt each. The default scope never
	// appears here: with a desired default it is desired, and without one
	// the unconditional delete above already handled it - a repeat would be
	// a second attempt against the single-attempt contract.
	stale := make([]menuScope, 0, len(entries))
	for scope := range entries {
		if scope.Kind == menuScopeDefault {
			continue
		}
		if slices.Contains(desired.AdminScopes, scope) {
			continue
		}
		stale = append(stale, scope)
	}
	slices.SortFunc(stale, func(a, b menuScope) int {
		return cmp.Or(
			cmp.Compare(a.Kind, b.Kind),
			cmp.Compare(a.ChatID, b.ChatID),
			cmp.Compare(a.UserID, b.UserID),
		)
	})
	for _, scope := range stale {
		if !proceed() {
			warnMenuPassSkipped(scope)
			result.Failed++
			result.FailedScopes = append(result.FailedScopes, scope)
			continue
		}
		if err := p.Uploader.DeleteCommands(scope); err != nil {
			warnMenuDeleteFailed(scope, err)
			result.Failed++
			result.FailedScopes = append(result.FailedScopes, scope)
			continue
		}
		delete(entries, scope)
		result.Deleted++
	}

	if err := saveMenuInventory(p.Path, menuInventory{BotID: p.BotID, Entries: entries}); err != nil {
		logging.GetLogger().
			WithString("component", "menu_pass").
			WithString("path", p.Path).
			WithError(err).
			Warn("menu inventory write failed; the previous inventory stays in place")
	}

	logMenuPassSummary(result)
	return result
}

// menuSetWithRetry publishes one scope's menu under the two-class bounded
// retry policy: flood errors wait the server retry-after up to the cap,
// every other error backs off exponentially; both stop at the attempt
// budget. A fresh backoff per scope with a zero randomization factor makes
// the waits exactly the base interval doubled each time; the pass is
// strictly sequential, so there is no contention for jitter to spread.
// backoff.Retry is deliberately not used: it sleeps for real, which would
// bypass the injected sleeper.
func menuSetWithRetry(ctx context.Context, p menuPassParams, proceed func() bool, cmds []menuCommand, scope menuScope) bool {
	exp := backoff.NewExponentialBackOff()
	exp.InitialInterval = menuBackoffBase
	exp.Multiplier = 2
	exp.MaxInterval = menuBackoffCap
	exp.RandomizationFactor = 0
	for attempt := 1; attempt <= menuSetMaxAttempts; attempt++ {
		if !proceed() {
			warnMenuPassSkipped(scope)
			return false
		}
		err := p.Uploader.SetCommands(cmds, scope)
		if err == nil {
			return true
		}
		// The type parameter must be the VALUE FloodError: the type has a
		// value-receiver Error method, so a pointer type never matches.
		if flood, ok := errors.AsType[tele.FloodError](err); ok {
			wait := time.Duration(flood.RetryAfter) * time.Second
			if wait > menuFloodWaitCap {
				// Flood-class warnings never carry WithError: a FloodError
				// value built outside the telebot package holds a nil inner
				// error and panics when Error() runs at encode time. The
				// retry-after is the actionable datum and rides as a typed
				// field.
				logging.GetLogger().
					WithString("component", "menu_pass").
					WithString("scope", scope.String()).
					WithInt("retry_after", flood.RetryAfter).
					Warn("menu set skipped: flood retry-after exceeds the wait cap")
				return false
			}
			if attempt == menuSetMaxAttempts {
				logging.GetLogger().
					WithString("component", "menu_pass").
					WithString("scope", scope.String()).
					WithInt("retry_after", flood.RetryAfter).
					Warn("menu set failed: flood waits exhausted the attempt budget")
				return false
			}
			if !proceed() {
				warnMenuPassSkipped(scope)
				return false
			}
			if !p.Sleeper(ctx, wait) {
				warnMenuPassAbandoned(scope)
				return false
			}
			continue
		}
		if attempt == menuSetMaxAttempts {
			logging.GetLogger().
				WithString("component", "menu_pass").
				WithString("scope", scope.String()).
				WithError(err).
				Warn("menu set failed: retry attempts exhausted")
			return false
		}
		if !proceed() {
			warnMenuPassSkipped(scope)
			return false
		}
		if !p.Sleeper(ctx, exp.NextBackOff()) {
			warnMenuPassAbandoned(scope)
			return false
		}
	}
	return false
}

// warnMenuDeleteFailed reports a failed cleanup or default-scope deletion.
// A flood error is never passed to WithError: the value may carry a nil
// inner error whose dereference panics at encode time, so the retry-after
// is logged as a typed field instead.
func warnMenuDeleteFailed(scope menuScope, err error) {
	log := logging.GetLogger().
		WithString("component", "menu_pass").
		WithString("scope", scope.String())
	if flood, ok := errors.AsType[tele.FloodError](err); ok {
		log.WithInt("retry_after", flood.RetryAfter).
			Warn("menu deletion failed: telegram flood wait requested")
		return
	}
	log.WithError(err).Warn("menu deletion failed")
}

// warnMenuPassSkipped reports an operation the deadline or a canceled
// startup context cut off.
func warnMenuPassSkipped(scope menuScope) {
	logging.GetLogger().
		WithString("component", "menu_pass").
		WithString("scope", scope.String()).
		Warn("menu operation skipped: pass deadline exceeded or startup context canceled")
}

// warnMenuPassAbandoned reports a retry wait the startup context ended.
func warnMenuPassAbandoned(scope menuScope) {
	logging.GetLogger().
		WithString("component", "menu_pass").
		WithString("scope", scope.String()).
		Warn("menu operation abandoned: startup context canceled during a retry wait")
}

// logMenuPassSummary emits the pass outcome counts and, when anything
// failed, the failed scope identities.
func logMenuPassSummary(result menuPassResult) {
	log := logging.GetLogger().
		WithString("component", "menu_pass").
		WithInt("seeded", result.Seeded).
		WithInt("skipped_unchanged", result.Skipped).
		WithInt("deleted", result.Deleted).
		WithInt("failed", result.Failed)
	if result.Failed > 0 {
		failed := make([]string, 0, len(result.FailedScopes))
		for _, scope := range result.FailedScopes {
			failed = append(failed, scope.String())
		}
		log = log.WithAny("failed_scopes", failed)
	}
	log.Info("startup menu pass complete")
}

// teleMenuUploader adapts *tele.Bot to the menuUploader seam. It is the
// only code in the menu component that touches telebot's variadic command
// options: scopes are converted here and passed BY VALUE, because the
// option extractor silently ignores a *CommandScope and the call then
// retargets the DEFAULT scope, publishing the menu to every user in every
// chat.
type teleMenuUploader struct {
	bot *tele.Bot
}

// newTeleMenuUploader wraps a live bot as the production menuUploader.
func newTeleMenuUploader(bot *tele.Bot) *teleMenuUploader {
	return &teleMenuUploader{bot: bot}
}

// Compile-time pin: the adapter must satisfy the typed seam with nothing
// else bolted on.
var _ menuUploader = (*teleMenuUploader)(nil)

// SetCommands publishes cmds as the menu of exactly one scope. Exactly two
// options are passed - the command list and the scope VALUE. A bare string
// option would set the language, which menus never carry.
func (u *teleMenuUploader) SetCommands(cmds []menuCommand, scope menuScope) error {
	teleCmds := make([]tele.Command, 0, len(cmds))
	for _, c := range cmds {
		teleCmds = append(teleCmds, tele.Command{Text: c.Command, Description: c.Description})
	}
	return u.bot.SetCommands(teleCmds, u.teleScope(scope))
}

// DeleteCommands clears the menu of exactly one scope.
func (u *teleMenuUploader) DeleteCommands(scope menuScope) error {
	return u.bot.DeleteCommands(u.teleScope(scope))
}

// teleScope maps the typed scope to a telebot CommandScope VALUE. The
// default scope is passed explicitly, so every emitted body carries a
// scope object rather than relying on the API's default.
func (u *teleMenuUploader) teleScope(scope menuScope) tele.CommandScope {
	switch scope.Kind {
	case menuScopeChat:
		return tele.CommandScope{Type: tele.CommandScopeChat, ChatID: scope.ChatID}
	case menuScopeChatMember:
		return tele.CommandScope{Type: tele.CommandScopeChatMember, ChatID: scope.ChatID, UserID: scope.UserID}
	case menuScopeDefault:
		return tele.CommandScope{Type: tele.CommandScopeDefault}
	}
	// An unknown kind must never fall back to the default scope: that would
	// silently publish the full command list to everyone. The empty type
	// makes the API reject the call, so the failure surfaces to the caller
	// instead of succeeding quietly.
	return tele.CommandScope{}
}
