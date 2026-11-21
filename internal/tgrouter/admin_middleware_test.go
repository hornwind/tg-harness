package tgrouter

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
	tele "gopkg.in/telebot.v4"
)

// newAdminRouter mirrors newDispatchRouter against the recording fake Bot
// API: a real bot (poller never started), the production handlers, an
// allow-listed sender and chat, a capture queue, and the given admin map.
// registerHandlers is the last call so a later menu wiring change inside
// it stays covered by these fixtures.
func newAdminRouter(t *testing.T, adminUserMap map[int64]struct{}) (*tele.Bot, *fakeAPI, *albumCapture) {
	t.Helper()
	api := newRecordingBotAPI(t)
	bot, err := tele.NewBot(tele.Settings{
		URL:         api.url,
		Token:       "test",
		Synchronous: true,
	})
	require.NoError(t, err)

	cap := &albumCapture{}
	qi := &QueueIntegration{
		sendFunc: func(_ context.Context, c *models.Carriage) error {
			cap.record(c)
			return nil
		},
	}
	o := &routerOptions{
		Bot:              bot,
		queueIntegration: qi,
		allowUserMap:     map[int64]struct{}{allowedUserID: {}},
		allowChatMap:     map[int64]struct{}{groupChatID: {}},
		adminUserMap:     adminUserMap,
	}
	withMenuInventoryPath(t)
	o.registerHandlers(t.Context())
	return bot, api, cap
}

// captureRouterLogs swaps the global logging singleton's underlying zap
// logger for an observer-backed one; restored on cleanup. The router's
// package logger is the same object, so middleware audit records land in
// the observer. Tests using it must not run in parallel.
func captureRouterLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
}

// TestAdminOnly_AdminSender_Private_EnqueuesCommandCarriage pins the
// happy path in a private chat: a sender in both the allow and admin maps
// passes both gates and /ping dispatches into exactly one command
// carriage.
func TestAdminOnly_AdminSender_Private_EnqueuesCommandCarriage(t *testing.T) {
	bot, _, cap := newAdminRouter(t, map[int64]struct{}{allowedUserID: {}})

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:     60,
			Text:   "/ping probe",
			Sender: dispatchUser(allowedUserID, "alice"),
			Chat:   &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1, "an admin sender must reach the command intake handler")
	assert.Equal(t, models.MsgTypeCommand, cars[0].MsgType)
	assert.Equal(t, privateChatID, cars[0].ChatID)
	require.NotNil(t, cars[0].Msg)
	assert.Equal(t, "ping", cars[0].Msg.Text)
}

// TestAdminOnly_AdminSender_Group_EnqueuesCommandCarriage is the group
// variant: the group whitelist admits the chat, the admin map admits the
// sender, and exactly one command carriage appears.
func TestAdminOnly_AdminSender_Group_EnqueuesCommandCarriage(t *testing.T) {
	bot, _, cap := newAdminRouter(t, map[int64]struct{}{allowedUserID: {}})

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:     61,
			Text:   "/ping",
			Sender: dispatchUser(allowedUserID, "alice"),
			Chat:   &tele.Chat{ID: groupChatID, Type: tele.ChatGroup},
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1, "an admin sender in an allowed group must reach the command intake handler")
	assert.Equal(t, models.MsgTypeCommand, cars[0].MsgType)
	assert.Equal(t, groupChatID, cars[0].ChatID)
}

// TestAdminOnly_NonAdmin_Private_SilentDrop pins the private-chat denial:
// the sender passes the whitelist but misses the admin map, so nothing is
// enqueued (any text-handler fall-through would enqueue a carriage) and
// no reply is sent.
func TestAdminOnly_NonAdmin_Private_SilentDrop(t *testing.T) {
	bot, api, cap := newAdminRouter(t, map[int64]struct{}{999: {}})

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:     62,
			Text:   "/ping",
			Sender: dispatchUser(allowedUserID, "alice"),
			Chat:   &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
		},
	})

	assert.Empty(t, cap.snapshot(), "a denied admin command must enqueue no carriage of any type")
	assert.Empty(t, api.requestsFor("sendMessage"), "a denied admin command must not be replied to")
}

// TestAdminOnly_NonAdmin_Group_SilentDrop pins the group denial: the
// group whitelist admits every sender in an allowed group, so only the
// admin gate can drop a non-admin sender there.
func TestAdminOnly_NonAdmin_Group_SilentDrop(t *testing.T) {
	bot, api, cap := newAdminRouter(t, map[int64]struct{}{allowedUserID: {}})

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:     63,
			Text:   "/ping",
			Sender: dispatchUser(222, "mallory"),
			Chat:   &tele.Chat{ID: groupChatID, Type: tele.ChatGroup},
		},
	})

	assert.Empty(t, cap.snapshot(), "a denied admin command must enqueue no carriage of any type")
	assert.Empty(t, api.requestsFor("sendMessage"), "a denied admin command must not be replied to")
}

// TestAdminOnly_EmptyAdminSet_DeniesEverySender pins fail-closed
// behavior: with no admin map at all, even the allow-listed sender is
// denied an admin command.
func TestAdminOnly_EmptyAdminSet_DeniesEverySender(t *testing.T) {
	bot, _, cap := newAdminRouter(t, nil)

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:     64,
			Text:   "/ping",
			Sender: dispatchUser(allowedUserID, "alice"),
			Chat:   &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
		},
	})

	assert.Empty(t, cap.snapshot(), "an empty admin set must deny every sender")
}

// TestAdminOnly_Denial_EmitsAuditRecord pins the audit surface: a denial
// emits exactly one warning carrying component, chatID, senderID, and
// command as typed fields.
func TestAdminOnly_Denial_EmitsAuditRecord(t *testing.T) {
	logs := captureRouterLogs(t)
	bot, _, _ := newAdminRouter(t, map[int64]struct{}{allowedUserID: {}})

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:     65,
			Text:   "/ping",
			Sender: dispatchUser(222, "mallory"),
			Chat:   &tele.Chat{ID: groupChatID, Type: tele.ChatGroup},
		},
	})

	records := logs.FilterMessage("admin command denied").All()
	require.Len(t, records, 1, "a denial must emit exactly one audit record")
	record := records[0]
	require.Equal(t, zapcore.WarnLevel, record.Level, "the audit record must be a warning")
	seen := 0
	for _, f := range record.Context {
		switch f.Key {
		case "component":
			assert.Equal(t, "tgrouter", f.String, "component field")
			seen++
		case "chatID":
			assert.Equal(t, groupChatID, f.Integer, "chatID field")
			seen++
		case "senderID":
			assert.Equal(t, int64(222), f.Integer, "senderID field")
			seen++
		case "command":
			assert.Equal(t, "ping", f.String, "command field")
			seen++
		}
	}
	assert.Equal(t, 4, seen, "the audit record must carry component, chatID, senderID, and command")
}

// TestAdminOnly_ChainOrder_WhitelistDeniesBeforeAdmin pins the gate
// order: an update the whitelist rejects produces no admin-denial audit
// record. With the gates inverted the admin middleware would run first
// and the record would appear.
func TestAdminOnly_ChainOrder_WhitelistDeniesBeforeAdmin(t *testing.T) {
	logs := captureRouterLogs(t)
	bot, _, cap := newAdminRouter(t, map[int64]struct{}{allowedUserID: {}})

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:     66,
			Text:   "/ping",
			Sender: dispatchUser(222, "mallory"),
			Chat:   &tele.Chat{ID: -100999, Type: tele.ChatGroup},
		},
	})

	assert.Empty(t, cap.snapshot(), "the whitelist drops the update before any carriage exists")
	assert.Empty(t, logs.FilterMessage("admin command denied").All(), "the admin gate must not run after a whitelist denial")
}

// TestAdminOnly_NilSender_WhitelistErrorsFirst pins the nil-sender
// precondition behaviorally: with the whitelist outermost, a nil-sender
// update yields the whitelist's error and never reaches the admin
// middleware. With the composition inverted, the admin middleware would
// dereference the nil sender and panic, so a regression is loud.
func TestAdminOnly_NilSender_WhitelistErrorsFirst(t *testing.T) {
	api := newRecordingBotAPI(t)
	bot, err := tele.NewBot(tele.Settings{
		URL:         api.url,
		Token:       "test",
		Synchronous: true,
	})
	require.NoError(t, err)
	o := &routerOptions{}
	nextCalled := false
	handler := o.ChatWhitelist()(o.AdminOnly("ping")(func(tele.Context) error {
		nextCalled = true
		return nil
	}))

	err = handler(nativeCtx(bot, &tele.Message{
		ID:   67,
		Text: "/ping",
		Chat: &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
	}))

	require.EqualError(t, err, "sender is nil", "the whitelist must reject a nil sender before the admin gate reads it")
	assert.False(t, nextCalled, "a nil-sender update must never reach the inner handler")
}

// TestRegisterCommandEndpoints_PublicEntry_NoAdminGate pins that public
// commands keep exactly the whitelist gate: an allow-listed non-admin
// still reaches /compact.
func TestRegisterCommandEndpoints_PublicEntry_NoAdminGate(t *testing.T) {
	bot, _, cap := newAdminRouter(t, map[int64]struct{}{999: {}})

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:     68,
			Text:   "/compact archive now",
			Sender: dispatchUser(allowedUserID, "alice"),
			Chat:   &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1, "a public command must stay reachable for allow-listed non-admins")
	assert.Equal(t, models.MsgTypeCommand, cars[0].MsgType)
}

// TestDedupSortedIDs pins the ID-list normalization: duplicates collapse
// and the result is ascending. The empty-input rows assert length only,
// matching the nil-is-empty convention.
func TestDedupSortedIDs(t *testing.T) {
	cases := []struct {
		desc string
		in   []int64
		want []int64
	}{
		{"mixed positive ids with duplicates", []int64{3, 1, 3, 2, 1}, []int64{1, 2, 3}},
		{"negative group id with duplicate", []int64{-100200, 111, -100200}, []int64{-100200, 111}},
		{"nil input stays len zero", nil, nil},
		{"empty input stays len zero", []int64{}, nil},
	}
	for _, tc := range cases {
		got := dedupSortedIDs(tc.in)
		if tc.want == nil {
			assert.Len(t, got, 0, tc.desc)
			continue
		}
		assert.Equal(t, tc.want, got, tc.desc)
	}
}
