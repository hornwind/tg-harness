package tgrouter

// Wire-level verification of the production menu adapter: a real telebot
// client pointed at a recording fake Bot API, asserting the exact JSON
// bodies of setMyCommands and deleteMyCommands. These assertions live at
// the wire layer because a scope passed as a pointer is silently dropped by
// telebot's option extractor and the call then retargets the DEFAULT scope,
// publishing the full command list to every user in every chat - a bug no
// fake placed above the adapter can see; only the emitted bytes prove the
// intended scope arrived.

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// adapterTestBot returns a recording fake Bot API and the production
// adapter over a real bot. The fake serves getMe so the bot identity is
// populated; Offline mode is never used because it would zero that identity.
func adapterTestBot(t *testing.T) (*fakeAPI, *teleMenuUploader) {
	t.Helper()
	api := newRecordingBotAPI(t)
	bot, err := tele.NewBot(tele.Settings{URL: api.url, Token: "test", Synchronous: true})
	require.NoError(t, err)
	return api, newTeleMenuUploader(bot)
}

// jsonBody decodes one recorded request body as a JSON object.
func jsonBody(t *testing.T, r apiRequest) map[string]any {
	t.Helper()
	var m map[string]any
	require.NoError(t, json.Unmarshal(r.body, &m), "method %s: body %s", r.method, r.body)
	return m
}

// jsonScope returns the scope object of one recorded request body.
func jsonScope(t *testing.T, r apiRequest) map[string]any {
	t.Helper()
	scope, ok := jsonBody(t, r)["scope"].(map[string]any)
	require.True(t, ok, "method %s: body must carry a scope object; body: %s", r.method, r.body)
	return scope
}

// adapterCommands is the two-entry list shared by the set-path tests.
var adapterCommands = []menuCommand{
	{Command: "compact", Description: "Compact the context"},
	{Command: "cleanup_context", Description: "Clean up the context"},
}

// adapterCommandsBody is adapterCommands in decoded-JSON shape.
var adapterCommandsBody = []any{
	map[string]any{"command": "compact", "description": "Compact the context"},
	map[string]any{"command": "cleanup_context", "description": "Clean up the context"},
}

// adapterScopes covers every scope kind once.
var adapterScopes = []menuScope{
	{Kind: menuScopeDefault},
	{Kind: menuScopeChat, ChatID: 4242},
	{Kind: menuScopeChatMember, ChatID: -100200, UserID: 4242},
}

func TestTeleMenuUploader_SetCommands_ChatScope_JSONBody(t *testing.T) {
	api, u := adapterTestBot(t)

	require.NoError(t, u.SetCommands(adapterCommands, menuScope{Kind: menuScopeChat, ChatID: 4242}))

	requests := api.requestsFor("setMyCommands")
	require.Len(t, requests, 1, "exactly one setMyCommands call expected")
	scope := jsonScope(t, requests[0])
	assert.Equal(t, "chat", scope["type"], "scope object: %v", scope)
	assert.Equal(t, float64(4242), scope["chat_id"], "scope object: %v", scope)
	_, hasUser := scope["user_id"]
	assert.False(t, hasUser, "a chat scope must carry no user id; scope object: %v", scope)
	assert.Equal(t, adapterCommandsBody, jsonBody(t, requests[0])["commands"])
}

func TestTeleMenuUploader_SetCommands_ChatMemberScope_JSONBody(t *testing.T) {
	api, u := adapterTestBot(t)

	require.NoError(t, u.SetCommands(adapterCommands,
		menuScope{Kind: menuScopeChatMember, ChatID: -100200, UserID: 4242}))

	requests := api.requestsFor("setMyCommands")
	require.Len(t, requests, 1, "exactly one setMyCommands call expected")
	scope := jsonScope(t, requests[0])
	assert.Equal(t, "chat_member", scope["type"], "scope object: %v", scope)
	assert.Equal(t, float64(-100200), scope["chat_id"], "scope object: %v", scope)
	assert.Equal(t, float64(4242), scope["user_id"], "scope object: %v", scope)
}

func TestTeleMenuUploader_SetCommands_DefaultScope_JSONBody(t *testing.T) {
	api, u := adapterTestBot(t)

	require.NoError(t, u.SetCommands(adapterCommands, menuScope{Kind: menuScopeDefault}))

	requests := api.requestsFor("setMyCommands")
	require.Len(t, requests, 1, "exactly one setMyCommands call expected")
	scope := jsonScope(t, requests[0])
	assert.Equal(t, "default", scope["type"], "scope object: %v", scope)
	assert.Len(t, scope, 1, "a default scope must carry only its type; scope object: %v", scope)
}

func TestTeleMenuUploader_DeleteCommands_CarriesIntendedScope(t *testing.T) {
	cases := []struct {
		name      string
		scope     menuScope
		wantScope map[string]any
	}{
		{
			name:      "default carries only the type",
			scope:     menuScope{Kind: menuScopeDefault},
			wantScope: map[string]any{"type": "default"},
		},
		{
			name:      "chat carries type and chat id",
			scope:     menuScope{Kind: menuScopeChat, ChatID: 4242},
			wantScope: map[string]any{"type": "chat", "chat_id": float64(4242)},
		},
		{
			name:      "chat member carries type and both ids",
			scope:     menuScope{Kind: menuScopeChatMember, ChatID: -100200, UserID: 4242},
			wantScope: map[string]any{"type": "chat_member", "chat_id": float64(-100200), "user_id": float64(4242)},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			api, u := adapterTestBot(t)

			require.NoError(t, u.DeleteCommands(tc.scope))

			requests := api.requestsFor("deleteMyCommands")
			require.Len(t, requests, 1, "exactly one deleteMyCommands call expected")
			assert.Equal(t, tc.wantScope, jsonScope(t, requests[0]))
		})
	}
}

func TestTeleMenuUploader_NoLanguageCodeEmitted(t *testing.T) {
	api, u := adapterTestBot(t)

	for _, scope := range adapterScopes {
		require.NoError(t, u.SetCommands(adapterCommands, scope))
		require.NoError(t, u.DeleteCommands(scope))
	}

	for _, r := range api.snapshot() {
		_, has := jsonBody(t, r)["language_code"]
		require.False(t, has, "method %s must not carry language_code; body: %s", r.method, r.body)
	}
}

func TestTeleMenuUploader_ScopeType_OnlyKnownKinds(t *testing.T) {
	api, u := adapterTestBot(t)

	for _, scope := range adapterScopes {
		require.NoError(t, u.SetCommands(adapterCommands, scope))
		require.NoError(t, u.DeleteCommands(scope))
	}

	allowed := map[string]bool{
		tele.CommandScopeDefault:    true,
		tele.CommandScopeChat:       true,
		tele.CommandScopeChatMember: true,
	}
	seen := 0
	for _, r := range api.snapshot() {
		if r.method != "setMyCommands" && r.method != "deleteMyCommands" {
			continue
		}
		seen++
		scopeType, ok := jsonScope(t, r)["type"].(string)
		require.True(t, ok, "method %s: scope.type must be a string; body: %s", r.method, r.body)
		require.True(t, allowed[scopeType],
			"method %s: scope.type %q is not a known kind; body: %s", r.method, scopeType, r.body)
	}
	require.Equal(t, 6, seen, "three sets and three deletes must have been issued")
}

func TestTeleMenuUploader_SetCommands_EmptyList_OmitsCommandsField(t *testing.T) {
	api, u := adapterTestBot(t)

	require.NoError(t, u.SetCommands(nil, menuScope{Kind: menuScopeDefault}))

	requests := api.requestsFor("setMyCommands")
	require.Len(t, requests, 1, "exactly one setMyCommands call expected")
	_, has := jsonBody(t, requests[0])["commands"]
	assert.False(t, has,
		"an empty command list must vanish from the body entirely, never marshal as an empty array")
}
