package tgrouter

import (
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// isolateBotIdentity clears both the router accessor and the tools provider
// for the test and restores the previous router ID on cleanup.
func isolateBotIdentity(t *testing.T) {
	t.Helper()
	previousID := BotID()
	tools.SetBotIDProvider(nil)
	SetBotID(0)
	t.Cleanup(func() {
		tools.SetBotIDProvider(nil)
		SetBotID(previousID)
	})
}

func TestBotIdentityDefaultUnavailable(t *testing.T) {
	isolateBotIdentity(t)

	assert.Zero(t, BotID())
	assert.Zero(t, tools.GetBotID())
}

func TestBotIdentitySetAndReset(t *testing.T) {
	isolateBotIdentity(t)

	SetBotID(fakeBotID)
	assert.Equal(t, int64(fakeBotID), BotID())

	SetBotID(0)
	assert.Zero(t, BotID())
}

func TestBotIdentityWiring(t *testing.T) {
	isolateBotIdentity(t)

	registerBotIdentity(fakeBotID)
	assert.Equal(t, int64(fakeBotID), BotID())
	assert.Equal(t, int64(fakeBotID), tools.GetBotID())

	const updatedID int64 = 4242
	SetBotID(updatedID)
	assert.Equal(t, updatedID, BotID())
	assert.Equal(t, updatedID, tools.GetBotID())

	const rewiredID int64 = 5151
	registerBotIdentity(rewiredID)
	assert.Equal(t, rewiredID, BotID())
	assert.Equal(t, rewiredID, tools.GetBotID())

	SetBotID(0)
	assert.Zero(t, BotID())
	assert.Zero(t, tools.GetBotID())
}

func TestBotIdentityConcurrentAccess(t *testing.T) {
	isolateBotIdentity(t)
	registerBotIdentity(fakeBotID)

	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			for j := range 200 {
				switch i % 3 {
				case 0:
					SetBotID(int64(1000 + j))
				case 1:
					_ = BotID()
				default:
					_ = tools.GetBotID()
				}
			}
		})
	}
	wg.Wait()
}

func TestBotIdentityWiringOrderInRun(t *testing.T) {
	source, err := os.ReadFile("router.go")
	require.NoError(t, err)
	routerSource := string(source)

	captureIndex := strings.Index(routerSource, "o.botUserID = bot.Me.ID")
	wiringIndex := strings.Index(routerSource, "registerBotIdentity(bot.Me.ID)")
	handlerIndex := strings.Index(routerSource, "msghandler.NewMessageHandler(o.DB)")

	require.NotEqual(t, -1, captureIndex, "router must capture bot.Me.ID")
	require.NotEqual(t, -1, wiringIndex, "router must publish the bot identity")
	require.NotEqual(t, -1, handlerIndex, "router must construct the message handler")
	assert.Less(t, captureIndex, wiringIndex, "identity wiring must follow bot.Me.ID capture")
	assert.Less(t, wiringIndex, handlerIndex, "identity wiring must precede message handler construction")
}
