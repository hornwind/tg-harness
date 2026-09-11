package tgrouter

import (
	"regexp"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The compact command is registered by its package init, so the menu built
// from the live registry contains at least it. No Telegram API call is
// involved: buildCommandMenu is pure.
func TestBuildCommandMenu_FromRegistry(t *testing.T) {
	menu := buildCommandMenu()
	require.NotEmpty(t, menu)

	var found bool
	for _, cmd := range menu {
		if cmd.Text == "compact" {
			found = true
			assert.Equal(t, "Compress the chat context now (archives history)", cmd.Description)
		}
	}
	assert.True(t, found, "compact command must appear in the menu")
}

func TestBuildCommandMenu_NamesSatisfyBotAPICharset(t *testing.T) {
	valid := regexp.MustCompile(`^[a-z0-9_]{1,32}$`)
	for _, cmd := range buildCommandMenu() {
		assert.Regexp(t, valid, cmd.Text)
		assert.NotEmpty(t, cmd.Description)
	}
}
