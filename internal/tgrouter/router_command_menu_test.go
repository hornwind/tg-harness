package tgrouter

import (
	"regexp"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/hornwind/tg-harness/internal/commands"
)

// The registry is process-global and frozen at init: this file never
// registers fixtures into it. All expectations are derived from the live
// registry at runtime, so the assertions hold whether or not an admin
// command is currently registered, and they turn meaningful without edits
// the moment one lands.

// TestMenuCommands_PublicView_ExcludesAdminEntries pins the public/full
// split structurally: every admin-flagged entry appears in the full view
// and never in the public view, and both views preserve registration order.
func TestMenuCommands_PublicView_ExcludesAdminEntries(t *testing.T) {
	registered := commands.List()
	expectedPublic := make([]menuCommand, 0, len(registered))
	expectedFull := make([]menuCommand, 0, len(registered))
	for _, cmd := range registered {
		entry := menuCommand{Command: cmd.Name(), Description: cmd.Description()}
		expectedFull = append(expectedFull, entry)
		if commands.IsAdmin(cmd.Name()) {
			continue
		}
		expectedPublic = append(expectedPublic, entry)
	}

	public := menuCommands(false)
	full := menuCommands(true)

	assert.Equal(t, expectedPublic, public)
	assert.Equal(t, expectedFull, full)
	for _, cmd := range registered {
		if !commands.IsAdmin(cmd.Name()) {
			continue
		}
		assert.NotContains(t, public, menuCommand{Command: cmd.Name(), Description: cmd.Description()})
	}
}

// TestMenuCommands_ExactDescriptions_CompactAndCleanupContext pins the two
// production public commands' menu descriptions verbatim.
func TestMenuCommands_ExactDescriptions_CompactAndCleanupContext(t *testing.T) {
	public := menuCommands(false)

	byName := make(map[string]string, len(public))
	for _, entry := range public {
		byName[entry.Command] = entry.Description
	}
	assert.Equal(t, "Compress the chat context now (archives history)", byName["compact"])
	assert.Equal(t, "Summarize the whole chat context into a fresh summary (archives all history)", byName["cleanup_context"])
}

// TestMenuCommands_NamesSatisfyBotAPICharset keeps the Bot API contract for
// both menu views: names of 1-32 chars from [a-z0-9_] with non-empty
// descriptions.
func TestMenuCommands_NamesSatisfyBotAPICharset(t *testing.T) {
	valid := regexp.MustCompile(`^[a-z0-9_]{1,32}$`)
	for _, includeAdmin := range []bool{false, true} {
		for _, entry := range menuCommands(includeAdmin) {
			assert.Regexp(t, valid, entry.Command)
			assert.NotEmpty(t, entry.Description)
		}
	}
}
