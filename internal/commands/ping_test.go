package commands

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPingCommand_RegisteredAdminFlagged(t *testing.T) {
	_, ok := Lookup("ping")
	require.True(t, ok, "ping must be present in the shared test-binary registry")
	assert.True(t, IsAdmin("ping"), "ping must carry the admin flag")
}

func TestPingCommand_DescriptionExact(t *testing.T) {
	cmd := &PingCommand{}
	assert.Equal(t, "Health probe (admin only)", cmd.Description())
}

func TestPingCommand_ExecuteReturnsPong(t *testing.T) {
	cmd := &PingCommand{}
	got, err := cmd.Execute(t.Context(), Request{ChatID: 111, Username: "alice"})
	require.NoError(t, err)
	assert.Equal(t, "pong", got)
}
