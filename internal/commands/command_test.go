package commands

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeCommand is a minimal Command used to exercise the registry.
type fakeCommand struct{ name string }

func (f *fakeCommand) Name() string                                         { return f.name }
func (f *fakeCommand) Description() string                                  { return "fake" }
func (f *fakeCommand) Execute(_ context.Context, _ Request) (string, error) { return "", nil }

// The registry is package-global and frozen after init; init-time
// registration in the test binary is exactly what the freeze contract
// permits. Two fixtures so registration order is observable.
func init() {
	Register(&fakeCommand{name: "registrytest"})
	Register(&fakeCommand{name: "registrytest2"})
}

func TestRegisterLookupRoundTrip(t *testing.T) {
	cmd, ok := Lookup("registrytest")
	require.True(t, ok)
	assert.Equal(t, "registrytest", cmd.Name())
}

func TestLookupMiss(t *testing.T) {
	_, ok := Lookup("nosuchcommand")
	assert.False(t, ok)
	_, ok = Lookup("")
	assert.False(t, ok)
}

func TestListReturnsCopy(t *testing.T) {
	got := List()
	require.NotEmpty(t, got)
	got[0] = nil // mutate the copy
	again := List()
	assert.NotNil(t, again[0], "List must return a defensive copy")
}

// Count-independent: future init-time registrations (e.g. the compact
// command) join the registry and must not break this relative-order check.
func TestListPreservesRegistrationOrder(t *testing.T) {
	var names []string
	for _, cmd := range List() {
		names = append(names, cmd.Name())
	}
	first := slices.Index(names, "registrytest")
	second := slices.Index(names, "registrytest2")
	require.GreaterOrEqual(t, first, 0)
	require.GreaterOrEqual(t, second, 0)
	assert.Less(t, first, second)
}

func TestRegisterInvalidNamePanics(t *testing.T) {
	tests := []string{"Compact", "my-command", "/compact", "", "co mpact"}
	for _, name := range tests {
		expectPanic(t, name)
	}
	expectPanic(t, strings.Repeat("a", 33)) // over the 32-char limit
}

func TestRegisterDuplicatePanics(t *testing.T) {
	require.Panics(t, func() { Register(&fakeCommand{name: "registrytest"}) })
}

// expectPanic asserts Register(cmd) panics for the given name.
func expectPanic(t *testing.T, name string) {
	t.Helper()
	t.Run(name, func(t *testing.T) {
		require.Panics(t, func() { Register(&fakeCommand{name: name}) })
	})
}
