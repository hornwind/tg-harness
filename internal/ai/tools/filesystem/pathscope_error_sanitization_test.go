package filesystem

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/tools/pathscope"
)

func assertSanitizedEscapeError(t *testing.T, message, raw string, fixture *serviceFixture) {
	t.Helper()
	assert.Contains(t, message, raw)
	assert.Contains(t, message, "access denied")
	assert.Contains(t, message, "Allowed directories:")
	assert.Contains(t, message, fixture.root)
	assert.Contains(t, message, fixture.second)
	assert.Contains(t, message, "use a path inside one of the allowed directories")
	assert.NotContains(t, message, fixture.outside)
	assert.NotContains(t, message, "secret.txt")
}

func TestResolvePathSanitizesOutsideTarget(t *testing.T) {
	fixture := newServiceFixture(t)
	raw := fsTestRawPath(fixture.root, "escape")

	resolved, err := fixture.service.ResolvePath(raw, "path")
	require.Error(t, err)
	assert.Equal(t, pathscope.Resolved{}, resolved)
	assertSanitizedEscapeError(t, err.Error(), raw, fixture)
}

func TestResolvePathTildeErrorsDoNotDiscloseHomeDirectory(t *testing.T) {
	home := filepath.Join(t.TempDir(), "private-home")
	fsTestWrite(t, filepath.Join(home, "secret.txt"), "secret")
	t.Setenv("HOME", home)

	allowed := filepath.Join(t.TempDir(), "allowed")
	require.NoError(t, os.Mkdir(allowed, 0o755))
	service := NewService([]string{allowed})

	raw := "~/secret.txt"
	resolved, err := service.ResolvePath(raw, "path")
	require.Error(t, err)
	assert.Equal(t, pathscope.Resolved{}, resolved)
	message := err.Error()
	assert.Contains(t, message, raw)
	assert.Contains(t, message, "access denied")
	assert.Contains(t, message, "Allowed directories:")
	assert.Contains(t, message, allowed)
	assert.Contains(t, message, "use a path inside one of the allowed directories")
	assert.NotContains(t, message, home)
	assert.NotContains(t, message, "private-home")

	empty := NewService(nil)
	resolved, err = empty.ResolvePath(raw, "path")
	require.Error(t, err)
	assert.Equal(t, pathscope.Resolved{}, resolved)
	message = err.Error()
	assert.Contains(t, message, raw)
	assert.Contains(t, message, "allowed directories list is empty")
	assert.Contains(t, message, "Allowed directories: (none configured)")
	assert.NotContains(t, message, home)
	assert.NotContains(t, message, "private-home")
}

func TestFilesystemToolsSanitizeOutsideTargetInErrors(t *testing.T) {
	fixture := newServiceFixture(t)
	tools := make(map[string]Tool)
	for _, tool := range append(NewReadTools(fixture.service), NewWriteTools(fixture.service)...) {
		tools[tool.Name()] = tool
	}
	raw := fsTestRawPath(fixture.root, "escape")
	cases := []struct {
		name  string
		tool  string
		input string
	}{
		{
			name:  "read_file",
			tool:  toolReadFile,
			input: fmt.Sprintf(`{"path": %q}`, raw),
		},
		{
			name:  "write_file",
			tool:  toolWriteFile,
			input: fmt.Sprintf(`{"path": %q, "content": "data"}`, raw),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tool := tools[tc.tool]
			require.NotNil(t, tool)
			out, err := tool.Call(t.Context(), tc.input)
			require.Error(t, err)
			assert.Empty(t, out)
			assertSanitizedEscapeError(t, err.Error(), raw, fixture)
		})
	}
}
