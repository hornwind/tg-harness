package filesystem

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/tools/pathscope"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/logging"
)

func fsTestRawPath(parts ...string) string {
	return strings.Join(parts, string(os.PathSeparator))
}

func fsTestCanonical(t *testing.T, path string) string {
	t.Helper()
	abs, err := filepath.Abs(path)
	require.NoError(t, err)
	eval, err := filepath.EvalSymlinks(abs)
	require.NoError(t, err)
	return eval
}

func fsTestWrite(t *testing.T, path, content string) {
	t.Helper()
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
	require.NoError(t, os.WriteFile(path, []byte(content), 0o644))
}

func fsTestSymlink(t *testing.T, target, link string) {
	t.Helper()
	if err := os.Symlink(target, link); err != nil {
		t.Skipf("symlinks are not supported on this filesystem: %v", err)
	}
}

func fsTestCaptureLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, logs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return logs
}

func fsTestRunWithTimeout(t *testing.T, timeout time.Duration, fn func() error) error {
	t.Helper()
	done := make(chan error, 1)
	go func() {
		done <- fn()
	}()
	select {
	case err := <-done:
		return err
	case <-time.After(timeout):
		t.Fatalf("operation did not finish within %s", timeout)
		return nil
	}
}

func fsTestOpenRoot(t *testing.T, dir string) *os.Root {
	t.Helper()
	root, err := os.OpenRoot(dir)
	require.NoError(t, err)
	t.Cleanup(func() { _ = root.Close() })
	return root
}

type serviceFixture struct {
	service      *Service
	root         string
	second       string
	outside      string
	sibling      string
	rootResolved pathscope.Resolved
}

func newServiceFixture(t *testing.T) *serviceFixture {
	t.Helper()
	base := t.TempDir()
	rootDir := filepath.Join(base, "allowed")
	secondDir := filepath.Join(base, "second")
	outsideDir := filepath.Join(base, "outside")
	siblingDir := filepath.Join(base, "allowed-sibling")
	for _, dir := range []string{
		rootDir,
		filepath.Join(rootDir, "sub", "deep"),
		secondDir,
		outsideDir,
		siblingDir,
	} {
		require.NoError(t, os.MkdirAll(dir, 0o755))
	}
	fsTestWrite(t, filepath.Join(rootDir, "sub", "file"), "root file")
	fsTestWrite(t, filepath.Join(secondDir, "target.txt"), "second file")
	fsTestWrite(t, filepath.Join(outsideDir, "secret.txt"), "secret")
	fsTestWrite(t, filepath.Join(siblingDir, "secret.txt"), "sibling")

	fsTestSymlink(t, fsTestRawPath("sub", "deep"), filepath.Join(rootDir, "link"))
	fsTestSymlink(t, fsTestRawPath("sub", "file"), filepath.Join(rootDir, "alias"))
	fsTestSymlink(t, "missing-target", filepath.Join(rootDir, "dangling"))
	fsTestSymlink(t, "absent-dir", filepath.Join(rootDir, "dangle-dir"))
	fsTestSymlink(t, filepath.Join(outsideDir, "secret.txt"), filepath.Join(rootDir, "escape"))
	fsTestSymlink(t, fsTestRawPath("..", "outside", "secret.txt"), filepath.Join(rootDir, "escape-rel"))
	fsTestSymlink(t, fsTestRawPath("..", "outside"), filepath.Join(rootDir, "escape-parent"))
	fsTestSymlink(t, filepath.Join(secondDir, "target.txt"), filepath.Join(rootDir, "crosslink"))
	fsTestSymlink(t, filepath.Join(outsideDir, "new-file"), filepath.Join(rootDir, "escape-dangling"))

	canonicalRoot := fsTestCanonical(t, rootDir)
	canonicalSecond := fsTestCanonical(t, secondDir)
	service := NewService([]string{rootDir, secondDir})
	rootResolved, err := service.ResolvePath(canonicalRoot, "path")
	require.NoError(t, err)

	return &serviceFixture{
		service:      service,
		root:         canonicalRoot,
		second:       canonicalSecond,
		outside:      fsTestCanonical(t, outsideDir),
		sibling:      fsTestCanonical(t, siblingDir),
		rootResolved: rootResolved,
	}
}

func TestFoundationResultSuccessMetric(t *testing.T) {
	assert.Equal(t, metrics.ToolResult("success"), resultSuccess)
}

func TestFoundationNewServiceEmptyAllowlist(t *testing.T) {
	logs := fsTestCaptureLogs(t)
	service := NewService(nil)
	require.NotNil(t, service)
	assert.Empty(t, service.AllowedDirectories())
	assert.Empty(t, logs.All())

	resolved, err := service.ResolvePath("anything", "path")
	require.Error(t, err)
	assert.Equal(t, pathscope.Resolved{}, resolved)
	message := err.Error()
	assert.Contains(t, message, "allowed directories list is empty")
	assert.Contains(t, message, "Allowed directories: (none configured)")
	assert.Contains(t, message, "path")
	assert.Contains(t, message, `"anything"`)

	escapeErr := service.PathError("read_text_file", "path", "x", errors.New("path escapes from parent"))
	require.Error(t, escapeErr)
	assert.Contains(t, escapeErr.Error(), "access denied")
	assert.Contains(t, escapeErr.Error(), "Allowed directories: (none configured)")
}

func TestFoundationNewServiceDropsInvalidEntriesWithWarnings(t *testing.T) {
	logs := fsTestCaptureLogs(t)
	base := t.TempDir()
	allowedDir := filepath.Join(base, "allowed")
	require.NoError(t, os.MkdirAll(allowedDir, 0o755))
	filePath := filepath.Join(base, "not-a-directory.txt")
	fsTestWrite(t, filePath, "file")
	missingPath := filepath.Join(base, "missing-dir")

	service := NewService([]string{"", "   ", filePath, missingPath, allowedDir})
	require.NotNil(t, service)
	assert.Equal(t, []string{fsTestCanonical(t, allowedDir)}, service.AllowedDirectories())

	warnings := logs.FilterMessage("filesystem allowed directory entry dropped").All()
	require.Len(t, warnings, 4)
	reasons := make(map[string]string, len(warnings))
	for _, warning := range warnings {
		fields := warning.ContextMap()
		entry, ok := fields["entry"].(string)
		require.True(t, ok, "warning must carry the original entry")
		reason, ok := fields["reason"].(string)
		require.True(t, ok, "warning must carry a reason")
		assert.NotEmpty(t, reason)
		reasons[entry] = reason
	}
	assert.Contains(t, reasons, "")
	assert.Contains(t, reasons, "   ")
	assert.Contains(t, reasons, filePath)
	assert.Contains(t, reasons, missingPath)
	assert.Contains(t, reasons[filePath], "not a directory")
	assert.Contains(t, reasons[missingPath], "does not exist")

	summaries := logs.FilterMessage("filesystem allowed directory entries dropped").All()
	require.Len(t, summaries, 1)
	assert.Equal(t, int64(4), summaries[0].ContextMap()["count"])
}

func TestFoundationNewServiceExpandsTildeOnlyAsFirstComponent(t *testing.T) {
	logs := fsTestCaptureLogs(t)
	homeDir := t.TempDir()
	homeSub := filepath.Join(homeDir, "sub")
	require.NoError(t, os.MkdirAll(homeSub, 0o755))
	workDir := t.TempDir()
	literalTilde := filepath.Join(workDir, "~x")
	require.NoError(t, os.MkdirAll(literalTilde, 0o755))
	relativeDir := filepath.Join(workDir, "relative")
	require.NoError(t, os.MkdirAll(relativeDir, 0o755))

	t.Setenv("HOME", homeDir)
	t.Chdir(workDir)

	service := NewService([]string{"~", "~/sub", "~/missing", "~x", "relative"})
	assert.Equal(t, []string{
		fsTestCanonical(t, homeDir),
		fsTestCanonical(t, homeSub),
		fsTestCanonical(t, literalTilde),
		fsTestCanonical(t, relativeDir),
	}, service.AllowedDirectories())

	warnings := logs.FilterMessage("filesystem allowed directory entry dropped").All()
	require.Len(t, warnings, 1)
	fields := warnings[0].ContextMap()
	assert.Equal(t, "~/missing", fields["entry"])
	assert.Contains(t, fields["reason"], "does not exist")
	summaries := logs.FilterMessage("filesystem allowed directory entries dropped").All()
	require.Len(t, summaries, 1)
	assert.Equal(t, int64(1), summaries[0].ContextMap()["count"])
}

func TestFoundationNewServiceDedupesPreservingFirstSeenOrder(t *testing.T) {
	logs := fsTestCaptureLogs(t)
	base := t.TempDir()
	firstDir := filepath.Join(base, "first")
	secondDir := filepath.Join(base, "second")
	require.NoError(t, os.MkdirAll(firstDir, 0o755))
	require.NoError(t, os.MkdirAll(secondDir, 0o755))
	alias := filepath.Join(base, "alias")
	fsTestSymlink(t, secondDir, alias)

	service := NewService([]string{firstDir, secondDir, firstDir, alias, secondDir})
	assert.Equal(t, []string{fsTestCanonical(t, firstDir), fsTestCanonical(t, secondDir)}, service.AllowedDirectories())
	assert.Empty(t, logs.FilterMessage("filesystem allowed directory entry dropped").All())
	assert.Empty(t, logs.FilterMessage("filesystem allowed directory entries dropped").All())
}

func TestFoundationNewServiceLogsAcceptedRoots(t *testing.T) {
	t.Run("canonicalized deduplicated expanded roots in order", func(t *testing.T) {
		base := t.TempDir()
		firstDir := filepath.Join(base, "first")
		secondDir := filepath.Join(base, "second")
		homeDir := filepath.Join(base, "home")
		homeSub := filepath.Join(homeDir, "sub")
		for _, dir := range []string{firstDir, secondDir, homeDir, homeSub} {
			require.NoError(t, os.MkdirAll(dir, 0o755))
		}
		aliasFirst := filepath.Join(base, "alias-first")
		aliasSecond := filepath.Join(base, "alias-second")
		fsTestSymlink(t, firstDir, aliasFirst)
		fsTestSymlink(t, secondDir, aliasSecond)
		droppedFile := filepath.Join(base, "not-a-directory.txt")
		fsTestWrite(t, droppedFile, "file")
		missingDir := filepath.Join(base, "missing")
		t.Setenv("HOME", homeDir)
		logs := fsTestCaptureLogs(t)

		service := NewService([]string{
			aliasFirst,
			"~/sub",
			secondDir,
			firstDir,
			aliasSecond,
			"",
			"   ",
			droppedFile,
			missingDir,
			"~/missing",
			"~",
		})
		expected := []string{
			fsTestCanonical(t, firstDir),
			fsTestCanonical(t, homeSub),
			fsTestCanonical(t, secondDir),
			fsTestCanonical(t, homeDir),
		}
		require.Equal(t, expected, service.AllowedDirectories())

		acceptedLogs := logs.FilterMessage("filesystem allowed directories accepted").All()
		require.Len(t, acceptedLogs, 1)
		fields := acceptedLogs[0].ContextMap()
		assert.Equal(t, int64(len(expected)), fields["count"])
		pathsValue, ok := fields["paths"]
		require.True(t, ok, "accepted-root log must carry paths")
		paths, ok := pathsValue.([]interface{})
		require.True(t, ok, "paths field must be a string array, got %T", pathsValue)
		loggedPaths := make([]string, 0, len(paths))
		for _, item := range paths {
			path, ok := item.(string)
			require.True(t, ok, "path element must be a string, got %T", item)
			loggedPaths = append(loggedPaths, path)
		}
		assert.Equal(t, expected, loggedPaths)

		for _, dropped := range []string{aliasFirst, aliasSecond, droppedFile, missingDir, "~/missing"} {
			assert.NotContains(t, loggedPaths, dropped)
		}
	})

	t.Run("empty accepted set logs nothing", func(t *testing.T) {
		logs := fsTestCaptureLogs(t)
		service := NewService([]string{"", "   ", filepath.Join(t.TempDir(), "missing")})
		assert.Empty(t, service.AllowedDirectories())
		assert.Empty(t, logs.FilterMessage("filesystem allowed directories accepted").All())
	})
}

func TestFoundationServiceResolvePathMatrix(t *testing.T) {
	fixture := newServiceFixture(t)
	root := fixture.root
	second := fixture.second

	successCases := []struct {
		name        string
		raw         string
		wantRoot    string
		wantRel     string
		wantDisplay string
	}{
		{
			name:        "root itself",
			raw:         root,
			wantRoot:    root,
			wantRel:     ".",
			wantDisplay: root,
		},
		{
			name:        "existing file",
			raw:         fsTestRawPath(root, "sub", "file"),
			wantRoot:    root,
			wantRel:     filepath.Join("sub", "file"),
			wantDisplay: filepath.Join(root, "sub", "file"),
		},
		{
			name:        "symlink parent with parent component",
			raw:         fsTestRawPath(root, "link", "..", "file"),
			wantRoot:    root,
			wantRel:     filepath.Join("sub", "file"),
			wantDisplay: filepath.Join(root, "sub", "file"),
		},
		{
			name:        "in-root symlink file",
			raw:         fsTestRawPath(root, "alias"),
			wantRoot:    root,
			wantRel:     filepath.Join("sub", "file"),
			wantDisplay: filepath.Join(root, "sub", "file"),
		},
		{
			name:        "nonexistent leaf",
			raw:         fsTestRawPath(root, "new.txt"),
			wantRoot:    root,
			wantRel:     "new.txt",
			wantDisplay: filepath.Join(root, "new.txt"),
		},
		{
			name:        "dangling leaf",
			raw:         fsTestRawPath(root, "dangling"),
			wantRoot:    root,
			wantRel:     "dangling",
			wantDisplay: filepath.Join(root, "dangling"),
		},
		{
			name:        "dangling intermediate",
			raw:         fsTestRawPath(root, "dangle-dir", "child.txt"),
			wantRoot:    root,
			wantRel:     filepath.Join("dangle-dir", "child.txt"),
			wantDisplay: filepath.Join(root, "dangle-dir", "child.txt"),
		},
		{
			name:        "cross-root symlink argument",
			raw:         fsTestRawPath(root, "crosslink"),
			wantRoot:    second,
			wantRel:     "target.txt",
			wantDisplay: filepath.Join(second, "target.txt"),
		},
		{
			name:        "second root itself",
			raw:         second,
			wantRoot:    second,
			wantRel:     ".",
			wantDisplay: second,
		},
	}

	for _, tc := range successCases {
		t.Run(tc.name, func(t *testing.T) {
			resolved, err := fixture.service.ResolvePath(tc.raw, "path")
			require.NoError(t, err)
			assert.Equal(t, tc.wantRoot, resolved.Root.DisplayPath)
			assert.NotNil(t, resolved.Root.Handle)
			assert.Equal(t, tc.wantRel, resolved.Relative)
			assert.Equal(t, tc.wantDisplay, resolved.DisplayPath)
		})
	}

	errorCases := []struct {
		name          string
		raw           string
		parameter     string
		wantSubstring string
	}{
		{
			name:          "empty path",
			raw:           "",
			parameter:     "path",
			wantSubstring: "empty or contains only whitespace",
		},
		{
			name:          "whitespace path",
			raw:           "   ",
			parameter:     "root_path",
			wantSubstring: "empty or contains only whitespace",
		},
		{
			name:          "NUL path",
			raw:           "bad\x00path",
			parameter:     "path",
			wantSubstring: "NUL",
		},
		{
			name:          "unresolved parent component",
			raw:           fsTestRawPath(root, "missing", "..", "file"),
			parameter:     "path",
			wantSubstring: "invalid path",
		},
		{
			name:          "sibling prefix",
			raw:           fsTestRawPath(fixture.sibling, "secret.txt"),
			parameter:     "path",
			wantSubstring: "access denied",
		},
		{
			name:          "escaping symlink",
			raw:           fsTestRawPath(root, "escape"),
			parameter:     "path",
			wantSubstring: "access denied",
		},
		{
			name:          "escaping parent symlink",
			raw:           fsTestRawPath(root, "escape-parent", "secret.txt"),
			parameter:     "path",
			wantSubstring: "access denied",
		},
		{
			name:          "path outside roots",
			raw:           fsTestRawPath(fixture.outside, "secret.txt"),
			parameter:     "path",
			wantSubstring: "access denied",
		},
	}

	for _, tc := range errorCases {
		t.Run(tc.name, func(t *testing.T) {
			resolved, err := fixture.service.ResolvePath(tc.raw, tc.parameter)
			require.Error(t, err)
			assert.Equal(t, pathscope.Resolved{}, resolved)
			message := err.Error()
			assert.Contains(t, message, tc.parameter)
			assert.Contains(t, message, tc.wantSubstring)
			assert.Contains(t, message, "Allowed directories:")
			assert.Contains(t, message, root)
			assert.Contains(t, message, second)
		})
	}
}

func TestFoundationServiceResolvePathRelativePreservesRawComponents(t *testing.T) {
	fixture := newServiceFixture(t)
	t.Chdir(fixture.root)

	resolved, err := fixture.service.ResolvePath(fsTestRawPath("sub", "file"), "path")
	require.NoError(t, err)
	assert.Equal(t, fixture.root, resolved.Root.DisplayPath)
	assert.Equal(t, filepath.Join("sub", "file"), resolved.Relative)
	assert.Equal(t, filepath.Join(fixture.root, "sub", "file"), resolved.DisplayPath)

	linked, err := fixture.service.ResolvePath(fsTestRawPath("link", "..", "file"), "path")
	require.NoError(t, err)
	assert.Equal(t, filepath.Join("sub", "file"), linked.Relative)

	_, err = fixture.service.ResolvePath(fsTestRawPath("missing", "..", "file"), "path")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid path")
	assert.Contains(t, err.Error(), "Allowed directories:")

	_, err = fixture.service.ResolvePath("escape-rel", "path")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "access denied")
	assert.Contains(t, err.Error(), "Allowed directories:")

	_, err = fixture.service.ResolvePath(fsTestRawPath("..", "outside", "secret.txt"), "path")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "access denied")
}

func TestFoundationServiceResolvePathTilde(t *testing.T) {
	homeDir := t.TempDir()
	workDir := t.TempDir()
	fsTestWrite(t, filepath.Join(homeDir, "note.txt"), "note")
	fsTestWrite(t, filepath.Join(workDir, "~x"), "literal")
	t.Setenv("HOME", homeDir)
	t.Chdir(workDir)

	service := NewService([]string{homeDir, workDir})
	canonicalHome := fsTestCanonical(t, homeDir)
	canonicalWork := fsTestCanonical(t, workDir)

	resolved, err := service.ResolvePath("~/note.txt", "path")
	require.NoError(t, err)
	assert.Equal(t, canonicalHome, resolved.Root.DisplayPath)
	assert.Equal(t, "note.txt", resolved.Relative)
	assert.Equal(t, filepath.Join(canonicalHome, "note.txt"), resolved.DisplayPath)

	homeResolved, err := service.ResolvePath("~", "path")
	require.NoError(t, err)
	assert.Equal(t, canonicalHome, homeResolved.Root.DisplayPath)
	assert.Equal(t, ".", homeResolved.Relative)

	literalResolved, err := service.ResolvePath("~x", "path")
	require.NoError(t, err)
	assert.Equal(t, canonicalWork, literalResolved.Root.DisplayPath)
	assert.Equal(t, "~x", literalResolved.Relative)
	assert.Equal(t, filepath.Join(canonicalWork, "~x"), literalResolved.DisplayPath)
}

func TestFoundationServiceStatResolved(t *testing.T) {
	fixture := newServiceFixture(t)
	service := fixture.service

	info, err := service.StatResolved(fixture.rootResolved)
	require.NoError(t, err)
	assert.True(t, info.IsDir())

	fileResolved, err := service.ResolvePath(fsTestRawPath(fixture.root, "sub", "file"), "path")
	require.NoError(t, err)
	info, err = service.StatResolved(fileResolved)
	require.NoError(t, err)
	assert.False(t, info.IsDir())
	assert.Equal(t, int64(len("root file")), info.Size())

	aliasResolved, err := service.ResolvePath(fsTestRawPath(fixture.root, "alias"), "path")
	require.NoError(t, err)
	info, err = service.StatResolved(aliasResolved)
	require.NoError(t, err)
	assert.Equal(t, int64(len("root file")), info.Size())

	danglingResolved, err := service.ResolvePath(fsTestRawPath(fixture.root, "dangling"), "path")
	require.NoError(t, err)
	_, err = service.StatResolved(danglingResolved)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "confined root")
	assert.Contains(t, err.Error(), danglingResolved.DisplayPath)
}

func TestFoundationServicePathError(t *testing.T) {
	fixture := newServiceFixture(t)
	service := fixture.service

	assert.Nil(t, service.PathError("read_text_file", "path", "x", nil))

	rawPath := fsTestRawPath(fixture.root, "escape-dangling")
	escapeErr := service.PathError("write_file", "path", rawPath, errors.New("path escapes from parent"))
	require.Error(t, escapeErr)
	message := escapeErr.Error()
	assert.Contains(t, message, "write_file")
	assert.Contains(t, message, "path")
	assert.Contains(t, message, rawPath)
	assert.Contains(t, message, "access denied")
	assert.Contains(t, message, "Allowed directories:")
	assert.Contains(t, message, fixture.root)
	assert.Contains(t, message, fixture.second)
	assert.NotContains(t, message, "escapes from parent")

	resolved, err := service.ResolvePath(rawPath, "path")
	require.NoError(t, err)
	_, statErr := service.StatResolved(resolved)
	require.Error(t, statErr)
	translated := service.PathError("write_file", "path", rawPath, statErr)
	require.Error(t, translated)
	assert.Contains(t, translated.Error(), "access denied")
	assert.Contains(t, translated.Error(), "Allowed directories:")
	assert.NotContains(t, translated.Error(), "escapes from parent")

	genericErr := service.PathError("read_text_file", "path", "missing.txt", errors.New("permission denied"))
	require.Error(t, genericErr)
	genericMessage := genericErr.Error()
	assert.Contains(t, genericMessage, "read_text_file")
	assert.Contains(t, genericMessage, "path")
	assert.Contains(t, genericMessage, "missing.txt")
	assert.Contains(t, genericMessage, "permission denied")
	assert.Contains(t, genericMessage, "Allowed directories:")
	assert.Contains(t, genericMessage, "check that the path exists")
	assert.NotContains(t, genericMessage, "access denied")
}

func TestFoundationServicePathErrorIgnoresUserControlledPaths(t *testing.T) {
	fixture := newServiceFixture(t)
	for _, name := range []string{"outside root.txt", "escapes from parent"} {
		missing := filepath.Join(fixture.root, name)
		resolved, err := fixture.service.ResolvePath(missing, "path")
		require.NoError(t, err)
		_, statErr := fixture.service.StatResolved(resolved)
		require.Error(t, statErr)
		translated := fixture.service.PathError("read_file", "path", missing, statErr)
		require.Error(t, translated)
		assert.NotContains(t, translated.Error(), "access denied")
		assert.Contains(t, translated.Error(), "check that the path exists")
	}

	rawEscape := fsTestRawPath(fixture.root, "escape-dangling")
	resolved, err := fixture.service.ResolvePath(rawEscape, "path")
	require.NoError(t, err)
	_, statErr := fixture.service.StatResolved(resolved)
	require.Error(t, statErr)
	translated := fixture.service.PathError("write_file", "path", rawEscape, statErr)
	require.Error(t, translated)
	assert.Contains(t, translated.Error(), "access denied")
}

func TestFoundationServiceDirectoryNamesDoNotTriggerConfinementEscape(t *testing.T) {
	fixture := newServiceFixture(t)
	tools := make(map[string]Tool)
	for _, tool := range append(NewReadTools(fixture.service), NewWriteTools(fixture.service)...) {
		tools[tool.Name()] = tool
	}
	readFile := tools[toolReadFile]
	writeFile := tools[toolWriteFile]
	require.NotNil(t, readFile)
	require.NotNil(t, writeFile)

	for _, name := range []string{"outside root", "escapes from parent", "outside root.txt"} {
		t.Run(name, func(t *testing.T) {
			dir := filepath.Join(fixture.root, name)
			require.NoError(t, os.Mkdir(dir, 0o755))

			readInput := fmt.Sprintf(`{"path": %q}`, dir)
			_, err := readFile.Call(t.Context(), readInput)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "not a regular file")
			assert.NotContains(t, err.Error(), "access denied")

			writeInput := fmt.Sprintf(`{"path": %q, "content": "data"}`, dir)
			_, err = writeFile.Call(t.Context(), writeInput)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "not a regular file")
			assert.NotContains(t, err.Error(), "access denied")
		})
	}

	rawEscape := fsTestRawPath(fixture.root, "escape-dangling")
	_, readErr := readFile.Call(t.Context(), fmt.Sprintf(`{"path": %q}`, rawEscape))
	require.Error(t, readErr)
	assert.Contains(t, readErr.Error(), "access denied")
	_, writeErr := writeFile.Call(t.Context(), fmt.Sprintf(`{"path": %q, "content": "attacker"}`, rawEscape))
	require.Error(t, writeErr)
	assert.Contains(t, writeErr.Error(), "access denied")
}

func TestFoundationServiceWriteFileRejectsExistingFileTrailingSeparator(t *testing.T) {
	fixture := newServiceFixture(t)
	target := filepath.Join(fixture.root, "report.txt")
	fsTestWrite(t, target, "original")

	var writeTool Tool
	for _, candidate := range NewWriteTools(fixture.service) {
		if candidate.Name() == "write_file" {
			writeTool = candidate
			break
		}
	}
	require.NotNil(t, writeTool)

	rawPath := fsTestRawPath(target, "")
	input := fmt.Sprintf(`{"path": %q, "content": "replacement"}`, rawPath)
	outcome, err := writeTool.Call(t.Context(), input)
	require.Error(t, err)
	assert.Empty(t, outcome)
	assert.Contains(t, err.Error(), "directory separator")
	assert.Contains(t, err.Error(), "provide a file path")

	data, readErr := os.ReadFile(target)
	require.NoError(t, readErr)
	assert.Equal(t, "original", string(data))
}

func TestFoundationServiceAllowedDirectoriesReturnsCopy(t *testing.T) {
	fixture := newServiceFixture(t)
	got := fixture.service.AllowedDirectories()
	require.Equal(t, []string{fixture.root, fixture.second}, got)
	got[0] = "mutated"
	assert.Equal(t, fixture.root, fixture.service.AllowedDirectories()[0])
}

func TestFoundationServiceConcurrentAccess(t *testing.T) {
	fixture := newServiceFixture(t)
	service := fixture.service
	paths := []string{
		fsTestRawPath(fixture.root, "sub", "file"),
		fsTestRawPath(fixture.root, "link", "..", "file"),
		fsTestRawPath(fixture.root, "alias"),
		fsTestRawPath(fixture.root, "crosslink"),
	}

	err := fsTestRunWithTimeout(t, 10*time.Second, func() error {
		errCh := make(chan error, 8)
		var wg sync.WaitGroup
		for worker := 0; worker < 8; worker++ {
			wg.Add(1)
			go func(worker int) {
				defer wg.Done()
				for iteration := 0; iteration < 25; iteration++ {
					rawPath := paths[(worker+iteration)%len(paths)]
					resolved, resolveErr := service.ResolvePath(rawPath, "path")
					if resolveErr != nil {
						errCh <- fmt.Errorf("worker %d iteration %d resolve: %w", worker, iteration, resolveErr)
						return
					}
					info, statErr := service.StatResolved(resolved)
					if statErr != nil {
						errCh <- fmt.Errorf("worker %d iteration %d stat: %w", worker, iteration, statErr)
						return
					}
					if info == nil {
						errCh <- fmt.Errorf("worker %d iteration %d returned nil info", worker, iteration)
						return
					}
					if len(service.AllowedDirectories()) != 2 {
						errCh <- fmt.Errorf("worker %d iteration %d unexpected allowed directory count", worker, iteration)
						return
					}
					pathErr := service.PathError("read", "path", rawPath, errors.New("path escapes from parent"))
					if pathErr == nil || !strings.Contains(pathErr.Error(), "access denied") {
						errCh <- fmt.Errorf("worker %d iteration %d unexpected path error", worker, iteration)
						return
					}
				}
			}(worker)
		}
		wg.Wait()
		close(errCh)
		for err := range errCh {
			return err
		}
		return nil
	})
	require.NoError(t, err)
}
