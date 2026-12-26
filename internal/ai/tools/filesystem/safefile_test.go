//go:build unix

package filesystem

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/sys/unix"
)

func fsTestFIFO(t *testing.T, path string) {
	t.Helper()
	if err := unix.Mkfifo(path, 0o600); err != nil {
		t.Skipf("FIFO creation is not supported in this environment: %v", err)
	}
}

func TestFoundationOpenRegularRead(t *testing.T) {
	rootDir := t.TempDir()
	root := fsTestOpenRoot(t, rootDir)
	fsTestWrite(t, filepath.Join(rootDir, "note.txt"), "content")

	file, err := openRegularRead(root, "note.txt")
	require.NoError(t, err)
	require.NotNil(t, file)
	data, err := io.ReadAll(file)
	require.NoError(t, err)
	assert.Equal(t, "content", string(data))
	info, err := file.Stat()
	require.NoError(t, err)
	assert.True(t, info.Mode().IsRegular())
	require.NoError(t, file.Close())

	require.NoError(t, os.Mkdir(filepath.Join(rootDir, "dir"), 0o755))
	file, err = openRegularRead(root, "dir")
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a regular file")

	file, err = openRegularRead(root, "missing.txt")
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "missing.txt")
	assert.Contains(t, err.Error(), "reading")

	fsTestFIFO(t, filepath.Join(rootDir, "pipe"))
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var readErr error
		file, readErr = openRegularRead(root, "pipe")
		return readErr
	})
	require.Error(t, err)
	assert.Nil(t, file)
	assert.Contains(t, err.Error(), "not a regular file")
}

func TestFoundationOpenRegularWriteCreatesAndPreservesExistingContent(t *testing.T) {
	rootDir := t.TempDir()
	root := fsTestOpenRoot(t, rootDir)
	fsTestWrite(t, filepath.Join(rootDir, "note.txt"), "original")

	file, err := openRegularWrite(root, "note.txt")
	require.NoError(t, err)
	require.NotNil(t, file)
	data, err := os.ReadFile(filepath.Join(rootDir, "note.txt"))
	require.NoError(t, err)
	assert.Equal(t, "original", string(data))
	require.NoError(t, file.Truncate(0))
	_, err = file.Seek(0, 0)
	require.NoError(t, err)
	_, err = file.WriteString("updated")
	require.NoError(t, err)
	require.NoError(t, file.Close())
	data, err = os.ReadFile(filepath.Join(rootDir, "note.txt"))
	require.NoError(t, err)
	assert.Equal(t, "updated", string(data))

	newFile, err := openRegularWrite(root, "new.txt")
	require.NoError(t, err)
	require.NotNil(t, newFile)
	_, err = newFile.WriteString("created")
	require.NoError(t, err)
	require.NoError(t, newFile.Close())
	data, err = os.ReadFile(filepath.Join(rootDir, "new.txt"))
	require.NoError(t, err)
	assert.Equal(t, "created", string(data))
	newInfo, err := os.Stat(filepath.Join(rootDir, "new.txt"))
	require.NoError(t, err)
	assert.True(t, newInfo.Mode().IsRegular())
	assert.Zero(t, newInfo.Mode().Perm()&0o111)

	file, err = openRegularWrite(root, filepath.Join("missing-parent", "child.txt"))
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "parent directory")
	_, statErr := os.Stat(filepath.Join(rootDir, "missing-parent", "child.txt"))
	assert.True(t, os.IsNotExist(statErr))

	require.NoError(t, os.Mkdir(filepath.Join(rootDir, "dir"), 0o755))
	file, err = openRegularWrite(root, "dir")
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a regular file")

	fsTestFIFO(t, filepath.Join(rootDir, "pipe"))
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var writeErr error
		file, writeErr = openRegularWrite(root, "pipe")
		return writeErr
	})
	require.Error(t, err)
	assert.Nil(t, file)
	assert.Contains(t, err.Error(), "not a regular file")
}

func TestFoundationOpenRegularDanglingSymlinkAndEscapeRejection(t *testing.T) {
	rootDir := t.TempDir()
	root := fsTestOpenRoot(t, rootDir)
	outsideDir := t.TempDir()
	outsideFile := filepath.Join(outsideDir, "secret.txt")
	fsTestWrite(t, outsideFile, "secret")

	fsTestSymlink(t, "created-target.txt", filepath.Join(rootDir, "in-root-link"))
	fsTestSymlink(t, outsideFile, filepath.Join(rootDir, "escape-link"))
	fsTestSymlink(t, filepath.Join(outsideDir, "new-file.txt"), filepath.Join(rootDir, "escape-dangling"))
	fsTestSymlink(t, outsideDir, filepath.Join(rootDir, "escape-dir"))

	file, err := openRegularRead(root, "in-root-link")
	assert.Nil(t, file)
	require.Error(t, err)

	file, err = openRegularRead(root, "escape-link")
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, strings.ToLower(err.Error()), "escape")

	file, err = openRegularRead(root, filepath.Join("escape-dir", "secret.txt"))
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, strings.ToLower(err.Error()), "escape")

	file, err = openRegularWrite(root, "in-root-link")
	require.NoError(t, err)
	require.NotNil(t, file)
	_, err = file.WriteString("via link")
	require.NoError(t, err)
	require.NoError(t, file.Close())
	data, err := os.ReadFile(filepath.Join(rootDir, "created-target.txt"))
	require.NoError(t, err)
	assert.Equal(t, "via link", string(data))
	linkInfo, err := os.Lstat(filepath.Join(rootDir, "in-root-link"))
	require.NoError(t, err)
	assert.NotZero(t, linkInfo.Mode()&os.ModeSymlink)

	file, err = openRegularRead(root, "in-root-link")
	require.NoError(t, err)
	data, err = io.ReadAll(file)
	require.NoError(t, err)
	assert.Equal(t, "via link", string(data))
	require.NoError(t, file.Close())

	file, err = openRegularWrite(root, "escape-link")
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, strings.ToLower(err.Error()), "escape")
	data, err = os.ReadFile(outsideFile)
	require.NoError(t, err)
	assert.Equal(t, "secret", string(data))

	file, err = openRegularWrite(root, "escape-dangling")
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, strings.ToLower(err.Error()), "escape")
	outsideNew := filepath.Join(outsideDir, "new-file.txt")
	_, statErr := os.Stat(outsideNew)
	assert.True(t, os.IsNotExist(statErr))

	file, err = openRegularWrite(root, filepath.Join("escape-dir", "new.txt"))
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, strings.ToLower(err.Error()), "escape")
}

func TestFoundationOpenDirectoryRejectsFIFOWithoutBlocking(t *testing.T) {
	rootDir := t.TempDir()
	root := fsTestOpenRoot(t, rootDir)
	require.NoError(t, os.Mkdir(filepath.Join(rootDir, "sub"), 0o755))

	dir, err := openDirectory(root, "sub")
	require.NoError(t, err)
	require.NotNil(t, dir)
	info, err := dir.Stat()
	require.NoError(t, err)
	assert.True(t, info.IsDir())
	require.NoError(t, dir.Close())

	dir, err = openDirectory(root, "missing")
	assert.Nil(t, dir)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "directory")

	fsTestFIFO(t, filepath.Join(rootDir, "pipe"))
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var openErr error
		dir, openErr = openDirectory(root, "pipe")
		return openErr
	})
	require.Error(t, err)
	assert.Nil(t, dir)
	assert.Contains(t, err.Error(), "not a directory")
}

func TestFoundationOpenExistingRegularWriteRequiresExistingRegularFile(t *testing.T) {
	rootDir := t.TempDir()
	root := fsTestOpenRoot(t, rootDir)
	existing := filepath.Join(rootDir, "note.txt")
	fsTestWrite(t, existing, "original")

	file, err := openExistingRegularWrite(root, "note.txt")
	require.NoError(t, err)
	require.NotNil(t, file)
	data, err := os.ReadFile(existing)
	require.NoError(t, err)
	assert.Equal(t, "original", string(data))
	require.NoError(t, file.Truncate(0))
	_, err = file.WriteString("updated")
	require.NoError(t, err)
	require.NoError(t, file.Close())
	data, err = os.ReadFile(existing)
	require.NoError(t, err)
	assert.Equal(t, "updated", string(data))

	file, err = openExistingRegularWrite(root, "missing.txt")
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "does not exist")
	assert.Contains(t, err.Error(), "re-read")
	assert.True(t, errors.Is(err, os.ErrNotExist))
	_, statErr := os.Stat(filepath.Join(rootDir, "missing.txt"))
	assert.True(t, os.IsNotExist(statErr))

	fsTestSymlink(t, "dangling-target.txt", filepath.Join(rootDir, "dangling-link.txt"))
	file, err = openExistingRegularWrite(root, "dangling-link.txt")
	assert.Nil(t, file)
	require.Error(t, err)
	assert.True(t, errors.Is(err, os.ErrNotExist))
	_, statErr = os.Stat(filepath.Join(rootDir, "dangling-target.txt"))
	assert.True(t, os.IsNotExist(statErr))

	require.NoError(t, os.Mkdir(filepath.Join(rootDir, "dir"), 0o755))
	file, err = openExistingRegularWrite(root, "dir")
	assert.Nil(t, file)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a regular file")

	fsTestFIFO(t, filepath.Join(rootDir, "pipe"))
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var openErr error
		file, openErr = openExistingRegularWrite(root, "pipe")
		return openErr
	})
	require.Error(t, err)
	assert.Nil(t, file)
	assert.Contains(t, err.Error(), "not a regular file")
}
