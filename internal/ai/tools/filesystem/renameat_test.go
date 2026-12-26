//go:build unix

package filesystem

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func renameatTestRoots(t *testing.T) (string, string) {
	t.Helper()
	base := t.TempDir()
	first := filepath.Join(base, "first")
	second := filepath.Join(base, "second")
	require.NoError(t, os.MkdirAll(first, 0o755))
	require.NoError(t, os.MkdirAll(second, 0o755))
	return fsTestCanonical(t, first), fsTestCanonical(t, second)
}

func TestMoveFileCrossRootMovesOverwritesAndRejectsRoots(t *testing.T) {
	rootA, rootB := renameatTestRoots(t)
	service := NewService([]string{rootA, rootB})

	src := filepath.Join(rootA, "src.txt")
	dst := filepath.Join(rootB, "dst.txt")
	fsTestWrite(t, src, "cross-root content")
	fsTestWrite(t, dst, "old destination")
	output, err := service.moveFile(context.Background(), src, dst)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully moved %s to %s", src, dst), output)
	_, statErr := os.Stat(src)
	assert.True(t, os.IsNotExist(statErr))
	data, err := os.ReadFile(dst)
	require.NoError(t, err)
	assert.Equal(t, "cross-root content", string(data))

	dirSrc := filepath.Join(rootA, "dir-src")
	fsTestWrite(t, filepath.Join(dirSrc, "nested", "file.txt"), "nested")
	dirDst := filepath.Join(rootB, "dir-dst")
	output, err = service.moveFile(context.Background(), dirSrc, dirDst)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully moved %s to %s", dirSrc, dirDst), output)
	_, statErr = os.Stat(dirSrc)
	assert.True(t, os.IsNotExist(statErr))
	data, err = os.ReadFile(filepath.Join(dirDst, "nested", "file.txt"))
	require.NoError(t, err)
	assert.Equal(t, "nested", string(data))

	missingSrc := filepath.Join(rootA, "missing.txt")
	missingDst := filepath.Join(rootB, "missing-out.txt")
	_, err = service.moveFile(context.Background(), missingSrc, missingDst)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "move_file")
	assert.Contains(t, err.Error(), "Allowed directories")
	_, statErr = os.Stat(missingDst)
	assert.True(t, os.IsNotExist(statErr))

	missingParentDst := filepath.Join(rootB, "no-parent", "dst.txt")
	_, err = service.moveFile(context.Background(), dst, missingParentDst)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "destination parent directory")
	_, statErr = os.Stat(filepath.Join(rootB, "no-parent"))
	assert.True(t, os.IsNotExist(statErr))

	conflictDir := filepath.Join(rootB, "conflict")
	fsTestWrite(t, filepath.Join(conflictDir, "inside.txt"), "keep")
	conflictFile := filepath.Join(rootA, "conflict-file.txt")
	fsTestWrite(t, conflictFile, "move me")
	_, err = service.moveFile(context.Background(), conflictFile, conflictDir)
	require.Error(t, err)
	data, err = os.ReadFile(conflictFile)
	require.NoError(t, err)
	assert.Equal(t, "move me", string(data))

	_, err = service.moveFile(context.Background(), rootA, filepath.Join(rootB, "moved-root"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "allowed root")
	_, err = service.moveFile(context.Background(), conflictFile, rootB)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "allowed root")
	data, err = os.ReadFile(conflictFile)
	require.NoError(t, err)
	assert.Equal(t, "move me", string(data))
}

func TestMoveFileCrossRootRejectsExistingDestinationDirectory(t *testing.T) {
	cases := []struct {
		name         string
		sourceIsDir  bool
		destNonEmpty bool
	}{
		{name: "empty directory with file source"},
		{name: "empty directory with directory source", sourceIsDir: true},
		{name: "non-empty directory with file source", destNonEmpty: true},
		{name: "non-empty directory with directory source", sourceIsDir: true, destNonEmpty: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rootA, rootB := renameatTestRoots(t)
			service := NewService([]string{rootA, rootB})
			src := filepath.Join(rootA, "src")
			if tc.sourceIsDir {
				fsTestWrite(t, filepath.Join(src, "child.txt"), "source child")
			} else {
				fsTestWrite(t, src, "source file")
			}
			dst := filepath.Join(rootB, "dst")
			require.NoError(t, os.MkdirAll(dst, 0o755))
			if tc.destNonEmpty {
				fsTestWrite(t, filepath.Join(dst, "existing.txt"), "destination keep")
			}

			_, err := service.moveFile(context.Background(), src, dst)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "move_file")
			assert.Contains(t, err.Error(), "destination")
			assert.Contains(t, err.Error(), dst)
			assert.Contains(t, err.Error(), "existing directory")
			assert.Contains(t, err.Error(), "Allowed directories")
			assert.Contains(t, err.Error(), "retry")

			if tc.sourceIsDir {
				data, readErr := os.ReadFile(filepath.Join(src, "child.txt"))
				require.NoError(t, readErr)
				assert.Equal(t, "source child", string(data))
			} else {
				data, readErr := os.ReadFile(src)
				require.NoError(t, readErr)
				assert.Equal(t, "source file", string(data))
			}
			if tc.destNonEmpty {
				data, readErr := os.ReadFile(filepath.Join(dst, "existing.txt"))
				require.NoError(t, readErr)
				assert.Equal(t, "destination keep", string(data))
			} else {
				entries, readErr := os.ReadDir(dst)
				require.NoError(t, readErr)
				assert.Empty(t, entries)
			}
			info, statErr := os.Stat(dst)
			require.NoError(t, statErr)
			assert.True(t, info.IsDir())
		})
	}
}

func TestRenameatRejectsSwappedEscapingParentsAndBadParentTypes(t *testing.T) {
	rootA, rootB := renameatTestRoots(t)
	service := NewService([]string{rootA, rootB})
	resolvedA, err := service.ResolvePath(rootA, "path")
	require.NoError(t, err)
	resolvedB, err := service.ResolvePath(rootB, "path")
	require.NoError(t, err)

	outsideDir := t.TempDir()
	outsideSrc := filepath.Join(outsideDir, "src.txt")
	fsTestWrite(t, outsideSrc, "outside secret")

	t.Run("source parent swapped to escaping symlink", func(t *testing.T) {
		parentDir := filepath.Join(rootA, "source-parent")
		fsTestWrite(t, filepath.Join(parentDir, "src.txt"), "inside")
		require.NoError(t, os.RemoveAll(parentDir))
		fsTestSymlink(t, outsideDir, parentDir)

		err := renameat(resolvedA.Root.Handle, resolvedB.Root.Handle, "source-parent/src.txt", "dst.txt")
		require.Error(t, err)
		assert.Contains(t, strings.ToLower(err.Error()), "escape")
		data, readErr := os.ReadFile(outsideSrc)
		require.NoError(t, readErr)
		assert.Equal(t, "outside secret", string(data))
		_, statErr := os.Stat(filepath.Join(rootB, "dst.txt"))
		assert.True(t, os.IsNotExist(statErr))
	})

	t.Run("destination parent swapped to escaping symlink", func(t *testing.T) {
		src := filepath.Join(rootA, "move-me.txt")
		fsTestWrite(t, src, "move me")
		destParent := filepath.Join(rootB, "dest-parent")
		require.NoError(t, os.MkdirAll(destParent, 0o755))
		require.NoError(t, os.RemoveAll(destParent))
		fsTestSymlink(t, outsideDir, destParent)

		err := renameat(resolvedA.Root.Handle, resolvedB.Root.Handle, "move-me.txt", "dest-parent/stolen.txt")
		require.Error(t, err)
		assert.Contains(t, strings.ToLower(err.Error()), "escape")
		data, readErr := os.ReadFile(src)
		require.NoError(t, readErr)
		assert.Equal(t, "move me", string(data))
		_, statErr := os.Stat(filepath.Join(outsideDir, "stolen.txt"))
		assert.True(t, os.IsNotExist(statErr))
	})

	t.Run("destination parent is not a directory", func(t *testing.T) {
		src := filepath.Join(rootA, "not-dir-source.txt")
		fsTestWrite(t, src, "source")
		notDir := filepath.Join(rootB, "not-a-dir")
		fsTestWrite(t, notDir, "file")

		err := renameat(resolvedA.Root.Handle, resolvedB.Root.Handle, "not-dir-source.txt", "not-a-dir/dst.txt")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not a directory")
		data, readErr := os.ReadFile(src)
		require.NoError(t, readErr)
		assert.Equal(t, "source", string(data))
	})

	t.Run("root endpoint rejected", func(t *testing.T) {
		err := renameat(resolvedA.Root.Handle, resolvedB.Root.Handle, ".", "dst.txt")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "allowed root")
	})

	t.Run("existing destination directory rejected", func(t *testing.T) {
		src := filepath.Join(rootA, "dir-source")
		fsTestWrite(t, filepath.Join(src, "child.txt"), "source child")
		dst := filepath.Join(rootB, "existing-empty-dir")
		require.NoError(t, os.MkdirAll(dst, 0o755))

		err := renameat(resolvedA.Root.Handle, resolvedB.Root.Handle, "dir-source", "existing-empty-dir")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "destination")
		assert.Contains(t, err.Error(), "existing directory")
		assert.Contains(t, err.Error(), "retry")

		data, readErr := os.ReadFile(filepath.Join(src, "child.txt"))
		require.NoError(t, readErr)
		assert.Equal(t, "source child", string(data))
		entries, readErr := os.ReadDir(dst)
		require.NoError(t, readErr)
		assert.Empty(t, entries)
	})
}

func TestMoveFileCrossRootDeviceMismatch(t *testing.T) {
	deviceID := func(path string) (string, bool) {
		info, err := os.Stat(path)
		if err != nil {
			return "", false
		}
		stat, ok := info.Sys().(*syscall.Stat_t)
		if !ok {
			return "", false
		}
		return fmt.Sprintf("%d", stat.Dev), true
	}

	rootA := fsTestCanonical(t, t.TempDir())
	shmBase, err := os.MkdirTemp("/dev/shm", "tg-fs-exdev-*")
	if err != nil {
		t.Skipf("no writable /dev/shm for cross-device test: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(shmBase) })
	rootB := fsTestCanonical(t, shmBase)
	deviceA, okA := deviceID(rootA)
	deviceB, okB := deviceID(rootB)
	if !okA || !okB || deviceA == deviceB {
		t.Skipf("test roots share a filesystem (devices %s and %s); skipping EXDEV check", deviceA, deviceB)
	}

	service := NewService([]string{rootA, rootB})
	src := filepath.Join(rootA, "exdev.txt")
	dst := filepath.Join(rootB, "exdev.txt")
	fsTestWrite(t, src, "cross-device")
	_, err = service.moveFile(context.Background(), src, dst)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "descriptor-relative rename failed")
	assert.Contains(t, strings.ToLower(err.Error()), "cross-device")
	data, readErr := os.ReadFile(src)
	require.NoError(t, readErr)
	assert.Equal(t, "cross-device", string(data))
	_, statErr := os.Stat(dst)
	assert.True(t, os.IsNotExist(statErr))
}

func TestWriteAndEditRejectFIFOWithoutHangingOrTruncating(t *testing.T) {
	service, root := writeTestService(t)
	pipe := filepath.Join(root, "pipe")
	fsTestFIFO(t, pipe)

	infoBefore, err := os.Lstat(pipe)
	require.NoError(t, err)
	require.NotZero(t, infoBefore.Mode()&os.ModeNamedPipe)

	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		_, writeErr := service.writeFile(context.Background(), pipe, "payload")
		return writeErr
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a regular file")

	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		_, editErr := service.editFile(context.Background(), pipe, nil, false, false)
		return editErr
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a regular file")

	tools := writeToolsByName(t, service)
	writeInput := fmt.Sprintf(`{"path": %q, "content": "payload"}`, pipe)
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		_, callErr := tools["write_file"].Call(context.Background(), writeInput)
		return callErr
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a regular file")

	editInput := fmt.Sprintf(`{"path": %q, "edits": []}`, pipe)
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		_, callErr := tools["edit_file"].Call(context.Background(), editInput)
		return callErr
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a regular file")

	infoAfter, err := os.Lstat(pipe)
	require.NoError(t, err)
	assert.NotZero(t, infoAfter.Mode()&os.ModeNamedPipe)
	assert.Equal(t, infoBefore.Mode(), infoAfter.Mode())
}

func TestRenameatRejectsFIFODestinationParentWithoutBlocking(t *testing.T) {
	rootA, rootB := renameatTestRoots(t)
	service := NewService([]string{rootA, rootB})
	resolvedA, err := service.ResolvePath(rootA, "path")
	require.NoError(t, err)
	resolvedB, err := service.ResolvePath(rootB, "path")
	require.NoError(t, err)

	src := filepath.Join(rootA, "fifo-source.txt")
	fsTestWrite(t, src, "source content")
	fsTestFIFO(t, filepath.Join(rootB, "fifo-parent"))

	var renameErr error
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		renameErr = renameat(resolvedA.Root.Handle, resolvedB.Root.Handle, "fifo-source.txt", "fifo-parent/dst.txt")
		return renameErr
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a directory")
	_, statErr := os.Stat(filepath.Join(rootB, "fifo-parent", "dst.txt"))
	assert.Error(t, statErr)
	data, readErr := os.ReadFile(src)
	require.NoError(t, readErr)
	assert.Equal(t, "source content", string(data))
}
