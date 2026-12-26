//go:build linux

package filesystem

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/sys/unix"
)

func fsTestStatxBirthTime(t *testing.T, root *os.Root, rel string) (time.Time, bool) {
	t.Helper()
	file, err := root.Open(rel)
	require.NoError(t, err)
	defer func() { _ = file.Close() }()
	var statx unix.Statx_t
	require.NoError(t, unix.Statx(int(file.Fd()), "", unix.AT_EMPTY_PATH, unix.STATX_BTIME, &statx))
	if statx.Mask&unix.STATX_BTIME == 0 || (statx.Btime.Sec == 0 && statx.Btime.Nsec == 0) {
		return time.Time{}, false
	}
	return time.Unix(statx.Btime.Sec, int64(statx.Btime.Nsec)), true
}

func TestFoundationFileTimesRegularFileAndDirectory(t *testing.T) {
	rootDir := t.TempDir()
	root := fsTestOpenRoot(t, rootDir)
	fsTestWrite(t, filepath.Join(rootDir, "note.txt"), "hello")
	require.NoError(t, os.Mkdir(filepath.Join(rootDir, "subdir"), 0o755))

	info, err := root.Stat("note.txt")
	require.NoError(t, err)
	created, modified, accessed := fileTimes(root, "note.txt", info)
	assert.True(t, modified.Equal(info.ModTime()))
	stat, ok := info.Sys().(*syscall.Stat_t)
	require.True(t, ok)
	if sec, nsec := stat.Atim.Unix(); sec != 0 || nsec != 0 {
		assert.True(t, accessed.Equal(time.Unix(sec, nsec)))
	} else {
		assert.True(t, accessed.IsZero())
	}

	probeCreated, reported := fsTestStatxBirthTime(t, root, "note.txt")
	if reported {
		assert.False(t, created.IsZero())
		assert.True(t, created.Equal(probeCreated))
		assert.NotEmpty(t, formatTimestamp(created))
	} else {
		assert.True(t, created.IsZero())
	}

	dirInfo, err := root.Stat("subdir")
	require.NoError(t, err)
	dirCreated, dirModified, _ := fileTimes(root, "subdir", dirInfo)
	assert.True(t, dirModified.Equal(dirInfo.ModTime()))
	dirProbe, dirReported := fsTestStatxBirthTime(t, root, "subdir")
	if dirReported {
		assert.False(t, dirCreated.IsZero())
		assert.True(t, dirCreated.Equal(dirProbe))
		assert.NotEmpty(t, formatTimestamp(dirCreated))
	} else {
		assert.True(t, dirCreated.IsZero())
	}
}

func TestFoundationFileTimesSpecialFileNeverOpened(t *testing.T) {
	rootDir := t.TempDir()
	root := fsTestOpenRoot(t, rootDir)
	fsTestFIFO(t, filepath.Join(rootDir, "pipe"))

	info, err := root.Stat("pipe")
	require.NoError(t, err)
	require.False(t, info.Mode().IsRegular())
	require.False(t, info.IsDir())

	var created, modified, accessed time.Time
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		created, modified, accessed = fileTimes(root, "pipe", info)
		return nil
	})
	require.NoError(t, err)
	assert.True(t, created.IsZero())
	assert.True(t, modified.Equal(info.ModTime()))
	stat, ok := info.Sys().(*syscall.Stat_t)
	require.True(t, ok)
	if sec, nsec := stat.Atim.Unix(); sec != 0 || nsec != 0 {
		assert.True(t, accessed.Equal(time.Unix(sec, nsec)))
	} else {
		assert.True(t, accessed.IsZero())
	}

	nilRootCreated, nilRootModified, _ := fileTimes(nil, "pipe", info)
	assert.True(t, nilRootCreated.IsZero())
	assert.True(t, nilRootModified.Equal(info.ModTime()))
}

func TestFileTimesUnreadableRegularFileStillReportsBirthTime(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("running as root can read mode-000 files")
	}
	rootDir := t.TempDir()
	root := fsTestOpenRoot(t, rootDir)
	path := filepath.Join(rootDir, "secret.txt")
	fsTestWrite(t, path, "secret")
	probe, reported := fsTestStatxBirthTime(t, root, "secret.txt")
	if !reported {
		t.Skip("filesystem does not report birth time")
	}
	require.NoError(t, os.Chmod(path, 0o000))
	t.Cleanup(func() { _ = os.Chmod(path, 0o644) })

	info, err := root.Stat("secret.txt")
	require.NoError(t, err)
	require.True(t, info.Mode().IsRegular())
	created, modified, accessed := fileTimes(root, "secret.txt", info)
	assert.True(t, created.Equal(probe))
	assert.True(t, modified.Equal(info.ModTime()))
	stat, ok := info.Sys().(*syscall.Stat_t)
	require.True(t, ok)
	if sec, nsec := stat.Atim.Unix(); sec != 0 || nsec != 0 {
		assert.True(t, accessed.Equal(time.Unix(sec, nsec)))
	} else {
		assert.True(t, accessed.IsZero())
	}
}

func TestFileTimesStaleInfoAfterReplacementReportsNoBirthTime(t *testing.T) {
	rootDir := t.TempDir()
	root := fsTestOpenRoot(t, rootDir)
	path := filepath.Join(rootDir, "replace.txt")
	fsTestWrite(t, path, "original")
	staleInfo, err := root.Stat("replace.txt")
	require.NoError(t, err)
	_, reported := fsTestStatxBirthTime(t, root, "replace.txt")

	replacement := filepath.Join(rootDir, "replacement.txt")
	fsTestWrite(t, replacement, "replacement")
	require.NoError(t, os.Rename(replacement, path))

	created, modified, accessed := fileTimes(root, "replace.txt", staleInfo)
	assert.True(t, created.IsZero())
	assert.True(t, modified.Equal(staleInfo.ModTime()))
	stat, ok := staleInfo.Sys().(*syscall.Stat_t)
	require.True(t, ok)
	if sec, nsec := stat.Atim.Unix(); sec != 0 || nsec != 0 {
		assert.True(t, accessed.Equal(time.Unix(sec, nsec)))
	} else {
		assert.True(t, accessed.IsZero())
	}
	if !reported {
		t.Skip("filesystem does not report birth time; the stale-info check cannot detect a leaked birth time")
	}
}
