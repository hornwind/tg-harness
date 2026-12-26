//go:build linux

package filesystem

import (
	"io/fs"
	"os"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

func fileTimes(root *os.Root, rel string, info fs.FileInfo) (created, modified, accessed time.Time) {
	modified = info.ModTime()
	if stat, ok := info.Sys().(*syscall.Stat_t); ok && stat != nil {
		if sec, nsec := stat.Atim.Unix(); sec != 0 || nsec != 0 {
			accessed = time.Unix(sec, nsec)
		}
	}
	if root == nil || (!info.Mode().IsRegular() && !info.IsDir()) {
		return created, modified, accessed
	}

	file, err := root.OpenFile(rel, unix.O_PATH, 0)
	if err != nil {
		return created, modified, accessed
	}
	defer func() { _ = file.Close() }()

	openedInfo, err := file.Stat()
	if err != nil || (!openedInfo.Mode().IsRegular() && !openedInfo.IsDir()) || !os.SameFile(info, openedInfo) {
		return created, modified, accessed
	}

	var statx unix.Statx_t
	if err := unix.Statx(int(file.Fd()), "", unix.AT_EMPTY_PATH, unix.STATX_BTIME, &statx); err != nil {
		return created, modified, accessed
	}
	if statx.Mask&unix.STATX_BTIME != 0 && (statx.Btime.Sec != 0 || statx.Btime.Nsec != 0) {
		created = time.Unix(statx.Btime.Sec, int64(statx.Btime.Nsec))
	}
	return created, modified, accessed
}
