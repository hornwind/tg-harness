//go:build !linux

package filesystem

import (
	"io/fs"
	"os"
	"time"
)

func fileTimes(_ *os.Root, _ string, info fs.FileInfo) (created, modified, accessed time.Time) {
	modified = info.ModTime()
	return created, modified, accessed
}
