package filesystem

import (
	"fmt"
	"io/fs"
	"runtime"
	"time"
)

func formatBytes(size int64) string {
	if size < 1024 {
		return fmt.Sprintf("%d bytes", size)
	}
	units := [...]string{"KB", "MB", "GB", "TB"}
	value := float64(size) / 1024
	unit := 0
	for unit+1 < len(units) && value >= 1024 {
		value /= 1024
		unit++
	}
	return fmt.Sprintf("%.2f %s", value, units[unit])
}

func formatTimestamp(t time.Time) string {
	if t.IsZero() {
		return ""
	}
	return t.Local().Format("Mon Jan 02 2006 15:04:05 -07:00")
}

func formatPermissions(mode fs.FileMode) string {
	if runtime.GOOS == "windows" {
		return ""
	}
	return fmt.Sprintf("0%o", mode.Perm())
}
