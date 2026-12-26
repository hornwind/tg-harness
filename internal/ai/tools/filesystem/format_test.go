package filesystem

import (
	"fmt"
	"io/fs"
	"runtime"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
)

func TestFoundationFormatBytesGolden(t *testing.T) {
	const (
		kib = int64(1024)
		mib = kib * 1024
		gib = mib * 1024
		tib = gib * 1024
	)

	cases := []struct {
		name string
		size int64
		want string
	}{
		{name: "zero", size: 0, want: "0 bytes"},
		{name: "one byte", size: 1, want: "1 bytes"},
		{name: "below kib", size: 500, want: "500 bytes"},
		{name: "just below kib", size: 1023, want: "1023 bytes"},
		{name: "one kib", size: kib, want: "1.00 KB"},
		{name: "fractional kib", size: 1500, want: "1.46 KB"},
		{name: "one mib", size: mib, want: "1.00 MB"},
		{name: "one gib", size: gib, want: "1.00 GB"},
		{name: "one tib", size: tib, want: "1.00 TB"},
		{name: "large tib", size: tib * 2, want: "2.00 TB"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, formatBytes(tc.size))
		})
	}
}

func TestFoundationFormatTimestamp(t *testing.T) {
	assert.Equal(t, "", formatTimestamp(time.Time{}))

	localTime := time.Date(2025, time.April, 12, 14, 30, 45, 0, time.Local)
	_, localOffset := localTime.Zone()
	localSign := "+"
	if localOffset < 0 {
		localSign = "-"
		localOffset = -localOffset
	}
	localWant := fmt.Sprintf(
		"Sat Apr 12 2025 14:30:45 %s%02d:%02d",
		localSign, localOffset/3600, (localOffset%3600)/60,
	)
	assert.Equal(t, localWant, formatTimestamp(localTime))

	fixed := time.Date(2025, time.April, 12, 23, 30, 45, 0, time.FixedZone("UTC+3", 3*3600))
	localConverted := fixed.Local()
	_, convertedOffset := localConverted.Zone()
	convertedSign := "+"
	if convertedOffset < 0 {
		convertedSign = "-"
		convertedOffset = -convertedOffset
	}
	convertedWant := fmt.Sprintf(
		"%s %s %02d %04d %02d:%02d:%02d %s%02d:%02d",
		localConverted.Weekday().String()[:3],
		localConverted.Month().String()[:3],
		localConverted.Day(),
		localConverted.Year(),
		localConverted.Hour(),
		localConverted.Minute(),
		localConverted.Second(),
		convertedSign,
		convertedOffset/3600,
		(convertedOffset%3600)/60,
	)
	assert.Equal(t, convertedWant, formatTimestamp(fixed))
}

func TestFoundationFormatPermissions(t *testing.T) {
	if runtime.GOOS == "windows" {
		assert.Equal(t, "", formatPermissions(0o644))
		return
	}

	cases := []struct {
		name string
		mode fs.FileMode
		want string
	}{
		{name: "regular rw", mode: 0o644, want: "0644"},
		{name: "executable", mode: 0o755, want: "0755"},
		{name: "owner only", mode: 0o600, want: "0600"},
		{name: "zero permissions", mode: 0o000, want: "00"},
		{name: "directory type bits excluded", mode: fs.ModeDir | 0o755, want: "0755"},
		{name: "symlink type bits excluded", mode: fs.ModeSymlink | 0o777, want: "0777"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, formatPermissions(tc.mode))
		})
	}
}
