package graphmemory_test

import (
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
)

func TestUUIDSourceV4Shape(t *testing.T) {
	t.Parallel()
	seen := make(map[string]bool, 256)
	for range 256 {
		id, err := graphmemory.DefaultUUIDSource.NewUUID()
		if err != nil {
			t.Fatalf("NewUUID: %v", err)
		}
		if len(id) != 36 {
			t.Fatalf("uuid %q: length %d, want 36", id, len(id))
		}
		for _, pos := range []int{8, 13, 18, 23} {
			if id[pos] != '-' {
				t.Fatalf("uuid %q: position %d is %q, want a dash", id, pos, id[pos])
			}
		}
		if id[14] != '4' {
			t.Fatalf("uuid %q: version nibble %q, want '4'", id, id[14])
		}
		if variant := id[19]; strings.IndexByte("89ab", variant) < 0 {
			t.Fatalf("uuid %q: variant nibble %q, want one of 89ab", id, variant)
		}
		if seen[id] {
			t.Fatalf("uuid %q generated twice", id)
		}
		seen[id] = true
	}
}

func TestSystemClockReturnsUTC(t *testing.T) {
	t.Parallel()
	now := graphmemory.DefaultClock.Now()
	if now.Location() != time.UTC {
		t.Errorf("Now() location %v, want UTC", now.Location())
	}
}
