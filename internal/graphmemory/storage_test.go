package graphmemory

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
)

// falkorStorageFor wraps a lazy driver root with the FalkorDB storage
// boundary: the production wiring shape construction sites outside this
// package build. Tests that need the real adapter behind the contracts
// use it instead of assembling the per-scope sets themselves.
func falkorStorageFor(root *driver.Root) Storage {
	return newFalkorStorage(root, similarityQueries{root: root})
}

// TestResolveGroupScopeValue pins the shared scope-resolution rule: nil
// resolves to the reserved default sentinel implicitly, the explicit
// underscore to the same sentinel explicitly, and every other value,
// including the explicit empty string, is preserved verbatim.
func TestResolveGroupScopeValue(t *testing.T) {
	t.Parallel()

	underscore := defaultGroupSentinel
	defaultDB := "default_db"
	chatGroup := "chat-123"
	empty := ""

	cases := []struct {
		name string
		in   *string
		want groupScope
	}{
		{"nil resolves to the implicit default sentinel", nil, groupScope{GroupID: defaultGroupSentinel}},
		{"explicit underscore resolves to the same sentinel, explicit", &underscore, groupScope{GroupID: defaultGroupSentinel, Explicit: true}},
		{"explicit default_db is kept verbatim", &defaultDB, groupScope{GroupID: "default_db", Explicit: true}},
		{"an ordinary group is kept verbatim", &chatGroup, groupScope{GroupID: "chat-123", Explicit: true}},
		{"the explicit empty string is preserved, never defaulted", &empty, groupScope{GroupID: "", Explicit: true}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := resolveGroupScopeValue(tc.in)
			if got != tc.want {
				t.Errorf("resolveGroupScopeValue(%v) = %+v, want %+v", tc.in, got, tc.want)
			}
		})
	}

	// A caller passing the sentinel explicitly is indistinguishable from
	// an unset group at the stored-identifier level by design: both carry
	// the reserved value, and only the explicitness flag tells them apart.
	t.Run("explicit sentinel shares the identifier with unset", func(t *testing.T) {
		t.Parallel()
		unset := resolveGroupScopeValue(nil)
		explicit := resolveGroupScopeValue(&underscore)
		if unset.GroupID != explicit.GroupID {
			t.Errorf("unset GroupID %q differs from explicit-underscore GroupID %q", unset.GroupID, explicit.GroupID)
		}
		if explicit.Explicit == unset.Explicit {
			t.Error("explicit underscore must set Explicit apart from the unset case")
		}
	})

	t.Run("resolution is deterministic across repeated calls", func(t *testing.T) {
		t.Parallel()
		for _, in := range []*string{nil, &underscore, &chatGroup, &empty} {
			first := resolveGroupScopeValue(in)
			second := resolveGroupScopeValue(in)
			if first != second {
				t.Errorf("resolveGroupScopeValue(%v) not deterministic: %+v vs %+v", in, first, second)
			}
		}
	})
}
