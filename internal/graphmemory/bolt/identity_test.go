package bolt

import (
	"errors"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

func TestNodeKeyComposition(t *testing.T) {
	base := nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "u1"}

	if base != (nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "u1"}) {
		t.Fatal("identical node identities compare unequal")
	}
	variants := map[string]nodeKey{
		"another kind":  {kind: kindEpisodicNode, groupID: "g1", uuid: "u1"},
		"another group": {kind: kindEntityNode, groupID: "g2", uuid: "u1"},
		"another uuid":  {kind: kindEntityNode, groupID: "g1", uuid: "u2"},
	}
	for name, variant := range variants {
		t.Run(name, func(t *testing.T) {
			if base == variant {
				t.Fatal("node identities differing in one component compare equal")
			}
			seen := map[nodeKey]bool{base: true, variant: true}
			if len(seen) != 2 {
				t.Fatal("node identities differing in one component collide as map keys")
			}
		})
	}
}

func TestRelKeyComposition(t *testing.T) {
	base := relKey{kind: relRelatesTo, groupID: "g1", uuid: "r1"}
	variants := map[string]relKey{
		"another type":  {kind: relMentions, groupID: "g1", uuid: "r1"},
		"another group": {kind: relRelatesTo, groupID: "g2", uuid: "r1"},
		"another uuid":  {kind: relRelatesTo, groupID: "g1", uuid: "r2"},
	}
	for name, variant := range variants {
		t.Run(name, func(t *testing.T) {
			if base == variant {
				t.Fatal("relationship identities differing in one component compare equal")
			}
		})
	}
}

func TestGuardKeyParts(t *testing.T) {
	tests := []struct {
		name  string
		left  []string
		right []string
	}{
		{
			name:  "shifted boundary between group and uuid",
			left:  []string{string(kindEntityNode), "ab", "c"},
			right: []string{string(kindEntityNode), "a", "bc"},
		},
		{
			name:  "empty part versus absent part",
			left:  []string{"Entity", "", ""},
			right: []string{"Entity", ""},
		},
		{
			name:  "no parts versus one empty part",
			left:  nil,
			right: []string{""},
		},
		{
			name:  "type absorbs the separator",
			left:  []string{"Entity|", "g", "u"},
			right: []string{"Entity", "|g", "u"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got, other := guardKey(tc.left...), guardKey(tc.right...); got == other {
				t.Fatalf("distinct part lists collide on %q", got)
			}
		})
	}

	// Identities that differ only in the partition must not share a guard
	// key: the whole point of the guard is per-identity serialization.
	left := guardKey(string(kindEntityNode), "g1", "u1")
	right := guardKey(string(kindEntityNode), "g2", "u1")
	if left == right {
		t.Fatalf("guard keys ignore the group partition: %q", left)
	}
	if same := guardKey(string(kindEntityNode), "g1", "u1"); same != left {
		t.Fatalf("guard key is not deterministic: %q and %q", left, same)
	}
}

func TestEndpointKinds(t *testing.T) {
	tests := []struct {
		rel    relKind
		source nodeKind
		target nodeKind
	}{
		{rel: relRelatesTo, source: kindEntityNode, target: kindEntityNode},
		{rel: relMentions, source: kindEpisodicNode, target: kindEntityNode},
		{rel: relHasMember, source: kindCommunityNode, target: kindEntityNode},
		{rel: relHasEpisode, source: kindSagaNode, target: kindEpisodicNode},
		{rel: relNextEpisode, source: kindEpisodicNode, target: kindEpisodicNode},
	}
	for _, tc := range tests {
		t.Run(string(tc.rel), func(t *testing.T) {
			source, target := endpointKinds(tc.rel)
			if source != tc.source || target != tc.target {
				t.Fatalf("endpointKinds = (%q, %q), want (%q, %q)", source, target, tc.source, tc.target)
			}
		})
	}

	if got := len(endpointKindsByRel); got != len(tests) {
		t.Fatalf("endpoint table has %d entries, want one per relationship kind (%d)", got, len(tests))
	}

	source, target := endpointKinds(relKind("UNKNOWN_KIND"))
	if source != "" || target != "" {
		t.Fatalf("unknown relationship kind reported endpoints (%q, %q)", source, target)
	}
}

func TestIdentityDescribeKeepsPartition(t *testing.T) {
	node := nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "n1"}
	for _, fragment := range []string{string(kindEntityNode), "n1", `"g1"`} {
		if !strings.Contains(node.describe(), fragment) {
			t.Fatalf("node identity description lacks %q: %s", fragment, node.describe())
		}
	}
	rel := relKey{kind: relMentions, groupID: "", uuid: "r1"}
	for _, fragment := range []string{string(relMentions), "r1", `""`} {
		if !strings.Contains(rel.describe(), fragment) {
			t.Fatalf("relationship identity description lacks %q: %s", fragment, rel.describe())
		}
	}
}

func TestStageRelEndpoints(t *testing.T) {
	key := relKey{kind: relRelatesTo, groupID: "g1", uuid: "r1"}
	pair := endpointPair{sourceUUID: "s1", targetUUID: "t1"}

	t.Run("first row stages its pair", func(t *testing.T) {
		staged := map[relKey]endpointPair{}
		if err := stageRelEndpoints(staged, key, pair); err != nil {
			t.Fatalf("staging the first row failed: %v", err)
		}
		if got := staged[key]; got != pair {
			t.Fatalf("staged pair = %+v, want %+v", got, pair)
		}
	})

	t.Run("same pair merges", func(t *testing.T) {
		staged := map[relKey]endpointPair{}
		if err := stageRelEndpoints(staged, key, pair); err != nil {
			t.Fatalf("staging the first row failed: %v", err)
		}
		if err := stageRelEndpoints(staged, key, pair); err != nil {
			t.Fatalf("a repeated identity with the same pair was rejected: %v", err)
		}
		if got := staged[key]; got != pair {
			t.Fatalf("staged pair changed to %+v, want %+v", got, pair)
		}
	})

	conflicts := []struct {
		name    string
		changed endpointPair
	}{
		{name: "different source", changed: endpointPair{sourceUUID: "s2", targetUUID: "t1"}},
		{name: "different target", changed: endpointPair{sourceUUID: "s1", targetUUID: "t2"}},
		{name: "different both", changed: endpointPair{sourceUUID: "s2", targetUUID: "t2"}},
	}
	for _, tc := range conflicts {
		t.Run(tc.name, func(t *testing.T) {
			staged := map[relKey]endpointPair{}
			if err := stageRelEndpoints(staged, key, pair); err != nil {
				t.Fatalf("staging the first row failed: %v", err)
			}
			err := stageRelEndpoints(staged, key, tc.changed)
			if err == nil {
				t.Fatal("a moved endpoint pair was accepted")
			}
			typed, ok := errors.AsType[*grapherr.Error](err)
			if !ok || typed.Kind != grapherr.KindValidation {
				t.Fatalf("conflict is not a validation error: %v", err)
			}
			for _, fragment := range []string{"r1", `"g1"`, pair.sourceUUID, pair.targetUUID, tc.changed.sourceUUID, tc.changed.targetUUID} {
				if !strings.Contains(err.Error(), fragment) {
					t.Fatalf("conflict message lacks %q: %v", fragment, err)
				}
			}
			if got := staged[key]; got != pair {
				t.Fatalf("a rejected row overwrote the staged pair with %+v", got)
			}
		})
	}

	t.Run("identities stage independently", func(t *testing.T) {
		other := relKey{kind: relMentions, groupID: "g1", uuid: "r2"}
		otherPair := endpointPair{sourceUUID: "e1", targetUUID: "t1"}
		staged := map[relKey]endpointPair{}
		if err := stageRelEndpoints(staged, key, pair); err != nil {
			t.Fatalf("staging the first identity failed: %v", err)
		}
		if err := stageRelEndpoints(staged, other, otherPair); err != nil {
			t.Fatalf("staging a distinct identity failed: %v", err)
		}
		if staged[key] != pair || staged[other] != otherPair {
			t.Fatalf("staged pairs = %+v, want both identities staged", staged)
		}
	})
}
