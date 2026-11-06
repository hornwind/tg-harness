package bolt

import (
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/codec"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// The expected values below are written out as literals from the committed
// table, never derived from the code under test, so a change to the enumeration
// has to be a change here too.
func TestReservedNamespaceEnumeration(t *testing.T) {
	wantLabels := []string{"Entity", "Episodic", "Community", "Saga"}
	if !slices.Equal(ReservedNodeLabels, wantLabels) {
		t.Fatalf("reserved node labels = %v, want %v", ReservedNodeLabels, wantLabels)
	}
	wantTypes := []string{"RELATES_TO", "MENTIONS", "HAS_MEMBER", "HAS_EPISODE", "NEXT_EPISODE"}
	if !slices.Equal(ReservedRelationshipTypes, wantTypes) {
		t.Fatalf("reserved relationship types = %v, want %v", ReservedRelationshipTypes, wantTypes)
	}

	identity := []string{"uuid", "group_id", "source_node_uuid", "target_node_uuid", "created_at"}
	wantNodeKeys := map[string][]string{
		"Entity":    {"uuid", "group_id", "name", "summary", "name_embedding", "labels", "created_at"},
		"Episodic":  {"uuid", "group_id", "name", "content", "source", "source_description", "valid_at", "created_at", "entity_edges"},
		"Community": {"uuid", "group_id", "name", "summary", "name_embedding", "created_at"},
		"Saga": {"uuid", "group_id", "name", "summary", "created_at", "first_episode_uuid",
			"last_episode_uuid", "last_summarized_at", "last_summarized_episode_valid_at"},
	}
	if len(nodeKindBaseKeys) != len(wantNodeKeys) {
		t.Fatalf("node kind base key sets = %d, want %d", len(nodeKindBaseKeys), len(wantNodeKeys))
	}
	for kind, want := range wantNodeKeys {
		got := nodeKindBaseKeys[nodeKind(kind)]
		if !sameKeySet(got, want) {
			t.Fatalf("%s base keys = %v, want %v", kind, got, want)
		}
	}

	wantRelKeys := map[string][]string{
		"RELATES_TO": {"uuid", "group_id", "source_node_uuid", "target_node_uuid", "created_at",
			"name", "fact", "fact_embedding", "episodes", "valid_at", "invalid_at",
			"expired_at", "reference_time"},
		"MENTIONS":     identity,
		"HAS_MEMBER":   identity,
		"HAS_EPISODE":  identity,
		"NEXT_EPISODE": identity,
	}
	if len(relTypeBaseKeys) != len(wantRelKeys) {
		t.Fatalf("relationship base key sets = %d, want %d", len(relTypeBaseKeys), len(wantRelKeys))
	}
	for kind, want := range wantRelKeys {
		got := relTypeBaseKeys[relKind(kind)]
		if !sameKeySet(got, want) {
			t.Fatalf("%s base keys = %v, want %v", kind, got, want)
		}
	}

	wantPropertyKeys := []string{
		"content", "created_at", "entity_edges", "episodes", "expired_at", "fact", "fact_embedding",
		"first_episode_uuid", "group_id", "invalid_at", "labels", "last_episode_uuid",
		"last_summarized_at", "last_summarized_episode_valid_at", "name", "name_embedding",
		"reference_time", "source", "source_description", "source_node_uuid", "summary",
		"target_node_uuid", "uuid", "valid_at",
	}
	if !slices.Equal(ReservedPropertyKeys, wantPropertyKeys) {
		t.Fatalf("reserved property keys = %v, want %v", ReservedPropertyKeys, wantPropertyKeys)
	}
}

// sameKeySet compares two key sets without depending on either order.
func sameKeySet(got, want []string) bool {
	if len(got) != len(want) {
		return false
	}
	for _, key := range want {
		if !slices.Contains(got, key) {
			return false
		}
	}
	return true
}

func TestReservedPropertyKeysContainCodecSets(t *testing.T) {
	for _, key := range codec.NodeBaseKeys {
		if !slices.Contains(nodeKindBaseKeys[kindEntityNode], key) {
			t.Fatalf("codec node base key %q is missing from the entity node set", key)
		}
		if !slices.Contains(ReservedPropertyKeys, key) {
			t.Fatalf("codec node base key %q is missing from the reserved property keys", key)
		}
	}
	for _, key := range codec.EdgeBaseKeys {
		if !slices.Contains(relTypeBaseKeys[relRelatesTo], key) {
			t.Fatalf("codec edge base key %q is missing from the RELATES_TO set", key)
		}
		if !slices.Contains(ReservedPropertyKeys, key) {
			t.Fatalf("codec edge base key %q is missing from the reserved property keys", key)
		}
	}
}

func TestClassifyNodeKinds(t *testing.T) {
	tests := []struct {
		name      string
		labels    []string
		wantKind  string
		wantOwned bool
		wantErr   []string
	}{
		{
			name:      "single reserved kind",
			labels:    []string{"Entity"},
			wantKind:  "Entity",
			wantOwned: true,
		},
		{
			name:      "custom secondary label",
			labels:    []string{"Entity", "Person"},
			wantKind:  "Entity",
			wantOwned: true,
		},
		{
			name:    "two reserved kinds are ambiguous",
			labels:  []string{"Entity", "Community"},
			wantErr: []string{"Entity", "Community", "exactly one kind label"},
		},
		{
			name:   "no reserved kind is foreign data",
			labels: []string{"Person", "Place"},
		},
		{
			name: "no labels at all",
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			kind, owned, err := ClassifyNodeKinds(test.labels)
			if len(test.wantErr) > 0 {
				assertRefused(t, err, test.wantErr...)
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if kind != test.wantKind || owned != test.wantOwned {
				t.Fatalf("(%q, %v), want (%q, %v)", kind, owned, test.wantKind, test.wantOwned)
			}
		})
	}
}

func TestValidateCustomLabels(t *testing.T) {
	tests := []struct {
		name    string
		labels  []string
		wantErr []string
	}{
		{name: "episodic", labels: []string{"Episodic"}, wantErr: []string{"Episodic", "reserved node kind", "nothing was written"}},
		{name: "community", labels: []string{"Person", "Community"}, wantErr: []string{"Community"}},
		{name: "saga", labels: []string{"Saga"}, wantErr: []string{"Saga"}},
		{
			// The entity write path applies this label itself and the label
			// chain de-duplicates it, so a repeat adds no ambiguity.
			name:   "own kind label is tolerated",
			labels: []string{"Entity"},
		},
		{name: "ordinary labels pass", labels: []string{"Person", "Organization"}},
		{name: "no labels pass"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := ValidateCustomLabels(test.labels)
			if len(test.wantErr) == 0 {
				if err != nil {
					t.Fatalf("unexpected rejection: %v", err)
				}
				return
			}
			assertRefused(t, err, test.wantErr...)
		})
	}
}

func TestIsOwnedRelationship(t *testing.T) {
	const group = "g1"
	owned := RelationshipOwnership{
		Type:       "RELATES_TO",
		GroupID:    group,
		StartGroup: group,
		EndGroup:   group,
		StartKinds: []string{"Entity"},
		EndKinds:   []string{"Entity"},
	}
	tests := []struct {
		name   string
		mutate func(*RelationshipOwnership)
		want   bool
	}{
		{name: "reserved type, same group, single kinds", want: true},
		{name: "custom endpoint labels alongside the kind", want: true, mutate: func(rel *RelationshipOwnership) {
			rel.StartKinds = []string{"Entity", "Person"}
			rel.EndKinds = []string{"Entity", "Place"}
		}},
		{name: "foreign type", mutate: func(rel *RelationshipOwnership) { rel.Type = "WORKS_WITH" }},
		{name: "relationship in another group", mutate: func(rel *RelationshipOwnership) { rel.GroupID = "g2" }},
		{name: "relationship without a group", mutate: func(rel *RelationshipOwnership) { rel.GroupID = "" }},
		{name: "start endpoint in another group", mutate: func(rel *RelationshipOwnership) { rel.StartGroup = "g2" }},
		{name: "end endpoint without a group", mutate: func(rel *RelationshipOwnership) { rel.EndGroup = "" }},
		{name: "start endpoint kind is ambiguous", mutate: func(rel *RelationshipOwnership) {
			rel.StartKinds = []string{"Entity", "Community"}
		}},
		{name: "start endpoint is foreign", mutate: func(rel *RelationshipOwnership) { rel.StartKinds = []string{"Person"} }},
		{name: "start endpoint carries no label", mutate: func(rel *RelationshipOwnership) { rel.StartKinds = nil }},
		{name: "end endpoint is foreign", mutate: func(rel *RelationshipOwnership) { rel.EndKinds = []string{"Widget"} }},
		{name: "end endpoint kind is ambiguous", mutate: func(rel *RelationshipOwnership) {
			rel.EndKinds = []string{"Episodic", "Saga"}
		}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			verdict := owned
			if test.mutate != nil {
				test.mutate(&verdict)
			}
			if got := IsOwnedRelationship(verdict, group); got != test.want {
				t.Fatalf("IsOwnedRelationship = %v, want %v", got, test.want)
			}
		})
	}
}

func TestInventoryReservedNamespace(t *testing.T) {
	h := newGraphHarness(t)
	first := h.seedEntity("n1", "g1")
	second := h.seedEntity("n2", "g1")
	h.seedKind("e1", "g1", kindEpisodicNode)
	h.seedKind("c1", "g1", kindCommunityNode)
	h.seedKind("s1", "g1", kindSagaNode)
	h.fake.seedNode("amb", "g1", []string{string(kindEntityNode), string(kindCommunityNode)}, nil)
	otherGroup := h.seedEntity("n3", "g2")
	widget := h.fake.seedNode("w1", "g1", []string{"Widget"}, nil)
	h.fake.seedRel("r1", "RELATES_TO", new("g1"), first, second)
	h.fake.seedRel("m1", "MENTIONS", new("g1"), h.fake.findNode("e1", "g1", string(kindEpisodicNode)), first)
	h.fake.seedRel("u1", "RELATES_TO", new("g1"), first, otherGroup)
	h.fake.seedRel("f1", "WORKS_WITH", new("g1"), first, widget)

	inventory, err := h.store.InventoryReservedNamespace(t.Context(), new("g1"))
	if err != nil {
		t.Fatalf("InventoryReservedNamespace: %v", err)
	}
	wantNodes := map[string]int{"Entity": 3, "Episodic": 1, "Community": 2, "Saga": 1}
	if len(inventory.NodesByKind) != len(wantNodes) {
		t.Fatalf("node counts = %v, want %v", inventory.NodesByKind, wantNodes)
	}
	for kind, want := range wantNodes {
		if got := inventory.NodesByKind[kind]; got != want {
			t.Fatalf("%s count = %d, want %d", kind, got, want)
		}
	}
	wantRels := map[string]int{"RELATES_TO": 1, "MENTIONS": 1, "HAS_MEMBER": 0, "HAS_EPISODE": 0, "NEXT_EPISODE": 0}
	for kind, want := range wantRels {
		if got := inventory.RelationshipsByType[kind]; got != want {
			t.Fatalf("%s count = %d, want %d", kind, got, want)
		}
	}
	if !slices.Equal(inventory.AmbiguousNodes, []string{"amb"}) {
		t.Fatalf("ambiguous nodes = %v, want [amb]", inventory.AmbiguousNodes)
	}
	if !slices.Equal(inventory.UnownedGroupEdges, []string{"u1"}) {
		t.Fatalf("unowned group edges = %v, want [u1]", inventory.UnownedGroupEdges)
	}
	if !slices.Equal(inventory.ForeignIncident, []string{"f1"}) {
		t.Fatalf("foreign incident relationships = %v, want [f1]", inventory.ForeignIncident)
	}
	if mutations := h.fake.mutatingDispatchCount(); mutations != 0 {
		t.Fatalf("the inventory dispatched %d mutating statement(s)", mutations)
	}
	assertNoMutation(t, h.fake)
	if !h.fake.hasNode("n1", "g1") || !h.fake.hasRel("RELATES_TO", "u1") {
		t.Fatal("the inventory changed the graph")
	}
}

// TestSavePathRejectsReservedLabelBeforeDispatch pins the save-side half of the
// reserved namespace rule: the write path applies the same validation the
// update path does, before any statement leaves the adapter.
func TestSavePathRejectsReservedLabelBeforeDispatch(t *testing.T) {
	h := newGraphHarness(t)
	node := models.EntityNode{
		UUID:          "n1",
		GroupID:       "g1",
		Name:          "n1",
		Labels:        []string{"Episodic"},
		NameEmbedding: testVector(1024, 0.5),
		CreatedAt:     testTime(),
	}
	err := h.store.SaveEntityNode(t.Context(), node)
	assertRefused(t, err, "Episodic", "nothing was written")
	if dispatches := h.fake.dispatchCount(); dispatches != 0 {
		t.Fatalf("the rejected save dispatched %d statement(s)", dispatches)
	}
}
