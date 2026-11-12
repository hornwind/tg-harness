package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The unit tests load the package-relative fixture path: go test runs with the
// package directory as the working directory. The runtime command uses the
// repo-root-relative corpusFixturePath instead; neither file uses the other's
// path.

func loadTestCorpus(t *testing.T) *fixture {
	t.Helper()
	f, err := loadCorpus("testdata/corpus.yaml")
	if err != nil {
		t.Fatalf("loadCorpus failed: %v", err)
	}
	return f
}

func TestLoadCorpusFixture(t *testing.T) {
	f := loadTestCorpus(t)
	if len(f.Episodes) != 6 {
		t.Errorf("episodes: got %d, want 6", len(f.Episodes))
	}
	if len(f.Queries) != 16 {
		t.Errorf("queries: got %d, want 16", len(f.Queries))
	}
	if len(f.Anchors) != len(topicKeys) {
		t.Errorf("anchors: got %d topics, want %d", len(f.Anchors), len(topicKeys))
	}
	if len(f.ChainWearAnchors) == 0 {
		t.Errorf("chain_wear_anchors: empty, want at least one anchor")
	}
	if len(f.raw) == 0 {
		t.Errorf("fixture raw bytes are empty; the fingerprint needs the exact file bytes")
	}
	if corpusFixturePath != "tests/graphtools-e2e/testdata/corpus.yaml" {
		t.Errorf(
			"corpusFixturePath = %q; TASK-007 consumes the repo-root-relative runtime path",
			corpusFixturePath,
		)
	}
}

func TestEpisodesSixTopicsThreePerLanguage(t *testing.T) {
	f := loadTestCorpus(t)
	if len(f.Episodes) != len(topicKeys) {
		t.Fatalf("episodes: got %d, want %d", len(f.Episodes), len(topicKeys))
	}
	got := make([]string, 0, len(f.Episodes))
	ru, en := 0, 0
	for _, e := range f.Episodes {
		got = append(got, e.Topic)
		switch e.Lang {
		case "ru":
			ru++
		case "en":
			en++
		default:
			t.Errorf("episode %q has lang %q; want ru or en", e.Topic, e.Lang)
		}
		if e.Name == "" || e.Body == "" {
			t.Errorf("episode %q has an empty name or body", e.Topic)
		}
	}
	if !sameIDSet(got, topicKeys) {
		t.Errorf("episode topics = %v, want exactly %v", got, topicKeys)
	}
	if ru != 3 || en != 3 {
		t.Errorf("language split = %d ru / %d en; want exactly 3 of each", ru, en)
	}
}

func TestQueriesSixteenRowsAndIDs(t *testing.T) {
	f := loadTestCorpus(t)
	want := []string{
		"q01", "q02", "q03", "q04", "q05", "q06",
		"q07", "q08", "q09", "q10", "q11", "q12",
		"c1", "c2", "p1", "p2",
	}
	if len(f.Queries) != len(want) {
		t.Fatalf("queries: got %d rows, want %d", len(f.Queries), len(want))
	}
	for i, q := range f.Queries {
		if q.ID != want[i] {
			t.Errorf(
				"queries[%d].ID = %q, want %q; the frozen order is what the inject-failure option and the verdict keys name",
				i, q.ID, want[i],
			)
		}
	}
}

func TestExactlyTwoDirigibleQueriesAreNone(t *testing.T) {
	f := loadTestCorpus(t)
	var got []string
	for _, q := range f.Queries {
		if q.Expect == clusterNone {
			got = append(got, q.ID)
		}
	}
	want := []string{"c1", "c2"}
	if !sameIDSet(got, want) {
		t.Fatalf(
			"rows expecting %s = %v, want exactly %v; off-topic status is derived from expect == NONE",
			clusterNone, got, want,
		)
	}
	for _, id := range want {
		q, ok := f.queryByID(id)
		if !ok {
			t.Fatalf("query %s is missing", id)
		}
		lower := strings.ToLower(q.Text)
		if !strings.Contains(lower, "дирижабль") && !strings.Contains(lower, "dirigible") {
			t.Errorf("NONE row %s should be a dirigible control, got %q", id, q.Text)
		}
	}
}

func TestProbesAreOnTopicSingleToken(t *testing.T) {
	f := loadTestCorpus(t)
	tests := []struct {
		id    string
		topic string
	}{
		{"p1", "telescope"},
		{"p2", "passwords"},
	}
	for _, tt := range tests {
		q, ok := f.queryByID(tt.id)
		if !ok {
			t.Fatalf("probe %s is missing from the fixture", tt.id)
		}
		if got := len(strings.Fields(q.Text)); got != 1 {
			t.Errorf("probe %s text %q has %d tokens; want a single token", tt.id, q.Text, got)
		}
		if q.Expect != tt.topic {
			t.Errorf(
				"probe %s expect = %q, want %q; probes are on-topic queries, never off-topic controls",
				tt.id, q.Expect, tt.topic,
			)
		}
	}
}

func flaggedQueryIDs(f *fixture, pick func(queryRow) bool) []string {
	var ids []string
	for _, q := range f.Queries {
		if pick(q) {
			ids = append(ids, q.ID)
		}
	}
	return ids
}

func TestCrossLanguagePopulation(t *testing.T) {
	f := loadTestCorpus(t)
	got := flaggedQueryIDs(f, func(q queryRow) bool { return q.CrossLanguage })
	want := []string{"q01", "q03", "q04", "q06", "q07"}
	if !sameIDSet(got, want) {
		t.Errorf(
			"cross_language rows = %v, want exactly %v; the flag is the protocol-declared A6 membership, not query.lang != episode.lang",
			got, want,
		)
	}
}

func TestProtocolA1Population(t *testing.T) {
	f := loadTestCorpus(t)
	got := flaggedQueryIDs(f, func(q queryRow) bool { return q.ProtocolA1 })
	want := []string{"q01", "q03", "q04", "q06", "q07", "q08", "q09", "q10", "q12"}
	if !sameIDSet(got, want) {
		t.Errorf("protocol_a1 rows = %v, want exactly %v", got, want)
	}
}

func TestChainWearExemptionPopulation(t *testing.T) {
	f := loadTestCorpus(t)
	got := flaggedQueryIDs(f, func(q queryRow) bool { return q.ChainWearExempt })
	want := []string{"q05", "q11"}
	if !sameIDSet(got, want) {
		t.Errorf("chain_wear_exempt rows = %v, want exactly %v", got, want)
	}
	for _, id := range want {
		q, ok := f.queryByID(id)
		if !ok {
			t.Fatalf("query %s is missing", id)
		}
		if q.Expect != "bike" {
			t.Errorf("exempt row %s expect = %q, want bike", id, q.Expect)
		}
	}
}

func TestPoolDocumentPresence(t *testing.T) {
	f := loadTestCorpus(t)
	for _, q := range f.Queries {
		if q.Expect == clusterNone {
			if q.PoolDocuments.Nodes || q.PoolDocuments.Facts {
				t.Errorf(
					"row %s expects %s but declares documents (nodes=%v facts=%v); off-topic rows declare both pools empty",
					q.ID, clusterNone, q.PoolDocuments.Nodes, q.PoolDocuments.Facts,
				)
			}
			continue
		}
		if !q.PoolDocuments.Nodes || !q.PoolDocuments.Facts {
			t.Errorf(
				"on-topic row %s (%s) must declare documents in both pools, got nodes=%v facts=%v",
				q.ID, q.Expect, q.PoolDocuments.Nodes, q.PoolDocuments.Facts,
			)
		}
	}
}

func TestEveryTopicHasAnchors(t *testing.T) {
	f := loadTestCorpus(t)
	for _, topic := range topicKeys {
		if len(f.anchorsFor(topic)) == 0 {
			t.Errorf("topic %q has no anchors; its rows could never be keyed", topic)
		}
	}
	for topic := range f.Anchors {
		if !slices.Contains(topicKeys, topic) {
			t.Errorf("anchors contain unknown topic %q; want one of %v", topic, topicKeys)
		}
	}
}

func TestAnchorsAreCrossTopicDisjoint(t *testing.T) {
	f := loadTestCorpus(t)
	// Both halves: no cross-topic anchor substring, and no anchor of one
	// topic occurring in another topic's episode body.
	for _, a := range topicKeys {
		for _, b := range topicKeys {
			if a == b {
				continue
			}
			ep, ok := f.episodeByTopic(b)
			if !ok {
				t.Fatalf("episode for topic %q is missing", b)
			}
			for _, x := range f.anchorsFor(a) {
				for _, y := range f.anchorsFor(b) {
					if strings.Contains(strings.ToLower(y), strings.ToLower(x)) {
						t.Errorf(
							"anchor %q of %q is a case-insensitive substring of %q of %q",
							x, a, y, b,
						)
					}
				}
				if containsAnchor(ep.Body, []string{x}) {
					t.Errorf("anchor %q of %q occurs in the %q episode body", x, a, b)
				}
			}
		}
	}
	// The known hard pair token is deliberately excluded from every list.
	for _, topic := range topicKeys {
		for _, anchor := range f.anchorsFor(topic) {
			if strings.EqualFold(anchor, "water") {
				t.Errorf(
					"anchor %q of %q reintroduces the hard-pair token; water is shared by the aquarium and sourdough bodies and would mislabel rows",
					anchor, topic,
				)
			}
		}
	}
}

func TestChainWearAnchorPresentInBikeBody(t *testing.T) {
	f := loadTestCorpus(t)
	if len(f.ChainWearAnchors) == 0 {
		t.Fatal("chain_wear_anchors is empty")
	}
	bike, ok := f.episodeByTopic("bike")
	if !ok {
		t.Fatal("bike episode is missing")
	}
	if !containsAnchor(bike.Body, f.ChainWearAnchors) {
		t.Errorf(
			"no chain-wear anchor occurs in the bike body %q; the exemption could never be evaluated honestly",
			bike.Body,
		)
	}
}

func TestRunChatsNonzeroAndDistinct(t *testing.T) {
	f := loadTestCorpus(t)
	if f.RunChats.Primary == 0 || f.RunChats.Secondary == 0 {
		t.Errorf(
			"run chats must be nonzero, got primary=%d secondary=%d",
			f.RunChats.Primary, f.RunChats.Secondary,
		)
	}
	if f.RunChats.Primary == f.RunChats.Secondary {
		t.Errorf("run chats must be distinct, both are %d", f.RunChats.Primary)
	}
	if f.RunChats.Primary != 999000000001 {
		t.Errorf("primary = %d, want the frozen 999000000001", f.RunChats.Primary)
	}
	if f.RunChats.Secondary != 999000000002 {
		t.Errorf("secondary = %d, want the frozen 999000000002", f.RunChats.Secondary)
	}
}

func TestGroupKeyHasNoPrefix(t *testing.T) {
	tests := []struct {
		chatID int64
		want   string
	}{
		{999000000001, "999000000001"},
		{999000000002, "999000000002"},
		{42, "42"},
	}
	for _, tt := range tests {
		if got := groupKey(tt.chatID); got != tt.want {
			t.Errorf(
				"groupKey(%d) = %q, want %q; chat buckets use the exact decimal chat ID with no prefix",
				tt.chatID, got, tt.want,
			)
		}
	}
}

func TestFingerprintStableAndContentSensitive(t *testing.T) {
	f1 := loadTestCorpus(t)
	f2 := loadTestCorpus(t)
	if f1.fingerprint() != f2.fingerprint() {
		t.Errorf(
			"fingerprint of the same file differs across loads: %s vs %s",
			f1.fingerprint(), f2.fingerprint(),
		)
	}
	fp := f1.fingerprint()
	if len(fp) != 64 {
		t.Fatalf("fingerprint %q is %d chars; want the 64-char SHA-256 hex", fp, len(fp))
	}
	if _, err := hex.DecodeString(fp); err != nil {
		t.Errorf("fingerprint %q is not valid hex: %v", fp, err)
	}
	raw, err := os.ReadFile("testdata/corpus.yaml")
	if err != nil {
		t.Fatalf("cannot re-read the fixture: %v", err)
	}
	sum := sha256.Sum256(raw)
	if fp != hex.EncodeToString(sum[:]) {
		t.Errorf("fingerprint is not the SHA-256 of the exact file bytes")
	}
	if (&fixture{raw: []byte("alpha")}).fingerprint() == (&fixture{raw: []byte("beta")}).fingerprint() {
		t.Errorf("fingerprints of different content must differ")
	}
	fpA := (&fixture{raw: []byte("alpha")}).fingerprint()
	fpB := (&fixture{raw: []byte("alpha")}).fingerprint()
	if fpA != fpB {
		t.Errorf("identical content must fingerprint identically")
	}
}

func TestLoaderRejectsMalformedFixtures(t *testing.T) {
	base, err := os.ReadFile("testdata/corpus.yaml")
	if err != nil {
		t.Fatalf("cannot read the committed fixture: %v", err)
	}
	baseYAML := string(base)
	// Each case mutates exactly one aspect of the committed fixture, so the
	// rejection is attributable to the named defect.
	tests := []struct {
		name string
		yaml string
	}{
		{
			name: "duplicate topic",
			yaml: strings.Replace(baseYAML, "  - topic: aquarium", "  - topic: passwords", 1),
		},
		{
			name: "unknown expect label",
			yaml: strings.Replace(baseYAML, "expect: passwords", "expect: mars", 1),
		},
		{
			name: "zero chat id",
			yaml: strings.Replace(baseYAML, "  primary: 999000000001", "  primary: 0", 1),
		},
		{
			name: "duplicate query id",
			yaml: strings.Replace(baseYAML, "  - id: q02", "  - id: q01", 1),
		},
		{
			name: "missing anchors for a topic",
			yaml: strings.Replace(
				baseYAML, "  passwords: [keepass, syncthing, passphrase, парол]", "", 1,
			),
		},
		{
			name: "cross-topic anchor collision",
			yaml: strings.Replace(
				baseYAML,
				"  aquarium: [аквариум, креветк, \"подмена воды\", базальт, aquarium, shrimp, basalt]",
				"  aquarium: [аквариум, креветк, \"подмена воды\", базальт, aquarium, shrimp, basalt, water]",
				1,
			),
		},
		{
			name: "unknown yaml key",
			yaml: fmt.Sprintf("%sstray_top_level: true\n", baseYAML),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "corpus.yaml")
			if err := os.WriteFile(path, []byte(tt.yaml), 0o600); err != nil {
				t.Fatalf("cannot stage the fixture variant: %v", err)
			}
			if _, err := loadCorpus(path); err == nil {
				t.Errorf("loadCorpus accepted a fixture with %s; want a loader error", tt.name)
			}
		})
	}
}
