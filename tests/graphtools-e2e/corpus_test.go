package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
)

// The unit tests load the package-relative fixture path: go test runs with the
// package directory as the working directory. The runtime command resolves the
// selection registry's repo-root-relative paths instead; neither set of loaders
// uses the other's path.

func loadTestCorpus(t *testing.T) *fixture {
	t.Helper()
	f, err := loadCorpus("testdata/corpus.yaml", originalProfile())
	if err != nil {
		t.Fatalf("loadCorpus failed: %v", err)
	}
	return f
}

func loadTestEnglishCorpus(t *testing.T) *fixture {
	t.Helper()
	f, err := loadCorpus("testdata/corpus-en.yaml", englishProfile())
	if err != nil {
		t.Fatalf("loadCorpus failed for the English corpus: %v", err)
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
			"corpusFixturePath = %q; the command resolves the original corpus from this repo-root-relative runtime path",
			corpusFixturePath,
		)
	}
	// The default selection must resolve to the original file and profile, so
	// removing all selection usage returns today's corpus.
	sel, err := resolveCorpus("original")
	if err != nil {
		t.Fatalf("resolveCorpus(original) failed: %v", err)
	}
	if sel.path != corpusFixturePath {
		t.Errorf(
			"resolveCorpus(original).path = %q, want %q; the default selection must load the original corpus",
			sel.path, corpusFixturePath,
		)
	}
	if sel.profile == nil {
		t.Error("resolveCorpus(original) returned a nil profile; the default selection must carry the original validation rules")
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
			if _, err := loadCorpus(path, originalProfile()); err == nil {
				t.Errorf("loadCorpus accepted a fixture with %s; want a loader error", tt.name)
			}
		})
	}
}

// originalCorpusSHA256 is the committed original corpus's exact byte hash, so
// any edit to the file, including whitespace, fails a test.
const originalCorpusSHA256 = "b696d1cf678dd9515b9e7e995359f39965c22569a39a039fe03a611d1a37d4c8"

func TestOriginalCorpusBytesUnchanged(t *testing.T) {
	raw, err := os.ReadFile("testdata/corpus.yaml")
	if err != nil {
		t.Fatalf("cannot read the committed original corpus: %v", err)
	}
	sum := sha256.Sum256(raw)
	if got := hex.EncodeToString(sum[:]); got != originalCorpusSHA256 {
		t.Errorf(
			"original corpus SHA-256 = %s, want the frozen %s; restore the committed file byte for byte",
			got, originalCorpusSHA256,
		)
	}
}

// TestOriginalProfileDeclaresEveryPin compares the profile against literals
// written here, not against the package variables the profile references, so a
// drifted variable cannot make the comparison pass against itself.
func TestOriginalProfileDeclaresEveryPin(t *testing.T) {
	p := originalProfile()

	wantTopics := []string{"passwords", "aquarium", "bike", "sourdough", "telescope", "chess"}
	if !slices.Equal(p.topics, wantTopics) {
		t.Errorf("profile topics = %v, want the frozen order %v", p.topics, wantTopics)
	}
	if p.episodeCount != 6 {
		t.Errorf("profile episodeCount = %d, want 6", p.episodeCount)
	}
	wantMix := map[string]int{"ru": 3, "en": 3}
	if !reflect.DeepEqual(p.languageMix, wantMix) {
		t.Errorf("profile languageMix = %v, want %v", p.languageMix, wantMix)
	}
	if p.queryCount != 16 {
		t.Errorf("profile queryCount = %d, want 16", p.queryCount)
	}
	if p.noneMin != 2 || p.noneMax != 2 {
		t.Errorf("profile NONE bounds = [%d, %d], want exactly 2", p.noneMin, p.noneMax)
	}
	wantProbes := []probePin{
		{id: "p1", topic: "telescope"},
		{id: "p2", topic: "passwords"},
	}
	if !reflect.DeepEqual(p.probes, wantProbes) {
		t.Errorf("profile probes = %v, want %v", p.probes, wantProbes)
	}

	wantPopulations := map[string][]string{
		"cross_language":    {"q01", "q03", "q04", "q06", "q07"},
		"protocol_a1":       {"q01", "q03", "q04", "q06", "q07", "q08", "q09", "q10", "q12"},
		"chain_wear_exempt": {"q05", "q11"},
	}
	if len(p.populations) != len(wantPopulations) {
		t.Fatalf("profile declares %d populations, want %d", len(p.populations), len(wantPopulations))
	}
	for _, pin := range p.populations {
		ids, ok := wantPopulations[pin.name]
		if !ok {
			t.Errorf("profile declares unexpected population %q", pin.name)
			continue
		}
		if !sameIDSet(pin.ids, ids) {
			t.Errorf("%s population = %v, want the frozen set %v", pin.name, pin.ids, ids)
		}
	}

	if p.chainWear == nil {
		t.Fatal("profile declares no chain-wear rules; the original corpus needs the exemption")
	}
	if p.chainWear.topic != "bike" {
		t.Errorf("chain-wear topic = %q, want bike", p.chainWear.topic)
	}
	if p.englishAnnotations {
		t.Error("original profile enables the English annotations; the original corpus carries none")
	}
}

func TestLoadCorpusMissingFileFailsFast(t *testing.T) {
	path := filepath.Join(t.TempDir(), "absent.yaml")
	if _, err := loadCorpus(path, originalProfile()); err == nil {
		t.Fatal("loadCorpus returned no error for a missing file; the load must fail fast")
	} else {
		for _, want := range []string{"cannot read fixture", "absent.yaml"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not name %q", err.Error(), want)
			}
		}
	}
}

func TestEnglishCorpusLoadsAndValidates(t *testing.T) {
	f := loadTestEnglishCorpus(t)
	p := englishProfile()

	if len(f.Episodes) != p.episodeCount {
		t.Errorf("episodes = %d, want %d", len(f.Episodes), p.episodeCount)
	}
	topics := make([]string, 0, len(f.Episodes))
	withProperNames := 0
	for _, e := range f.Episodes {
		topics = append(topics, e.Topic)
		if e.Lang != "en" {
			t.Errorf("episode %q lang = %q, want en", e.Topic, e.Lang)
		}
		if e.ExpectedStatements < 1 || e.ExpectedStatements > maxExpectedStatements {
			t.Errorf("episode %q expected_statements = %d, want 1..%d", e.Topic, e.ExpectedStatements, maxExpectedStatements)
		}
		if e.ExpectedEntities < 1 || e.ExpectedEntities > maxExpectedEntities {
			t.Errorf("episode %q expected_entities = %d, want 1..%d", e.Topic, e.ExpectedEntities, maxExpectedEntities)
		}
		if len(e.ProperNames) > 0 {
			withProperNames++
			if !outsideLatinScripts(e.Body) {
				t.Errorf("episode %q declares proper names but its body needs no exemption", e.Topic)
			}
		}
	}
	if !sameIDSet(topics, p.topics) {
		t.Errorf("episode topics = %v, want exactly %v", topics, p.topics)
	}
	if withProperNames < 2 {
		t.Errorf("%d episodes declare non-Latin proper names, want at least 2 so the exemption is exercised", withProperNames)
	}

	semantic, none, singleToken := 0, 0, 0
	for _, q := range f.Queries {
		if q.SemanticSummary {
			semantic++
		}
		if q.Expect == clusterNone {
			none++
		}
		if q.Expect != clusterNone && len(strings.Fields(q.Text)) == 1 {
			singleToken++
		}
	}
	if semantic < p.semanticSummaryMin {
		t.Errorf("semantic_summary rows = %d, want at least %d", semantic, p.semanticSummaryMin)
	}
	if none < p.noneMin {
		t.Errorf("NONE rows = %d, want at least %d", none, p.noneMin)
	}
	if singleToken < p.singleTokenProbeMin {
		t.Errorf("single-token on-topic rows = %d, want at least %d", singleToken, p.singleTokenProbeMin)
	}
	for _, topic := range p.topics {
		keyed := 0
		for _, q := range f.Queries {
			if q.Expect == topic && containsAnchor(q.Text, f.Anchors[topic]) {
				keyed++
			}
		}
		if keyed < p.anchorKeyedMinPerTopic {
			t.Errorf("topic %q has %d anchor-keyed rows, want at least %d", topic, keyed, p.anchorKeyedMinPerTopic)
		}
	}
}

// TestEnglishQueryIDs pins the authored roster order because the report joins
// on these IDs; a rename or reorder would otherwise pass validation.
func TestEnglishQueryIDs(t *testing.T) {
	f := loadTestEnglishCorpus(t)
	want := []string{
		"a01", "a02", "a03", "a04", "a05", "a06", "a07",
		"s1", "s2", "s3", "s4",
		"c1", "c2", "p1", "p2",
	}
	if len(f.Queries) != len(want) {
		t.Fatalf("English queries: got %d rows, want %d", len(f.Queries), len(want))
	}
	for i, q := range f.Queries {
		if q.ID != want[i] {
			t.Errorf(
				"English queries[%d].ID = %q, want %q; reports join on these IDs, so the authored roster order is pinned",
				i, q.ID, want[i],
			)
		}
	}
}

// TestCombinedModeCorpusScopeOnFixtures pins the guard against the real
// fixtures: the English corpus (whose Cyrillic proper names prove acceptance
// never inspects episode text) passes under the combined mode, and the
// three-Russian/three-English original corpus is refused.
func TestCombinedModeCorpusScopeOnFixtures(t *testing.T) {
	en := loadTestEnglishCorpus(t)
	for _, name := range []string{"Гжель", "Сосновка", "Кремона"} {
		declared := false
		for _, e := range en.Episodes {
			if slices.Contains(e.ProperNames, name) {
				declared = true
				break
			}
		}
		if !declared {
			t.Errorf("the English fixture does not declare the proper name %q in any episode's proper_names", name)
		}
	}
	combined := &config.GraphMemoryConfig{SingleEpisodeExtraction: "combined_english"}
	if err := checkExtractionModeScope(combined, "english"); err != nil {
		t.Errorf("checkExtractionModeScope rejected the english selection under the combined mode despite the Cyrillic proper names; acceptance must key on the selection, not the text: %v", err)
	}

	orig := loadTestCorpus(t)
	ru, enCount := 0, 0
	for _, e := range orig.Episodes {
		switch e.Lang {
		case "ru":
			ru++
		case "en":
			enCount++
		}
	}
	if ru == 0 || enCount == 0 {
		t.Fatalf("original corpus split = %d ru / %d en; the mixed fixture is the guard's rejection premise", ru, enCount)
	}
	if err := checkExtractionModeScope(combined, "original"); err == nil {
		t.Error("checkExtractionModeScope accepted the original selection under the combined mode; the mixed-language corpus is outside the validated scope and must be refused")
	}
}

// englishCorpusYAML reads the authored English corpus for variant staging.
func englishCorpusYAML(t *testing.T) string {
	t.Helper()
	raw, err := os.ReadFile("testdata/corpus-en.yaml")
	if err != nil {
		t.Fatalf("cannot read the English corpus: %v", err)
	}
	return string(raw)
}

// episodeBlock finds the line range of the episode carrying the given topic.
func episodeBlock(t *testing.T, lines []string, topic string) (int, int) {
	t.Helper()
	start := -1
	for i, line := range lines {
		if strings.TrimSpace(line) == "- topic: "+topic {
			start = i
			break
		}
	}
	if start < 0 {
		t.Fatalf("episode %q is missing from the English corpus", topic)
	}
	for i := start + 1; i < len(lines); i++ {
		trimmed := strings.TrimSpace(lines[i])
		if strings.HasPrefix(trimmed, "- topic: ") || trimmed == "queries:" {
			return start, i
		}
	}
	return start, len(lines)
}

// mutateEpisodeField rewrites one episode key to the given value.
func mutateEpisodeField(t *testing.T, yamlText, topic, key, value string) string {
	t.Helper()
	lines := strings.Split(yamlText, "\n")
	start, end := episodeBlock(t, lines, topic)
	for i := start + 1; i < end; i++ {
		if strings.HasPrefix(strings.TrimSpace(lines[i]), key+":") {
			indent := lines[i][:len(lines[i])-len(strings.TrimLeft(lines[i], " "))]
			lines[i] = indent + key + ": " + value
			return strings.Join(lines, "\n")
		}
	}
	t.Fatalf("episode %q has no %q line", topic, key)
	return yamlText
}

// dropEpisodeField removes one episode key line.
func dropEpisodeField(t *testing.T, yamlText, topic, key string) string {
	t.Helper()
	lines := strings.Split(yamlText, "\n")
	start, end := episodeBlock(t, lines, topic)
	for i := start + 1; i < end; i++ {
		if strings.HasPrefix(strings.TrimSpace(lines[i]), key+":") {
			return strings.Join(append(lines[:i], lines[i+1:]...), "\n")
		}
	}
	t.Fatalf("episode %q has no %q line", topic, key)
	return yamlText
}

// mutateQueryText rewrites the text line of the named query row.
func mutateQueryText(t *testing.T, yamlText, id, text string) string {
	t.Helper()
	lines := strings.Split(yamlText, "\n")
	start := -1
	for i, line := range lines {
		if strings.TrimSpace(line) == "- id: "+id {
			start = i
			break
		}
	}
	if start < 0 {
		t.Fatalf("query %q is missing from the English corpus", id)
	}
	for i := start + 1; i < len(lines); i++ {
		if strings.HasPrefix(strings.TrimSpace(lines[i]), "- id: ") {
			break
		}
		if strings.HasPrefix(strings.TrimSpace(lines[i]), "text:") {
			indent := lines[i][:len(lines[i])-len(strings.TrimLeft(lines[i], " "))]
			lines[i] = indent + "text: " + text
			return strings.Join(lines, "\n")
		}
	}
	t.Fatalf("query %q has no text line", id)
	return yamlText
}

// requireEnglishVariantError stages a mutated corpus and expects a load error
// containing every wanted substring.
func requireEnglishVariantError(t *testing.T, yamlText string, wants ...string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "corpus-en.yaml")
	if err := os.WriteFile(path, []byte(yamlText), 0o600); err != nil {
		t.Fatalf("cannot stage the English variant: %v", err)
	}
	_, err := loadCorpus(path, englishProfile())
	if err == nil {
		t.Fatalf("loadCorpus accepted the variant; want an error containing %v", wants)
	}
	for _, want := range wants {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not contain %q", err.Error(), want)
		}
	}
}

func TestEnglishEpisodeAnnotations(t *testing.T) {
	base := englishCorpusYAML(t)
	t.Run("missing expected_statements", func(t *testing.T) {
		requireEnglishVariantError(t,
			dropEpisodeField(t, base, "apiary", "expected_statements"),
			"row 2", "expected_statements",
		)
	})
	t.Run("missing expected_entities", func(t *testing.T) {
		requireEnglishVariantError(t,
			dropEpisodeField(t, base, "climbing", "expected_entities"),
			"row 3", "expected_entities",
		)
	})
	t.Run("missing proper_names when the body needs them", func(t *testing.T) {
		requireEnglishVariantError(t,
			dropEpisodeField(t, base, "pottery", "proper_names"),
			"row 1", "proper_names", "Гжель",
		)
	})
	t.Run("absent proper_names when the body needs none", func(t *testing.T) {
		variant := strings.Replace(
			base,
			"    name: e2e-en-03-climbing\n",
			"    name: e2e-en-03-climbing\n    proper_names: []\n",
			1,
		)
		path := filepath.Join(t.TempDir(), "corpus-en.yaml")
		if err := os.WriteFile(path, []byte(variant), 0o600); err != nil {
			t.Fatalf("cannot stage the English variant: %v", err)
		}
		if _, err := loadCorpus(path, englishProfile()); err != nil {
			t.Errorf("loadCorpus rejected an episode whose Latin-only body correctly declares no proper names: %v", err)
		}
	})
}

func TestEnglishProperNamesExhaustive(t *testing.T) {
	base := englishCorpusYAML(t)
	t.Run("undeclared Cyrillic token", func(t *testing.T) {
		requireEnglishVariantError(t,
			strings.Replace(base, "limestone crag", "limestone crag near Любляна", 1),
			"row 3", "Любляна",
		)
	})
	t.Run("declared name absent from the body", func(t *testing.T) {
		requireEnglishVariantError(t,
			mutateEpisodeField(t, base, "pottery", "proper_names", "[Москва]"),
			"row 1", "Москва", "does not occur verbatim",
		)
	})
	t.Run("strict prefix leaves a fragment", func(t *testing.T) {
		variant := strings.Replace(base, "Гжель-inspired", "Москва-inspired", 1)
		variant = mutateEpisodeField(t, variant, "pottery", "proper_names", "[Моск]")
		requireEnglishVariantError(t, variant, "row 1", "Моск", "ва")
	})
}

func TestEnglishSemanticCasesDeclared(t *testing.T) {
	base := englishCorpusYAML(t)
	t.Run("query shares an anchor token", func(t *testing.T) {
		requireEnglishVariantError(t,
			mutateQueryText(t, base, "s1", "which glaze do I fire the pieces"),
			"s1", "glaze",
		)
	})
	t.Run("query contains a name token", func(t *testing.T) {
		requireEnglishVariantError(t,
			mutateQueryText(t, base, "s2", "when do the apiary frames leave"),
			"s2", "apiary", "name token",
		)
	})
	t.Run("query shares no body token", func(t *testing.T) {
		requireEnglishVariantError(t,
			mutateQueryText(t, base, "s3", "why is sky blue"),
			"s3", "content token",
		)
	})
	t.Run("count below the declared minimum", func(t *testing.T) {
		requireEnglishVariantError(t,
			strings.ReplaceAll(base, "semantic_summary: true", "semantic_summary: false"),
			"semantic_summary", "at least 2",
		)
	})
	t.Run("telescope-shaped name token is rejected", func(t *testing.T) {
		ep := episode{
			Topic: "telescope",
			Name:  "e2e-en-01-telescope",
			Body:  "I look through the eyepiece of a dobson reflector.",
		}
		q := queryRow{
			ID:              "sX",
			Text:            "which eyepiece do I use on the telescope",
			Expect:          "telescope",
			SemanticSummary: true,
		}
		anchors := map[string][]string{"telescope": {"dobson", "reflector"}}
		err := semanticSummaryDefect(q, ep, anchors, []string{"telescope"})
		if err == nil {
			t.Fatal("semanticSummaryDefect accepted the telescope counterexample; the name token makes the case vacuous")
		}
		for _, want := range []string{"sX", "telescope", "name token"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error %q does not contain %q", err.Error(), want)
			}
		}
	})
}

func TestEnglishCountBounds(t *testing.T) {
	base := englishCorpusYAML(t)
	tests := []struct {
		name  string
		yaml  string
		wants []string
	}{
		{
			name:  "zero statements is absent",
			yaml:  mutateEpisodeField(t, base, "apiary", "expected_statements", "0"),
			wants: []string{"row 2", "expected_statements"},
		},
		{
			name:  "statements above the bound",
			yaml:  mutateEpisodeField(t, base, "apiary", "expected_statements", "20"),
			wants: []string{"row 2", "expected_statements", "1..19"},
		},
		{
			name:  "zero entities is absent",
			yaml:  mutateEpisodeField(t, base, "climbing", "expected_entities", "0"),
			wants: []string{"row 3", "expected_entities"},
		},
		{
			name:  "entities above the bound",
			yaml:  mutateEpisodeField(t, base, "climbing", "expected_entities", "10"),
			wants: []string{"row 3", "expected_entities", "1..9"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			requireEnglishVariantError(t, tt.yaml, tt.wants...)
		})
	}
}

// The dated corpus is selectable through the corpus flag as "temporal"; these
// tests load it directly so its authored coverage is pinned without a run.

func loadTestTemporalCorpus(t *testing.T) *fixture {
	t.Helper()
	f, err := loadCorpus("testdata/corpus-temporal.yaml", temporalProfile())
	if err != nil {
		t.Fatalf("loadCorpus failed for the temporal corpus: %v", err)
	}
	return f
}

// TestTemporalCorpusFixture pins the dated fixture's authored coverage and the
// optional-field regression: the two committed corpora keep every temporal
// field empty, so their tool arguments cannot change.
func TestTemporalCorpusFixture(t *testing.T) {
	f := loadTestTemporalCorpus(t)
	p := temporalProfile()
	if p.temporal == nil {
		t.Fatal("temporalProfile declares no temporal rules")
	}

	future, past := 0, 0
	for _, e := range f.Episodes {
		if e.ReferenceTime == "" {
			t.Errorf(
				"episode %q has no reference_time; the dated corpus declares one for every episode",
				e.Name,
			)
			continue
		}
		if slices.Contains(p.temporal.futureReferences, e.ReferenceTime) {
			future++
			continue
		}
		past++
	}
	if future != 1 {
		t.Errorf("future-referenced episodes = %d, want exactly 1", future)
	}
	if past < p.temporal.pastEpisodesMin {
		t.Errorf(
			"past-referenced episodes = %d, want at least %d",
			past, p.temporal.pastEpisodesMin,
		)
	}

	// The ingest scenario forwards each fixture reference verbatim.
	for _, e := range f.Episodes {
		args := addMemoryArgs(e)
		want := fmt.Sprintf(`"reference_time":%q`, e.ReferenceTime)
		if !strings.Contains(args, want) {
			t.Errorf(
				"add_memory args for episode %q = %s, want them to contain %s",
				e.Name, args, want,
			)
		}
	}

	for _, name := range p.temporal.factParameters {
		supplied := false
		for _, q := range f.Queries {
			if temporalParameterValue(q, name) != "" {
				supplied = true
				break
			}
		}
		if !supplied {
			t.Errorf("no dated query row supplies the temporal parameter %q", name)
		}
	}

	if len(f.EpisodeWindows) < p.temporal.windowRowsMin {
		t.Errorf(
			"episode windows = %d, want at least %d",
			len(f.EpisodeWindows), p.temporal.windowRowsMin,
		)
	}
	withBoth := 0
	for _, w := range f.EpisodeWindows {
		if w.Before != "" && w.After != "" {
			withBoth++
		}
	}
	if withBoth == 0 {
		t.Error("no episode window supplies both before and after; one row must exercise the complete window")
	}

	// The covering bound must reach every authored reference, or a corpus-wide
	// listing check could not tell a lost episode from a window that closed.
	cover, coverOK := referenceInstant(f.ListingCoverBefore)
	if !coverOK {
		t.Fatalf("listing_cover_before = %q, want a parseable upper bound", f.ListingCoverBefore)
	}
	for _, e := range f.Episodes {
		reference, dated := referenceInstant(e.ReferenceTime)
		if !dated {
			continue
		}
		if reference.After(cover) {
			t.Errorf(
				"episode %q is referenced at %s, beyond the declared listing_cover_before %s; the covering window would omit it",
				e.Name, e.ReferenceTime, f.ListingCoverBefore,
			)
		}
	}

	for _, committed := range []struct {
		name string
		load func(*testing.T) *fixture
	}{
		{name: "original", load: loadTestCorpus},
		{name: "english", load: loadTestEnglishCorpus},
	} {
		t.Run(fmt.Sprintf("%s corpus stays undated", committed.name), func(t *testing.T) {
			loaded := committed.load(t)
			for _, e := range loaded.Episodes {
				if e.ReferenceTime != "" {
					t.Errorf(
						"episode %q declares reference_time %q; the committed corpus stays undated",
						e.Name, e.ReferenceTime,
					)
				}
			}
			for _, q := range loaded.Queries {
				for _, name := range temporalParameterNames {
					if got := temporalParameterValue(q, name); got != "" {
						t.Errorf(
							"query %s supplies %s=%q; the committed corpus carries no temporal filters",
							q.ID, name, got,
						)
					}
				}
			}
			if len(loaded.EpisodeWindows) != 0 {
				t.Errorf(
					"the committed corpus declares %d episode windows, want none",
					len(loaded.EpisodeWindows),
				)
			}
			if loaded.ListingCoverBefore != "" {
				t.Errorf(
					"the committed corpus declares listing_cover_before %q; an undated corpus needs no covering bound and its listing calls stay unchanged",
					loaded.ListingCoverBefore,
				)
			}
		})
	}
}

// TestTemporalArgsForwarding pins the argument construction for all three
// tools, including the byte-identical regression for rows that supply no
// temporal value.
func TestTemporalArgsForwarding(t *testing.T) {
	t.Run("ingest", func(t *testing.T) {
		plain := episode{Name: "n", Body: "b"}
		if got, want := addMemoryArgs(plain), `{"name":"n","text":"b"}`; got != want {
			t.Errorf("undated add_memory args = %s, want the frozen %s", got, want)
		}
		dated := episode{Name: "n", Body: "b", ReferenceTime: "2026-01-15T10:00:00Z"}
		want := `{"name":"n","text":"b","reference_time":"2026-01-15T10:00:00Z"}`
		if got := addMemoryArgs(dated); got != want {
			t.Errorf("dated add_memory args = %s, want %s", got, want)
		}
	})

	t.Run("search", func(t *testing.T) {
		f := loadTestCorpus(t)
		q := f.Queries[0]
		// The pre-change harness marshaled this exact one-field object for both
		// pools; the pin compares against that construction, not against the
		// production struct.
		preChange, err := json.Marshal(struct {
			Query string `json:"query"`
		}{Query: q.Text})
		if err != nil {
			t.Fatalf("cannot build the pre-change argument bytes: %v", err)
		}
		nodes, err := searchNodesArgs(q)
		if err != nil {
			t.Fatalf("searchNodesArgs failed: %v", err)
		}
		facts, err := searchFactsArgs(q)
		if err != nil {
			t.Fatalf("searchFactsArgs failed: %v", err)
		}
		if nodes != string(preChange) {
			t.Errorf("node-search args for a query-only row = %s, want the pre-change %s", nodes, preChange)
		}
		if facts != string(preChange) {
			t.Errorf("fact-search args for a query-only row = %s, want the pre-change %s", facts, preChange)
		}
	})

	t.Run("search forwards temporal filters and keeps nodes query-only", func(t *testing.T) {
		dated := queryRow{
			ID:                 "t",
			Text:               "orchard cider",
			AsOf:               "2024-06-01T00:00:00Z",
			IncludeInvalidated: true,
		}
		facts, err := searchFactsArgs(dated)
		if err != nil {
			t.Fatalf("searchFactsArgs failed: %v", err)
		}
		for _, want := range []string{
			`"as_of":"2024-06-01T00:00:00Z"`,
			`"include_invalidated":true`,
		} {
			if !strings.Contains(facts, want) {
				t.Errorf("fact-search args = %s, want them to contain %s", facts, want)
			}
		}
		nodes, err := searchNodesArgs(dated)
		if err != nil {
			t.Fatalf("searchNodesArgs failed: %v", err)
		}
		if want := `{"query":"orchard cider"}`; nodes != want {
			t.Errorf(
				"node-search args for a row with temporal filters = %s, want the query-only %s",
				nodes, want,
			)
		}
	})

	t.Run("dated rows carry each supplied filter and omit the rest", func(t *testing.T) {
		f := loadTestTemporalCorpus(t)
		seen := make(map[string]bool, len(temporalParameterNames))
		for _, q := range f.Queries {
			args, err := searchFactsArgs(q)
			if err != nil {
				t.Fatalf("searchFactsArgs failed for query %s: %v", q.ID, err)
			}
			for _, name := range temporalParameterNames {
				value := temporalParameterValue(q, name)
				if value == "" {
					if strings.Contains(args, fmt.Sprintf("%q:", name)) {
						t.Errorf(
							"query %s args %s carry %s, but the row supplies no value",
							q.ID, args, name,
						)
					}
					continue
				}
				seen[name] = true
				want := fmt.Sprintf("%q:%q", name, value)
				if name == "include_invalidated" {
					want = fmt.Sprintf("%q:%s", name, value)
				}
				if !strings.Contains(args, want) {
					t.Errorf("query %s args %s do not carry %s", q.ID, args, want)
				}
			}
		}
		for _, name := range temporalParameterNames {
			if !seen[name] {
				t.Errorf("no dated row produced %q in its fact-search args", name)
			}
		}
	})

	t.Run("episode windows", func(t *testing.T) {
		both, err := episodeListArgs(episodeWindowRow{
			ID:     "w01",
			Before: "2100-01-01T00:00:00Z",
			After:  "2024-01-01T00:00:00Z",
		})
		if err != nil {
			t.Fatalf("episodeListArgs failed: %v", err)
		}
		wantBoth := `{"before":"2100-01-01T00:00:00Z","after":"2024-01-01T00:00:00Z"}`
		if both != wantBoth {
			t.Errorf("window args with both bounds = %s, want %s", both, wantBoth)
		}
		upper, err := episodeListArgs(episodeWindowRow{ID: "w03", Before: "2025-01-01T00:00:00Z"})
		if err != nil {
			t.Fatalf("episodeListArgs failed: %v", err)
		}
		wantUpper := `{"before":"2025-01-01T00:00:00Z"}`
		if upper != wantUpper {
			t.Errorf("window args with one bound = %s, want %s", upper, wantUpper)
		}
	})
}

// TestTemporalCorpusRejectsMalformedFixtures pins the loader-level rejections
// that belong to fixture validation; timestamp grammar itself is the tools'.
func TestTemporalCorpusRejectsMalformedFixtures(t *testing.T) {
	base, err := os.ReadFile("testdata/corpus-temporal.yaml")
	if err != nil {
		t.Fatalf("cannot read the committed temporal fixture: %v", err)
	}
	baseYAML := string(base)
	tests := []struct {
		name string
		yaml string
	}{
		{
			name: "episode without a reference time",
			yaml: strings.Replace(baseYAML, "    reference_time: \"2024-03-01T09:00:00Z\"\n", "", 1),
		},
		{
			name: "window without a bound",
			yaml: strings.Replace(
				baseYAML,
				"  - id: w03\n    before: \"2025-01-01T00:00:00Z\"",
				"  - id: w03",
				1,
			),
		},
		{
			name: "unknown temporal key",
			yaml: strings.Replace(baseYAML, "    as_of:", "    as_of_typo:", 1),
		},
		{
			name: "non-boolean include_invalidated",
			yaml: strings.Replace(baseYAML, "    include_invalidated: true", "    include_invalidated: 42", 1),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.yaml == baseYAML {
				t.Fatalf("the variant did not modify the fixture; the replacement no longer matches")
			}
			path := filepath.Join(t.TempDir(), "corpus-temporal.yaml")
			if err := os.WriteFile(path, []byte(tt.yaml), 0o600); err != nil {
				t.Fatalf("cannot stage the fixture variant: %v", err)
			}
			if _, err := loadCorpus(path, temporalProfile()); err == nil {
				t.Errorf("loadCorpus accepted a fixture with %s; want a loader error", tt.name)
			}
		})
	}
}

// submittedRun builds a run state whose ingestion output mirrors the fixture's
// episode order, which is what the corpus-wide listing contracts read.
func submittedRun(f *fixture) *run {
	r := &run{
		fixture: f,
		ingest: &ingestionState{
			episodes: make(map[string]episodeRef, len(f.Episodes)),
			order:    make([]string, 0, len(f.Episodes)),
		},
	}
	for i, e := range f.Episodes {
		id := fmt.Sprintf("uuid-%d", i)
		r.ingest.order = append(r.ingest.order, id)
		r.ingest.episodes[id] = episodeRef{Topic: e.Topic, Name: e.Name}
	}
	return r
}

// TestListingOrderRespectsDefaultWindow pins the populations the corpus-wide
// listing contracts compare against: a default window drops a future
// reference, while the covering window keeps it. An undated corpus keeps
// admission order reversed for both windows.
func TestListingOrderRespectsDefaultWindow(t *testing.T) {
	now := time.Date(2026, 11, 16, 12, 0, 0, 0, time.UTC)

	t.Run("dated corpus", func(t *testing.T) {
		r := submittedRun(loadTestTemporalCorpus(t))
		wantVisible := []string{"uuid-1", "uuid-0"} // ferry, orchard; kiln is future
		if got := listingOrder(r, now, true); !slices.Equal(got, wantVisible) {
			t.Errorf("default-window order = %v, want %v", got, wantVisible)
		}
		wantAll := []string{"uuid-2", "uuid-1", "uuid-0"}
		if got := listingOrder(r, now, false); !slices.Equal(got, wantAll) {
			t.Errorf("covering-window order = %v, want %v", got, wantAll)
		}
	})

	t.Run("undated corpus keeps admission order reversed", func(t *testing.T) {
		f := loadTestCorpus(t)
		r := submittedRun(f)
		want := make([]string, 0, len(f.Episodes))
		for i := len(f.Episodes) - 1; i >= 0; i-- {
			want = append(want, fmt.Sprintf("uuid-%d", i))
		}
		if got := listingOrder(r, now, true); !slices.Equal(got, want) {
			t.Errorf("default-window order = %v, want the reversed admission order %v", got, want)
		}
		if got := listingOrder(r, now, false); !slices.Equal(got, want) {
			t.Errorf("covering-window order = %v, want the reversed admission order %v", got, want)
		}
	})
}

// TestLimitListingArgsByteIdentity pins the get_episodes limit arguments: an
// undated corpus sends exactly the literals it always has, and a declared
// covering bound is appended verbatim.
func TestLimitListingArgsByteIdentity(t *testing.T) {
	const cover = "2100-01-01T00:00:00Z"
	tests := []struct {
		name   string
		limit  *int
		before string
		want   string
	}{
		{name: "undated omitted limit", want: "{}"},
		{name: "undated explicit limit", limit: new(1), want: `{"limit":1}`},
		{name: "covering omitted limit", before: cover, want: `{"before":"2100-01-01T00:00:00Z"}`},
		{name: "covering explicit limit", limit: new(1), before: cover, want: `{"limit":1,"before":"2100-01-01T00:00:00Z"}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := limitListingArgs(tt.limit, tt.before); got != tt.want {
				t.Errorf("limitListingArgs = %s, want %s", got, tt.want)
			}
		})
	}
}
