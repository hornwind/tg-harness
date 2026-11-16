package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"gopkg.in/yaml.v3"
)

const clusterNone = "NONE"

// corpusFixturePath is the RUNTIME path of the original corpus, relative to the
// repository root, which is the command's working directory. The selection
// registry below pairs it with the original validation profile, and the
// evidence writer still reads this identifier directly. Unit tests use the
// package-relative "testdata/corpus.yaml" instead, because go test runs with
// the package directory as its working directory.
const corpusFixturePath = "tests/graphtools-e2e/testdata/corpus.yaml"

// englishCorpusPath is the runtime path of the authored English corpus.
const englishCorpusPath = "tests/graphtools-e2e/testdata/corpus-en.yaml"

// temporalCorpusPath is the runtime path of the dated temporal corpus.
const temporalCorpusPath = "tests/graphtools-e2e/testdata/corpus-temporal.yaml"

// topicKeys is the frozen label vocabulary of the original corpus in fixture order.
var topicKeys = []string{"passwords", "aquarium", "bike", "sourdough", "telescope", "chess"}

// The protocol populations are DECLARED ID sets, pinned here as well as in
// corpus_test.go so a hand-edited fixture aborts the run instead of silently
// mis-scoring it. They are not derived predicates: cross_language records
// protocol A6 membership (q01 is RU->RU yet flagged; q10 is EN->RU yet not).
var (
	crossLanguagePopulation   = []string{"q01", "q03", "q04", "q06", "q07"}
	protocolA1Population      = []string{"q01", "q03", "q04", "q06", "q07", "q08", "q09", "q10", "q12"}
	chainWearExemptPopulation = []string{"q05", "q11"}
)

// maxExpectedStatements and maxExpectedEntities bound each English episode's
// authored expectations so neither count-based truncation trigger can fire on
// an honest extraction: the default fact cap is 20 and the default node cap 10.
const (
	maxExpectedStatements = 19
	maxExpectedEntities   = 9
)

// corpusSelection is one selectable corpus: the name the operator passes, the
// runtime path to its data file, and the validation profile bound to it. The
// name selects the pair, so a data file and a profile cannot be mismatched.
type corpusSelection struct {
	name    string
	path    string
	profile *corpusProfile
}

// probePin declares a single-token on-topic query by row ID and expected topic.
type probePin struct {
	id    string
	topic string
}

// populationPin declares the exact ID set one protocol flag must select.
type populationPin struct {
	name string
	ids  []string
	hint string
}

// chainWearRules declares where the chain-wear exemption applies: its anchors
// must occur in this topic's episode body.
type chainWearRules struct {
	topic string
}

// temporalParameterNames is the fact-search temporal argument set in schema
// order. The dated fixture must exercise every one of them.
var temporalParameterNames = []string{
	"valid_at_after", "valid_at_before",
	"invalid_at_after", "invalid_at_before",
	"created_at_after", "created_at_before",
	"as_of", "include_invalidated",
}

// temporalRules declares the dated fixture's authored pins: the reference-time
// literals that are deliberately future-dated, how many episodes must stay in
// the past, which temporal arguments the query rows must exercise, and how many
// listing windows the fixture must declare. The rules are data, like the
// protocol populations, so a hand-edited fixture aborts the load instead of
// silently losing coverage.
//
// The future references are exact literals rather than parsed instants: the
// reference is authored far beyond any plausible wall clock, and pinning the
// literal keeps the check independent of the current time.
type temporalRules struct {
	futureReferences []string
	pastEpisodesMin  int
	factParameters   []string
	windowRowsMin    int
}

// corpusProfile holds every corpus-specific validation rule as data. Shared
// structural invariants are parameterized by these values and apply to every
// corpus; per-episode expectations live in the corpus file.
type corpusProfile struct {
	topics       []string
	episodeCount int
	languageMix  map[string]int

	queryCount  int
	queryRoster string // descriptive roster text for the count error; not a pin
	noneMin     int
	noneMax     int // zero means no upper bound

	probes []probePin

	populations []populationPin
	chainWear   *chainWearRules
	temporal    *temporalRules

	// English-only declarations. Zero values disable the corresponding check.
	englishAnnotations     bool
	singleTokenProbeMin    int
	anchorKeyedMinPerTopic int
	semanticSummaryMin     int
	maxExpectedStatements  int
	maxExpectedEntities    int
}

// resolveCorpus maps a selection name to its data file and profile. It is pure:
// the same name always resolves to the same selection, so preflight, tests, and
// the evidence writer cannot disagree. Unknown names are refused here as well
// as at parse time.
func resolveCorpus(name string) (corpusSelection, error) {
	switch name {
	case "original":
		return corpusSelection{name: "original", path: corpusFixturePath, profile: originalProfile()}, nil
	case "english":
		return corpusSelection{name: "english", path: englishCorpusPath, profile: englishProfile()}, nil
	case "temporal":
		return corpusSelection{name: "temporal", path: temporalCorpusPath, profile: temporalProfile()}, nil
	default:
		return corpusSelection{}, fmt.Errorf(
			"corpus selection %q is not a declared corpus; use original, english, or temporal and rerun", name)
	}
}

// originalProfile reproduces every literal pin the original corpus was
// validated against before the profile split.
func originalProfile() *corpusProfile {
	return &corpusProfile{
		topics:       topicKeys,
		episodeCount: 6,
		languageMix:  map[string]int{"ru": 3, "en": 3},
		queryCount:   16,
		queryRoster:  "q01..q12, c1, c2, p1, p2",
		noneMin:      2,
		noneMax:      2,
		probes: []probePin{
			{id: "p1", topic: "telescope"},
			{id: "p2", topic: "passwords"},
		},
		populations: []populationPin{
			{
				name: "cross_language",
				ids:  crossLanguagePopulation,
				hint: "the flag records protocol A6 membership, not a language-difference rule; restore the declared flags",
			},
			{name: "protocol_a1", ids: protocolA1Population, hint: "restore the declared flags"},
			{name: "chain_wear_exempt", ids: chainWearExemptPopulation, hint: "restore the declared flags"},
		},
		chainWear: &chainWearRules{topic: "bike"},
	}
}

// englishProfile declares the English corpus's own expectations. It carries no
// protocol populations and no chain-wear block.
func englishProfile() *corpusProfile {
	return &corpusProfile{
		topics:       []string{"pottery", "apiary", "climbing", "espresso", "sailing", "orchids", "violin"},
		episodeCount: 7,
		languageMix:  map[string]int{"en": 7},
		queryCount:   15,
		queryRoster:  "a01..a07, s1..s4, c1, c2, p1, p2",
		noneMin:      2,

		englishAnnotations:     true,
		singleTokenProbeMin:    2,
		anchorKeyedMinPerTopic: 1,
		semanticSummaryMin:     2,
		maxExpectedStatements:  maxExpectedStatements,
		maxExpectedEntities:    maxExpectedEntities,
	}
}

// temporalProfile declares the dated corpus's own expectations: dated episodes
// (past and future referenced), one query row per temporal parameter, and
// listing windows that exercise each bound side.
func temporalProfile() *corpusProfile {
	return &corpusProfile{
		topics:       []string{"orchard", "ferry", "kiln"},
		episodeCount: 3,
		languageMix:  map[string]int{"en": 3},
		queryCount:   8,
		queryRoster:  "t01..t08",
		noneMin:      0,
		temporal: &temporalRules{
			futureReferences: []string{"2099-01-01T00:00:00Z"},
			pastEpisodesMin:  2,
			factParameters:   temporalParameterNames,
			windowRowsMin:    2,
		},
	}
}

type runChats struct {
	Primary   int64 `yaml:"primary"`
	Secondary int64 `yaml:"secondary"`
}

type episode struct {
	Topic string `yaml:"topic"`
	Lang  string `yaml:"lang"` // "ru" or "en"
	Name  string `yaml:"name"`
	Body  string `yaml:"body"`

	// ReferenceTime is the optional episode reference time forwarded to
	// add_memory. An empty value omits the key from the tool arguments, so the
	// episode keeps the admission-time reference the journal stamps.
	ReferenceTime string `yaml:"reference_time"`

	// The English profile requires both counts and the proper names the body
	// needs; the original profile leaves them zero-valued.
	ExpectedStatements int      `yaml:"expected_statements"`
	ExpectedEntities   int      `yaml:"expected_entities"`
	ProperNames        []string `yaml:"proper_names"`
}

type poolDocuments struct {
	Nodes bool `yaml:"nodes"`
	Facts bool `yaml:"facts"`
}

type queryRow struct {
	ID              string        `yaml:"id"`
	Text            string        `yaml:"text"`
	Lang            string        `yaml:"lang"`
	Expect          string        `yaml:"expect"`
	CrossLanguage   bool          `yaml:"cross_language"`
	ProtocolA1      bool          `yaml:"protocol_a1"`
	ChainWearExempt bool          `yaml:"chain_wear_exempt"`
	PoolDocuments   poolDocuments `yaml:"pool_documents"`
	SemanticSummary bool          `yaml:"semantic_summary"`

	// Optional fact-search temporal filters, forwarded verbatim to
	// search_memory_facts. An empty value means the row supplies no bound; the
	// tool boundary owns the timestamp grammar and the interaction rules.
	ValidAtAfter       string `yaml:"valid_at_after"`
	ValidAtBefore      string `yaml:"valid_at_before"`
	InvalidAtAfter     string `yaml:"invalid_at_after"`
	InvalidAtBefore    string `yaml:"invalid_at_before"`
	CreatedAtAfter     string `yaml:"created_at_after"`
	CreatedAtBefore    string `yaml:"created_at_before"`
	AsOf               string `yaml:"as_of"`
	IncludeInvalidated bool   `yaml:"include_invalidated"`
}

// episodeWindowRow declares one get_episodes call that bounds the listing
// window by episode reference time. At least one side must carry a bound; an
// absent bound leaves that side open exactly as an omitted tool argument does.
type episodeWindowRow struct {
	ID     string `yaml:"id"`
	Before string `yaml:"before"`
	After  string `yaml:"after"`
}

type fixture struct {
	RunChats         runChats            `yaml:"run_chats"`
	Episodes         []episode           `yaml:"episodes"`
	Queries          []queryRow          `yaml:"queries"`
	EpisodeWindows   []episodeWindowRow  `yaml:"episode_windows"`
	Anchors          map[string][]string `yaml:"anchors"`
	ChainWearAnchors []string            `yaml:"chain_wear_anchors"`

	// ListingCoverBefore is the optional upper bound that reaches every
	// authored episode reference, including references later than the current
	// moment. Corpus-wide listing checks send it verbatim so a store-loss check
	// is not confused with the default window's closing at the current moment.
	ListingCoverBefore string `yaml:"listing_cover_before"`

	raw []byte // unexported: the exact file bytes, for the fingerprint
}

// loadCorpus reads and strictly validates the fixture under the selected
// profile. A malformed or semantically inconsistent fixture is an error, never
// a silent partial load.
func loadCorpus(path string, p *corpusProfile) (*fixture, error) {
	// Step 1: keep the exact bytes on f.raw for the fingerprint.
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf(
			"corpus load failed: cannot read fixture %s: %w. Run the command from the repository root or check the fixture path",
			path, err,
		)
	}
	f := &fixture{raw: raw}

	// Step 2: strict decoding, so a misspelled key fails instead of silently
	// dropping a value.
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	if err := dec.Decode(f); err != nil {
		return nil, fmt.Errorf(
			"corpus load failed: %s does not match the fixture schema: %w. Fix or remove the offending key; strict decoding refuses to guess",
			path, err,
		)
	}

	// Step 3: semantic validation.
	if err := f.validate(p); err != nil {
		return nil, fmt.Errorf(
			"corpus validation failed for %s: %w. Restore the committed fixture content or update the corpus contract together with its tests",
			path, err,
		)
	}
	return f, nil
}

// validate enforces the profile's structural and semantic invariants.
func (f *fixture) validate(p *corpusProfile) error {
	checks := []func(*corpusProfile) error{
		f.validateEpisodes,
		f.validateQueries,
		f.validatePopulations,
		f.validatePoolDocuments,
		f.validateAnchors,
		f.validateRunChats,
		f.validateEpisodeWindows,
		f.validateTemporal,
	}
	if p.englishAnnotations {
		checks = append(checks, f.validateEnglishEpisodeAnnotations, f.validateEnglishQueries)
	}
	for _, check := range checks {
		if err := check(p); err != nil {
			return err
		}
	}
	return nil
}

func (f *fixture) validateEpisodes(p *corpusProfile) error {
	if len(f.Episodes) != p.episodeCount {
		return fmt.Errorf(
			"episodes: got %d episodes, want exactly %d. Restore the authored episodes",
			len(f.Episodes), p.episodeCount,
		)
	}
	seen := make(map[string]bool, len(f.Episodes))
	langCounts := make(map[string]int, len(p.languageMix))
	for i, e := range f.Episodes {
		if !slices.Contains(p.topics, e.Topic) {
			return fmt.Errorf(
				"episodes: row %d has unknown topic %q; the topic must be one of %v",
				i+1, e.Topic, p.topics,
			)
		}
		if seen[e.Topic] {
			return fmt.Errorf(
				"episodes: topic %q appears more than once; each topic must have exactly one episode",
				e.Topic,
			)
		}
		seen[e.Topic] = true
		if _, ok := p.languageMix[e.Lang]; !ok {
			return fmt.Errorf(
				"episodes: row %d (topic %q) has lang %q; want one of %v",
				i+1, e.Topic, e.Lang, sortedMixKeys(p.languageMix),
			)
		}
		langCounts[e.Lang]++
		if e.Name == "" {
			return fmt.Errorf("episodes: row %d (topic %q) has an empty name", i+1, e.Topic)
		}
		if e.Body == "" {
			return fmt.Errorf(
				"episodes: row %d (topic %q) has an empty body; every episode needs authored content",
				i+1, e.Topic,
			)
		}
	}
	if languageMixSummary(langCounts) != languageMixSummary(p.languageMix) {
		return fmt.Errorf(
			"episodes: language split is %s; want exactly %s",
			languageMixSummary(langCounts), languageMixSummary(p.languageMix),
		)
	}
	return nil
}

func (f *fixture) validateQueries(p *corpusProfile) error {
	if len(f.Queries) != p.queryCount {
		return fmt.Errorf(
			"queries: got %d rows, want exactly %d (%s)",
			len(f.Queries), p.queryCount, p.queryRoster,
		)
	}
	seen := make(map[string]bool, len(f.Queries))
	none := 0
	for i, q := range f.Queries {
		if q.ID == "" {
			return fmt.Errorf("queries: row %d has an empty id", i+1)
		}
		if seen[q.ID] {
			return fmt.Errorf(
				"queries: row %d repeats id %q; query ids must be unique",
				i+1, q.ID,
			)
		}
		seen[q.ID] = true
		if q.Text == "" {
			return fmt.Errorf("queries: row %s has empty text", q.ID)
		}
		if q.Expect != clusterNone && !slices.Contains(p.topics, q.Expect) {
			return fmt.Errorf(
				"queries: row %s has unknown expect label %q; want one of %v or %q",
				q.ID, q.Expect, p.topics, clusterNone,
			)
		}
		if q.Expect == clusterNone {
			none++
		}
	}
	if none < p.noneMin || (p.noneMax > 0 && none > p.noneMax) {
		want := fmt.Sprintf("exactly %d", p.noneMin)
		if p.noneMax == 0 || p.noneMax != p.noneMin {
			want = fmt.Sprintf("at least %d", p.noneMin)
		}
		return fmt.Errorf(
			"queries: %d rows expect %s; want %s off-topic controls",
			none, clusterNone, want,
		)
	}
	for _, pin := range p.probes {
		q, ok := f.queryByID(pin.id)
		if !ok {
			return fmt.Errorf(
				"queries: probe row %s is missing; the fixture must keep both single-token probes",
				pin.id,
			)
		}
		if len(strings.Fields(q.Text)) != 1 {
			return fmt.Errorf(
				"queries: probe %s must be a single-token query, got %q",
				pin.id, q.Text,
			)
		}
		if q.Expect != pin.topic {
			return fmt.Errorf(
				"queries: probe %s must be labeled %q, got %q; the probes are on-topic queries, never off-topic controls",
				pin.id, pin.topic, q.Expect,
			)
		}
	}
	return nil
}

// validatePopulations pins the profile's declared ID sets. Off-topic status is
// derived from expect == NONE, never from a separate control flag; the same
// holds for every population flag.
func (f *fixture) validatePopulations(p *corpusProfile) error {
	flagged := func(pick func(queryRow) bool) []string {
		var ids []string
		for _, q := range f.Queries {
			if pick(q) {
				ids = append(ids, q.ID)
			}
		}
		return ids
	}
	for _, pin := range p.populations {
		got := flagged(populationPicker(pin.name))
		if !sameIDSet(got, pin.ids) {
			return fmt.Errorf(
				"%s population is %v; want exactly %v; %s",
				pin.name, got, pin.ids, pin.hint,
			)
		}
	}
	if p.chainWear == nil {
		return nil
	}
	for _, pin := range p.populations {
		if pin.name != "chain_wear_exempt" {
			continue
		}
		for _, id := range pin.ids {
			if q, ok := f.queryByID(id); !ok || q.Expect != p.chainWear.topic {
				return fmt.Errorf(
					"chain_wear_exempt row %s must exist and expect %q; the exemption applies only to the %s queries",
					id, p.chainWear.topic, p.chainWear.topic,
				)
			}
		}
	}
	return nil
}

// populationPicker selects the query flag a declared population name refers to.
func populationPicker(flag string) func(queryRow) bool {
	switch flag {
	case "cross_language":
		return func(q queryRow) bool { return q.CrossLanguage }
	case "protocol_a1":
		return func(q queryRow) bool { return q.ProtocolA1 }
	case "chain_wear_exempt":
		return func(q queryRow) bool { return q.ChainWearExempt }
	default:
		return func(queryRow) bool { return false }
	}
}

func (f *fixture) validatePoolDocuments(_ *corpusProfile) error {
	for _, q := range f.Queries {
		if q.Expect == clusterNone {
			if q.PoolDocuments.Nodes || q.PoolDocuments.Facts {
				return fmt.Errorf(
					"queries: row %s expects %s but declares pool documents (nodes=%v facts=%v); off-topic rows declare both pools empty",
					q.ID, clusterNone, q.PoolDocuments.Nodes, q.PoolDocuments.Facts,
				)
			}
			continue
		}
		if !q.PoolDocuments.Nodes || !q.PoolDocuments.Facts {
			return fmt.Errorf(
				"queries: on-topic row %s (%s) must declare documents in both pools, got nodes=%v facts=%v",
				q.ID, q.Expect, q.PoolDocuments.Nodes, q.PoolDocuments.Facts,
			)
		}
	}
	return nil
}

func (f *fixture) validateAnchors(p *corpusProfile) error {
	for topic, anchors := range f.Anchors {
		if !slices.Contains(p.topics, topic) {
			return fmt.Errorf(
				"anchors: key %q is not a known topic; want one of %v. Check the spelling of the anchors keys",
				topic, p.topics,
			)
		}
		if slices.Contains(anchors, "") {
			return fmt.Errorf("anchors: topic %q has an empty anchor string; remove it", topic)
		}
	}
	for _, topic := range p.topics {
		if len(f.Anchors[topic]) == 0 {
			return fmt.Errorf(
				"anchors: topic %q has no anchors; an anchor-less topic would make every one of its rows unclusterable",
				topic,
			)
		}
	}
	for _, a := range p.topics {
		for _, b := range p.topics {
			if a == b {
				continue
			}
			ep, ok := f.episodeByTopic(b)
			if !ok {
				return fmt.Errorf(
					"anchors: cannot check disjointness, the episode for topic %q is missing", b,
				)
			}
			for _, x := range f.Anchors[a] {
				for _, y := range f.Anchors[b] {
					if strings.Contains(strings.ToLower(y), strings.ToLower(x)) {
						return fmt.Errorf(
							"anchors: %q (topic %q) is a case-insensitive substring of %q (topic %q); anchors must be pairwise disjoint across topics",
							x, a, y, b,
						)
					}
				}
				if containsAnchor(ep.Body, []string{x}) {
					return fmt.Errorf(
						"anchors: %q (topic %q) occurs in the %q episode body; a shared token would mislabel rows across those clusters",
						x, a, b,
					)
				}
			}
		}
	}
	if p.chainWear == nil {
		return nil
	}
	if len(f.ChainWearAnchors) == 0 {
		return fmt.Errorf(
			"chain_wear_anchors: the list is empty; the exemption needs at least one anchor to match against extracted facts",
		)
	}
	if slices.Contains(f.ChainWearAnchors, "") {
		return fmt.Errorf("chain_wear_anchors: contains an empty anchor string; remove it")
	}
	for _, x := range f.ChainWearAnchors {
		for _, topic := range p.topics {
			if topic == p.chainWear.topic {
				continue
			}
			for _, y := range f.Anchors[topic] {
				lx, ly := strings.ToLower(x), strings.ToLower(y)
				if strings.Contains(ly, lx) || strings.Contains(lx, ly) {
					return fmt.Errorf(
						"chain_wear_anchors: %q collides with anchor %q of topic %q; the exemption anchors must be disjoint from every other topic",
						x, y, topic,
					)
				}
			}
		}
	}
	exempt, ok := f.episodeByTopic(p.chainWear.topic)
	if !ok {
		return fmt.Errorf("chain_wear_anchors: the %s episode is missing", p.chainWear.topic)
	}
	if !containsAnchor(exempt.Body, f.ChainWearAnchors) {
		return fmt.Errorf(
			"chain_wear_anchors: none of %v occurs in the %s episode body; the exemption could never be evaluated honestly",
			f.ChainWearAnchors, p.chainWear.topic,
		)
	}
	return nil
}

func (f *fixture) validateRunChats(_ *corpusProfile) error {
	if f.RunChats.Primary == 0 || f.RunChats.Secondary == 0 {
		return fmt.Errorf(
			"run_chats: both identifiers must be nonzero (primary=%d secondary=%d); a zero chat ID is rejected by the tool guard",
			f.RunChats.Primary, f.RunChats.Secondary,
		)
	}
	if f.RunChats.Primary == f.RunChats.Secondary {
		return fmt.Errorf(
			"run_chats: primary and secondary are both %d; distinct identifiers are required or the cross-scope assertion is vacuous",
			f.RunChats.Primary,
		)
	}
	return nil
}

// validateEpisodeWindows enforces the structural rules every declared window
// row must satisfy: a unique identifier and at least one bound.
func (f *fixture) validateEpisodeWindows(p *corpusProfile) error {
	seen := make(map[string]bool, len(f.EpisodeWindows))
	for i, w := range f.EpisodeWindows {
		if w.ID == "" {
			return fmt.Errorf("episode_windows: row %d has an empty id", i+1)
		}
		if seen[w.ID] {
			return fmt.Errorf(
				"episode_windows: row %d repeats id %q; window ids must be unique",
				i+1, w.ID,
			)
		}
		seen[w.ID] = true
		if w.Before == "" && w.After == "" {
			return fmt.Errorf(
				"episode_windows: row %s supplies neither before nor after; a window row must bound at least one side",
				w.ID,
			)
		}
	}
	if p.temporal == nil || len(f.EpisodeWindows) >= p.temporal.windowRowsMin {
		return nil
	}
	return fmt.Errorf(
		"episode_windows: got %d rows, want at least %d so each bound side is exercised",
		len(f.EpisodeWindows), p.temporal.windowRowsMin,
	)
}

// validateTemporal enforces the dated fixture's authored coverage pins. It
// checks declarations, never timestamp grammar: the tool boundary owns that,
// and the harness forwards the values verbatim.
func (f *fixture) validateTemporal(p *corpusProfile) error {
	rules := p.temporal
	if rules == nil {
		return nil
	}
	future := make(map[string]bool, len(rules.futureReferences))
	for _, reference := range rules.futureReferences {
		future[reference] = true
	}
	gotFuture, past := 0, 0
	for i, e := range f.Episodes {
		if e.ReferenceTime == "" {
			return fmt.Errorf(
				"episodes: row %d (topic %q) has no reference_time; a dated corpus declares an explicit reference for every episode",
				i+1, e.Topic,
			)
		}
		if future[e.ReferenceTime] {
			gotFuture++
			continue
		}
		past++
	}
	if gotFuture == 0 {
		return fmt.Errorf(
			"episodes: no episode carries one of the declared future references %v; a future-referenced episode is what the default listing window is meant to exclude",
			rules.futureReferences,
		)
	}
	if past < rules.pastEpisodesMin {
		return fmt.Errorf(
			"episodes: %d episodes carry a past reference, want at least %d; the corpus needs both sides of the current moment",
			past, rules.pastEpisodesMin,
		)
	}
	missing := make([]string, 0, len(rules.factParameters))
	for _, name := range rules.factParameters {
		supplied := false
		for _, q := range f.Queries {
			if temporalParameterValue(q, name) != "" {
				supplied = true
				break
			}
		}
		if !supplied {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf(
			"queries: no row supplies the temporal parameter(s) %v; every temporal argument needs at least one authored row",
			missing,
		)
	}
	withBoth := 0
	for _, w := range f.EpisodeWindows {
		if w.Before != "" && w.After != "" {
			withBoth++
		}
	}
	if withBoth == 0 {
		return fmt.Errorf(
			"episode_windows: no row supplies both before and after; one row must exercise the complete window end to end",
		)
	}
	if f.ListingCoverBefore == "" {
		return fmt.Errorf(
			"listing_cover_before: the dated corpus must declare the upper bound that reaches every authored reference, or a corpus-wide listing check cannot separate a missing episode from the default window closing at the current moment",
		)
	}
	return nil
}

// temporalParameterValue returns the value a query row supplies for one
// temporal parameter name, or an empty string when the row supplies none. The
// names are the tool parameter names, so the fixture, the argument builder, and
// the coverage check cannot drift apart.
func temporalParameterValue(q queryRow, name string) string {
	switch name {
	case "valid_at_after":
		return q.ValidAtAfter
	case "valid_at_before":
		return q.ValidAtBefore
	case "invalid_at_after":
		return q.InvalidAtAfter
	case "invalid_at_before":
		return q.InvalidAtBefore
	case "created_at_after":
		return q.CreatedAtAfter
	case "created_at_before":
		return q.CreatedAtBefore
	case "as_of":
		return q.AsOf
	case "include_invalidated":
		if q.IncludeInvalidated {
			return "true"
		}
	}
	return ""
}

// validateEnglishEpisodeAnnotations enforces the English profile's per-episode
// annotations: both expected counts and exhaustive proper-name declarations.
func (f *fixture) validateEnglishEpisodeAnnotations(p *corpusProfile) error {
	for i, e := range f.Episodes {
		row := fmt.Sprintf("row %d (topic %q)", i+1, e.Topic)
		if e.ExpectedStatements == 0 {
			return fmt.Errorf(
				"episodes: %s is missing expected_statements; every English episode declares its atomic-statement count before any scores exist",
				row,
			)
		}
		if e.ExpectedStatements < 1 || e.ExpectedStatements > p.maxExpectedStatements {
			return fmt.Errorf(
				"episodes: %s has expected_statements %d; want 1..%d so the fact-count truncation trigger stays clear",
				row, e.ExpectedStatements, p.maxExpectedStatements,
			)
		}
		if e.ExpectedEntities == 0 {
			return fmt.Errorf(
				"episodes: %s is missing expected_entities; every English episode declares the distinct entities it should yield",
				row,
			)
		}
		if e.ExpectedEntities < 1 || e.ExpectedEntities > p.maxExpectedEntities {
			return fmt.Errorf(
				"episodes: %s has expected_entities %d; want 1..%d so the node-cap truncation trigger stays clear",
				row, e.ExpectedEntities, p.maxExpectedEntities,
			)
		}
		for _, name := range e.ProperNames {
			if name == "" {
				return fmt.Errorf(
					"episodes: %s declares an empty proper name; remove it and declare the name in full",
					row,
				)
			}
			if !strings.Contains(e.Body, name) {
				return fmt.Errorf(
					"episodes: %s declares proper name %q, which does not occur verbatim in the body; proper_names may list only names the body contains",
					row, name,
				)
			}
		}
		if run := firstOutsideRun(removeDeclaredNames(e.Body, e.ProperNames)); run != "" {
			return fmt.Errorf(
				"episodes: %s leaves non-Latin text %q after removing the declared proper_names %v; add the full name to proper_names (a strict prefix leaves a fragment)",
				row, run, e.ProperNames,
			)
		}
		if len(e.ProperNames) > 0 && !outsideLatinScripts(e.Body) {
			return fmt.Errorf(
				"episodes: %s declares proper_names %v but the body needs no non-Latin exemption; leave proper_names absent or empty when the body is Latin-only",
				row, e.ProperNames,
			)
		}
	}
	return nil
}

// validateEnglishQueries enforces the English profile's query declarations:
// semantic-match-in-summary cases, controls, probes, and anchor-keyed coverage.
func (f *fixture) validateEnglishQueries(p *corpusProfile) error {
	semantic := 0
	singleTokenOnTopic := 0
	for _, q := range f.Queries {
		if q.CrossLanguage || q.ProtocolA1 || q.ChainWearExempt {
			return fmt.Errorf(
				"queries: row %s sets a protocol population flag; the English corpus declares no protocol populations, clear the flag",
				q.ID,
			)
		}
		if q.Expect != clusterNone && len(strings.Fields(q.Text)) == 1 {
			singleTokenOnTopic++
		}
		if !q.SemanticSummary {
			continue
		}
		semantic++
		ep, ok := f.episodeByTopic(q.Expect)
		if !ok {
			return fmt.Errorf(
				"queries: semantic case %s expects %q, which is not an episode topic; point the case at its answer episode",
				q.ID, q.Expect,
			)
		}
		if err := semanticSummaryDefect(q, ep, f.Anchors, p.topics); err != nil {
			return err
		}
	}
	if semantic < p.semanticSummaryMin {
		return fmt.Errorf(
			"queries: %d rows declare semantic_summary; want at least %d semantic-match-in-summary cases so the summary arm is exercised",
			semantic, p.semanticSummaryMin,
		)
	}
	if singleTokenOnTopic < p.singleTokenProbeMin {
		return fmt.Errorf(
			"queries: %d single-token on-topic probes; want at least %d",
			singleTokenOnTopic, p.singleTokenProbeMin,
		)
	}
	for _, topic := range p.topics {
		keyed := 0
		for _, q := range f.Queries {
			if q.Expect == topic && containsAnchor(q.Text, f.Anchors[topic]) {
				keyed++
			}
		}
		if keyed < p.anchorKeyedMinPerTopic {
			return fmt.Errorf(
				"queries: topic %q has %d anchor-keyed rows; want at least %d so the anchor arm covers every episode",
				topic, keyed, p.anchorKeyedMinPerTopic,
			)
		}
	}
	return nil
}

// semanticSummaryDefect reports why a declared semantic-match-in-summary query
// cannot be rescued by the summary arm alone. A valid case shares a body
// content token and matches no anchor token and no name token, because either
// kind of match lets another retrieval arm answer it.
func semanticSummaryDefect(q queryRow, ep episode, anchors map[string][]string, topics []string) error {
	if !tokenSetsIntersect(contentTokens(q.Text), contentTokens(ep.Body)) {
		return fmt.Errorf(
			"queries: semantic case %s shares no content token of the %q episode body; the summary arm cannot rescue a query with no body vocabulary",
			q.ID, ep.Topic,
		)
	}
	for _, topic := range topics {
		if anchor, ok := matchingAnchor(q.Text, anchors[topic]); ok {
			return fmt.Errorf(
				"queries: semantic case %s matches anchor token %q of topic %q; an anchor match makes the case vacuous because the anchor arm already rescues it",
				q.ID, anchor, topic,
			)
		}
	}
	if token, ok := matchingNameToken(q.Text, ep.Name); ok {
		return fmt.Errorf(
			"queries: semantic case %s matches name token %q of episode %q; the name arms index that token, so only a name-free query tests the summary arm",
			q.ID, token, ep.Name,
		)
	}
	return nil
}

// contentTokens lowercases whitespace tokens and keeps those at least three
// characters long, the overlap vocabulary the semantic-case rule uses.
func contentTokens(text string) map[string]bool {
	tokens := make(map[string]bool)
	for _, field := range strings.Fields(text) {
		token := strings.ToLower(field)
		if len([]rune(token)) >= 3 {
			tokens[token] = true
		}
	}
	return tokens
}

func tokenSetsIntersect(a, b map[string]bool) bool {
	for token := range a {
		if b[token] {
			return true
		}
	}
	return false
}

// matchingAnchor returns the first anchor any topic that occurs in the text,
// under the same case-insensitive substring rule the anchor algebra uses.
func matchingAnchor(text string, anchors []string) (string, bool) {
	lower := strings.ToLower(text)
	for _, anchor := range anchors {
		if anchor != "" && strings.Contains(lower, strings.ToLower(anchor)) {
			return anchor, true
		}
	}
	return "", false
}

// matchingNameToken reports whether the query contains one of the episode
// name's alphanumeric tokens, matched case-insensitively as a whole token.
func matchingNameToken(query, name string) (string, bool) {
	queryTokens := make(map[string]bool)
	for _, token := range splitAlphanumeric(query) {
		queryTokens[strings.ToLower(token)] = true
	}
	for _, token := range splitAlphanumeric(name) {
		if queryTokens[strings.ToLower(token)] {
			return token, true
		}
	}
	return "", false
}

// splitAlphanumeric splits on boundaries between alphanumeric and other
// characters, so "e2e-en-01-telescope" yields e2e, en, 01, telescope.
func splitAlphanumeric(text string) []string {
	return strings.FieldsFunc(text, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
}

// outsideLatinCommonInherited reports whether r falls outside the Latin,
// Common, and Inherited scripts. This is the classification the compliance gate
// applies after it removes the declared proper names.
func outsideLatinCommonInherited(r rune) bool {
	return !unicode.In(r, unicode.Latin, unicode.Common, unicode.Inherited)
}

func outsideLatinScripts(text string) bool {
	for _, r := range text {
		if outsideLatinCommonInherited(r) {
			return true
		}
	}
	return false
}

// firstOutsideRun returns the first maximal run of characters outside the
// Latin, Common, and Inherited scripts, or an empty string when none remain.
func firstOutsideRun(text string) string {
	start := -1
	for i, r := range text {
		if outsideLatinCommonInherited(r) {
			if start < 0 {
				start = i
			}
			continue
		}
		if start >= 0 {
			return text[start:i]
		}
	}
	if start >= 0 {
		return text[start:]
	}
	return ""
}

// removeDeclaredNames removes every verbatim, case-sensitive occurrence of the
// declared names, longest first so a longer declared name wins over a shorter
// one it contains.
func removeDeclaredNames(body string, names []string) string {
	ordered := slices.Clone(names)
	slices.SortFunc(ordered, func(a, b string) int { return len(b) - len(a) })
	for _, name := range ordered {
		if name == "" {
			continue
		}
		body = strings.ReplaceAll(body, name, "")
	}
	return body
}

// sortedMixKeys returns a language mix's keys in stable order.
func sortedMixKeys(mix map[string]int) []string {
	keys := make([]string, 0, len(mix))
	for key := range mix {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	return keys
}

// languageMixSummary renders a language mix as "3 ru / 3 en" in stable order.
func languageMixSummary(mix map[string]int) string {
	keys := sortedMixKeys(mix)
	parts := make([]string, 0, len(keys))
	for _, key := range keys {
		parts = append(parts, fmt.Sprintf("%d %s", mix[key], key))
	}
	return strings.Join(parts, " / ")
}

// fingerprint is the SHA-256 hex of the exact file bytes, recorded in
// provenance so a corpus revision is visible in the evidence.
func (f *fixture) fingerprint() string {
	sum := sha256.Sum256(f.raw)
	return hex.EncodeToString(sum[:])
}

// chatID resolves the frozen chat-selection option to a declared run constant.
func (f *fixture) chatID(selection string) (int64, error) {
	switch selection {
	case "primary":
		return f.RunChats.Primary, nil
	case "secondary":
		return f.RunChats.Secondary, nil
	default:
		return 0, fmt.Errorf("chat selection %q is not a declared run constant; use primary or secondary", selection)
	}
}

// groupKey is the decimal chat identifier with no prefix, per the repository's
// bucket-naming rule. It is never passed as a tool argument.
func groupKey(chatID int64) string {
	return strconv.FormatInt(chatID, 10)
}

// Callers must override queryByID rows on a COPY, never mutate the loaded
// fixture in place: an in-place edit changes the fingerprint mid-run and breaks
// the label invariants.
func (f *fixture) queryByID(id string) (queryRow, bool) {
	for _, q := range f.Queries {
		if q.ID == id {
			return q, true
		}
	}
	return queryRow{}, false
}

func (f *fixture) episodeByTopic(topic string) (episode, bool) {
	for _, e := range f.Episodes {
		if e.Topic == topic {
			return e, true
		}
	}
	return episode{}, false
}

// episodeByName resolves a listed episode by the name it was submitted under.
// The result envelope carries the name but not the reference time, so the name
// is what lets a listing assertion recover the fixture's declared reference.
func (f *fixture) episodeByName(name string) (episode, bool) {
	for _, e := range f.Episodes {
		if e.Name == name {
			return e, true
		}
	}
	return episode{}, false
}

func (f *fixture) anchorsFor(topic string) []string {
	return f.Anchors[topic]
}

// containsAnchor is the shared case-insensitive substring predicate the verdict
// layer uses. It is defined here so keying and fixture validation cannot drift.
func containsAnchor(text string, anchors []string) bool {
	lower := strings.ToLower(text)
	for _, a := range anchors {
		if a != "" && strings.Contains(lower, strings.ToLower(a)) {
			return true
		}
	}
	return false
}

// sameIDSet reports whether two ID slices hold the same set of strings.
func sameIDSet(got, want []string) bool {
	if len(got) != len(want) {
		return false
	}
	g := slices.Clone(got)
	w := slices.Clone(want)
	slices.Sort(g)
	slices.Sort(w)
	return slices.Equal(g, w)
}
