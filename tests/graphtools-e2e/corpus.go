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

	"gopkg.in/yaml.v3"
)

const clusterNone = "NONE"

// corpusFixturePath is the RUNTIME path, relative to the repository root, which
// is the command's working directory. TASK-007 preflight passes this constant to
// loadCorpus. Unit tests use the package-relative "testdata/corpus.yaml" instead,
// because go test runs with the package directory as its working directory.
const corpusFixturePath = "tests/graphtools-e2e/testdata/corpus.yaml"

// topicKeys is the frozen label vocabulary in fixture order.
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

type runChats struct {
	Primary   int64 `yaml:"primary"`
	Secondary int64 `yaml:"secondary"`
}

type episode struct {
	Topic string `yaml:"topic"`
	Lang  string `yaml:"lang"` // "ru" or "en"
	Name  string `yaml:"name"`
	Body  string `yaml:"body"`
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
}

type fixture struct {
	RunChats         runChats            `yaml:"run_chats"`
	Episodes         []episode           `yaml:"episodes"`
	Queries          []queryRow          `yaml:"queries"`
	Anchors          map[string][]string `yaml:"anchors"`
	ChainWearAnchors []string            `yaml:"chain_wear_anchors"`

	raw []byte // unexported: the exact file bytes, for the fingerprint
}

// loadCorpus reads and strictly validates the fixture. A malformed or
// semantically inconsistent fixture is an error, never a silent partial load.
func loadCorpus(path string) (*fixture, error) {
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
	if err := f.validate(); err != nil {
		return nil, fmt.Errorf(
			"corpus validation failed for %s: %w. Restore the committed fixture content or update the corpus contract together with its tests",
			path, err,
		)
	}
	return f, nil
}

// validate enforces the structural and semantic invariants.
func (f *fixture) validate() error {
	for _, check := range []func() error{
		f.validateEpisodes,
		f.validateQueries,
		f.validatePopulations,
		f.validatePoolDocuments,
		f.validateAnchors,
		f.validateRunChats,
	} {
		if err := check(); err != nil {
			return err
		}
	}
	return nil
}

func (f *fixture) validateEpisodes() error {
	if len(f.Episodes) != len(topicKeys) {
		return fmt.Errorf(
			"episodes: got %d episodes, want exactly %d. Restore the six authored episodes",
			len(f.Episodes), len(topicKeys),
		)
	}
	seen := make(map[string]bool, len(f.Episodes))
	ru, en := 0, 0
	for i, e := range f.Episodes {
		if !slices.Contains(topicKeys, e.Topic) {
			return fmt.Errorf(
				"episodes: row %d has unknown topic %q; the topic must be one of %v",
				i+1, e.Topic, topicKeys,
			)
		}
		if seen[e.Topic] {
			return fmt.Errorf(
				"episodes: topic %q appears more than once; each topic must have exactly one episode",
				e.Topic,
			)
		}
		seen[e.Topic] = true
		if e.Lang != "ru" && e.Lang != "en" {
			return fmt.Errorf(
				"episodes: row %d (topic %q) has lang %q; want %q or %q",
				i+1, e.Topic, e.Lang, "ru", "en",
			)
		}
		if e.Lang == "ru" {
			ru++
		} else {
			en++
		}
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
	if ru != 3 || en != 3 {
		return fmt.Errorf("episodes: language split is %d ru / %d en; want exactly 3 of each", ru, en)
	}
	return nil
}

func (f *fixture) validateQueries() error {
	if len(f.Queries) != 16 {
		return fmt.Errorf(
			"queries: got %d rows, want exactly 16 (q01..q12, c1, c2, p1, p2)",
			len(f.Queries),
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
		if q.Expect != clusterNone && !slices.Contains(topicKeys, q.Expect) {
			return fmt.Errorf(
				"queries: row %s has unknown expect label %q; want one of %v or %q",
				q.ID, q.Expect, topicKeys, clusterNone,
			)
		}
		if q.Expect == clusterNone {
			none++
		}
	}
	if none != 2 {
		return fmt.Errorf(
			"queries: %d rows expect %s; want exactly 2 (the dirigible controls c1 and c2)",
			none, clusterNone,
		)
	}
	probes := []struct {
		id    string
		topic string
	}{
		{"p1", "telescope"},
		{"p2", "passwords"},
	}
	for _, p := range probes {
		q, ok := f.queryByID(p.id)
		if !ok {
			return fmt.Errorf(
				"queries: probe row %s is missing; the fixture must keep both single-token probes",
				p.id,
			)
		}
		if len(strings.Fields(q.Text)) != 1 {
			return fmt.Errorf(
				"queries: probe %s must be a single-token query, got %q",
				p.id, q.Text,
			)
		}
		if q.Expect != p.topic {
			return fmt.Errorf(
				"queries: probe %s must be labeled %q, got %q; the probes are on-topic queries, never off-topic controls",
				p.id, p.topic, q.Expect,
			)
		}
	}
	return nil
}

// validatePopulations pins the protocol-declared ID sets. Off-topic status is
// derived from expect == NONE, never from a separate control flag; the same
// holds for every population flag below.
func (f *fixture) validatePopulations() error {
	flagged := func(pick func(queryRow) bool) []string {
		var ids []string
		for _, q := range f.Queries {
			if pick(q) {
				ids = append(ids, q.ID)
			}
		}
		return ids
	}
	if got := flagged(func(q queryRow) bool { return q.CrossLanguage }); !sameIDSet(got, crossLanguagePopulation) {
		return fmt.Errorf(
			"cross_language population is %v; want exactly %v. The flag records protocol A6 membership, not a language-difference rule; restore the declared flags",
			got, crossLanguagePopulation,
		)
	}
	if got := flagged(func(q queryRow) bool { return q.ProtocolA1 }); !sameIDSet(got, protocolA1Population) {
		return fmt.Errorf(
			"protocol_a1 population is %v; want exactly %v; restore the declared flags",
			got, protocolA1Population,
		)
	}
	if got := flagged(func(q queryRow) bool { return q.ChainWearExempt }); !sameIDSet(got, chainWearExemptPopulation) {
		return fmt.Errorf(
			"chain_wear_exempt population is %v; want exactly %v; restore the declared flags",
			got, chainWearExemptPopulation,
		)
	}
	for _, id := range chainWearExemptPopulation {
		if q, ok := f.queryByID(id); !ok || q.Expect != "bike" {
			return fmt.Errorf(
				"chain_wear_exempt row %s must exist and expect %q; the exemption applies only to the bike queries",
				id, "bike",
			)
		}
	}
	return nil
}

func (f *fixture) validatePoolDocuments() error {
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

func (f *fixture) validateAnchors() error {
	for topic, anchors := range f.Anchors {
		if !slices.Contains(topicKeys, topic) {
			return fmt.Errorf(
				"anchors: key %q is not a known topic; want one of %v. Check the spelling of the anchors keys",
				topic, topicKeys,
			)
		}
		if slices.Contains(anchors, "") {
			return fmt.Errorf("anchors: topic %q has an empty anchor string; remove it", topic)
		}
	}
	for _, topic := range topicKeys {
		if len(f.Anchors[topic]) == 0 {
			return fmt.Errorf(
				"anchors: topic %q has no anchors; an anchor-less topic would make every one of its rows unclusterable",
				topic,
			)
		}
	}
	for _, a := range topicKeys {
		for _, b := range topicKeys {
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
	if len(f.ChainWearAnchors) == 0 {
		return fmt.Errorf(
			"chain_wear_anchors: the list is empty; the queries 5/11 exemption needs at least one anchor to match against extracted facts",
		)
	}
	if slices.Contains(f.ChainWearAnchors, "") {
		return fmt.Errorf("chain_wear_anchors: contains an empty anchor string; remove it")
	}
	for _, x := range f.ChainWearAnchors {
		for _, topic := range topicKeys {
			if topic == "bike" {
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
	bike, ok := f.episodeByTopic("bike")
	if !ok {
		return fmt.Errorf("chain_wear_anchors: the bike episode is missing")
	}
	if !containsAnchor(bike.Body, f.ChainWearAnchors) {
		return fmt.Errorf(
			"chain_wear_anchors: none of %v occurs in the bike episode body; the exemption could never be evaluated honestly",
			f.ChainWearAnchors,
		)
	}
	return nil
}

func (f *fixture) validateRunChats() error {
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

// fingerprint is the SHA-256 hex of the exact file bytes, recorded in
// provenance by TASK-017 so a corpus revision is visible in the evidence.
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

// queryByID rows must be overridden on a COPY by callers (TASK-019), never
// mutated on the loaded fixture in place: an in-place edit changes the
// fingerprint mid-run and breaks the label invariants.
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
