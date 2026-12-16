package temporallane

import (
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"
)

// fixtureFact is the fact text every seeded edge carries. Uniform text keeps
// retrieval from preferring one fact over another: every fact matches the
// query lexically and every fact embeds to the same vector, so the search
// window covers the whole corpus and set equality is a statement about the
// filter rather than about ranking.
const fixtureFact = "fixture temporal record anchor reference"

// revisionMarker makes the revising fact of the recurrence fixture textually
// distinct from the fact it revises, so the scripted dedupe response can ask
// for the contradiction that closes the original interval.
const revisionMarker = "revision"

// The recurrence fixtures share one endpoint pair and the re-assertion repeats
// the original fact text verbatim, so only its later validity start differs.
const (
	recurrenceSource = "Lane Recurrence Source"
	recurrenceTarget = "Lane Recurrence Target"
)

// The instant every fixture's episode is interpreted against is derived from
// this epoch; the pin matters only in that each fixture gets its own
// reference time.
var referenceEpoch = mustTime("2024-01-05T00:00:00Z")

// laneClockEpoch is where the deterministic creation clock starts. Its
// absolute value is irrelevant; the sequence is what makes creation
// boundaries distinguishable.
var laneClockEpoch = mustTime("2024-12-01T00:00:00Z")

// corpusFixture is one seeded episode: a unique content marker that the
// scripted responses key on, the two entities the extraction reports, the
// single fact asserted, and the validity bounds the extraction pins.
type corpusFixture struct {
	name          string
	marker        string
	source        string
	target        string
	fact          string
	referenceTime time.Time
	validAt       string
	invalidAt     string
}

// corpus is the whole fixture set plus the scripted responses derived from
// it.
type corpus struct {
	fixtures []corpusFixture
	byName   map[string]corpusFixture
}

// newCorpus builds the fixture set. Fixture order is the seeding order and
// is significant in exactly two places: the recurrence trio must be seeded in
// its listed order, and the remaining fixtures are independent of each other.
func newCorpus() *corpus {
	fixtures := []corpusFixture{
		boundedFixture(0, "null-bounds", "", ""),
		boundedFixture(1, "valid-window", "2024-02-01T00:00:00Z", "2024-10-01T00:00:00Z"),
		boundedFixture(2, "valid-at-lower", "2024-03-01T00:00:00Z", ""),
		boundedFixture(3, "valid-below-lower", "2024-02-29T23:59:59.999999Z", ""),
		boundedFixture(4, "valid-above-lower", "2024-03-01T00:00:00.000001Z", ""),
		boundedFixture(5, "valid-at-upper", "2024-09-01T00:00:00Z", ""),
		boundedFixture(6, "valid-below-upper", "2024-08-31T23:59:59.999999Z", ""),
		boundedFixture(7, "valid-above-upper", "2024-09-01T00:00:00.000001Z", ""),
		boundedFixture(8, "invalid-at-as-of", "2024-01-01T00:00:00Z", "2024-06-15T12:00:00Z"),
		boundedFixture(9, "invalid-above-as-of", "2024-01-01T00:00:00Z", "2024-06-15T12:00:00.000001Z"),
		boundedFixture(10, "invalid-below-as-of", "2024-01-01T00:00:00Z", "2024-06-15T11:59:59.999999Z"),
		boundedFixture(11, "valid-at-as-of", "2024-06-15T12:00:00Z", ""),
		boundedFixture(12, "null-valid-ended", "", "2024-10-01T00:00:00Z"),
		boundedFixture(13, "offset-z", "2024-05-01T10:00:00Z", ""),
		boundedFixture(14, "offset-plus-two", "2024-05-01T12:00:00+02:00", ""),
		boundedFixture(15, "valid-window-in-bounds", "2024-05-01T00:00:00Z", "2024-06-01T00:00:00Z"),
		recurrenceFixture("recurrence-base", fixtureFact, "2024-04-01T00:00:00Z", 96),
		recurrenceFixture("recurrence-revision", fmt.Sprintf("%s %s", fixtureFact, revisionMarker), "2024-08-01T00:00:00Z", 97),
		recurrenceFixture("recurrence-reassert", fixtureFact, "2024-11-01T00:00:00Z", 98),
	}
	byName := make(map[string]corpusFixture, len(fixtures))
	for _, fixture := range fixtures {
		byName[fixture.name] = fixture
	}
	return &corpus{fixtures: fixtures, byName: byName}
}

// markerFor builds a fixture's content marker. The delimiters matter: an
// undelimited marker would also match inside a longer fixture name, so the
// client would silently script one fixture's responses into another's prompt.
func markerFor(name string) string {
	return fmt.Sprintf("<<lane-fixture:%s>>", name)
}

// boundedFixture builds one fixture with its own endpoint pair.
func boundedFixture(index int, name, validAt, invalidAt string) corpusFixture {
	return corpusFixture{
		name:          name,
		marker:        markerFor(name),
		source:        fmt.Sprintf("Lane Source %02d", index),
		target:        fmt.Sprintf("Lane Target %02d", index),
		fact:          fixtureFact,
		referenceTime: referenceEpoch.Add(time.Duration(index) * time.Hour),
		validAt:       validAt,
		invalidAt:     invalidAt,
	}
}

// recurrenceFixture builds one member of the recurrence trio: a shared
// endpoint pair, the fact text it asserts, the validity bound it pins, and
// the hour offset of its reference time.
func recurrenceFixture(name, fact, validAt string, referenceHour int) corpusFixture {
	return corpusFixture{
		name:          name,
		marker:        markerFor(name),
		source:        recurrenceSource,
		target:        recurrenceTarget,
		fact:          fact,
		referenceTime: referenceEpoch.Add(time.Duration(referenceHour) * time.Hour),
		validAt:       validAt,
	}
}

// lookup resolves one fixture by name.
func (c *corpus) lookup(name string) corpusFixture {
	fixture, ok := c.byName[name]
	if !ok {
		panic(fmt.Sprintf("the lane corpus has no fixture named %q", name))
	}
	return fixture
}

// names lists the fixture names in seeding order for the report.
func (c *corpus) names() []string {
	out := make([]string, len(c.fixtures))
	for i, fixture := range c.fixtures {
		out[i] = fixture.name
	}
	return out
}

// fixtureFor finds the fixture whose marker appears LAST in the prompt text.
// Extraction prompts carry the previous episodes before the current one, so
// the last marker is the episode being extracted; taking the last occurrence
// keeps the script correct without depending on the prompt's exact layout.
func (c *corpus) fixtureFor(text string) (corpusFixture, error) {
	best := -1
	var found corpusFixture
	ambiguous := false
	for _, fixture := range c.fixtures {
		at := strings.LastIndex(text, fixture.marker)
		switch {
		case at > best:
			best = at
			found = fixture
			ambiguous = false
		case at >= 0 && at == best:
			// Two markers at the same offset means one marker contains the
			// other, so the client cannot tell which fixture this call
			// belongs to; guessing would script the wrong responses.
			ambiguous = true
		}
	}
	if best < 0 {
		return corpusFixture{}, fmt.Errorf(
			"the prompt carried none of the lane fixture markers (%s): the scripted generation client cannot tell which fixture this call belongs to. Seed through the lane corpus or extend the script",
			strings.Join(c.markerList(), ", "))
	}
	if ambiguous {
		return corpusFixture{}, fmt.Errorf(
			"the prompt ended with more than one lane fixture marker at the same position (fixture %q and another): the markers overlap, so the scripted client cannot tell which fixture this call belongs to",
			found.name)
	}
	return found, nil
}

// markerList renders the markers for error messages.
func (c *corpus) markerList() []string {
	out := make([]string, len(c.fixtures))
	for i, fixture := range c.fixtures {
		out[i] = fixture.marker
	}
	return slices.Clip(out)
}

// entitiesResponse renders the entity extraction response for the fixture the
// prompt is extracting.
func (c *corpus) entitiesResponse(user string) (string, error) {
	fixture, err := c.fixtureFor(user)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf(
		`{"extracted_entities":[{"name":%q,"entity_type_id":0,"episode_indices":[0]},{"name":%q,"entity_type_id":0,"episode_indices":[0]}]}`,
		fixture.source, fixture.target), nil
}

// edgesResponse renders the edge extraction response, carrying the fixture's
// pinned validity bounds so the extraction-time bound normalization has
// nothing to fill in unless the fixture deliberately pins null.
func (c *corpus) edgesResponse(user string) (string, error) {
	fixture, err := c.fixtureFor(user)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf(
		`{"edges":[{"source_entity_name":%q,"target_entity_name":%q,"relation_type":"RELATES_TO","fact":%q,"valid_at":%s,"invalid_at":%s,"episode_indices":[0]}]}`,
		fixture.source, fixture.target, fixture.fact,
		jsonStringOrNull(fixture.validAt), jsonStringOrNull(fixture.invalidAt)), nil
}

// duplicateResponse renders the edge dedupe response. Only the revising fact
// of the recurrence fixture asks for a contradiction, and it asks for the
// first candidate, which is the fact it revises. Every other fact, including
// the verbatim re-assertion after the closed interval, reports neither a
// duplicate nor a contradiction, so it is stored as its own fact.
func (c *corpus) duplicateResponse(user string) (string, error) {
	newFact, found := sectionText(user, "<NEW FACT>", "</NEW FACT>")
	if !found {
		return "", fmt.Errorf(
			"the edge dedupe prompt carried no <NEW FACT> section: the scripted client identifies the new fact by that section, so a prompt layout change must be reflected here instead of guessing")
	}
	if strings.Contains(newFact, revisionMarker) {
		return `{"duplicate_facts":[],"contradicted_facts":[0]}`, nil
	}
	return `{"duplicate_facts":[],"contradicted_facts":[]}`, nil
}

// TestFixtureMarkersAreUnambiguous pins that no fixture marker contains
// another: an overlapping marker would let one fixture's responses answer
// another fixture's prompt.
func TestFixtureMarkersAreUnambiguous(t *testing.T) {
	source := newCorpus()
	for _, outer := range source.fixtures {
		for _, inner := range source.fixtures {
			if inner.name == outer.name {
				continue
			}
			if strings.Contains(outer.marker, inner.marker) {
				t.Errorf("the marker of fixture %q (%s) contains the marker of fixture %q (%s): the scripted client could not tell them apart",
					outer.name, outer.marker, inner.name, inner.marker)
			}
		}
	}
}

// TestFixtureSelectionUsesTheLastMarker pins that the extraction prompt's
// current episode wins over the previous episodes it also carries, and that a
// prompt with no marker fails instead of defaulting to some fixture.
func TestFixtureSelectionUsesTheLastMarker(t *testing.T) {
	source := newCorpus()
	previous := source.lookup("valid-window")
	current := source.lookup("valid-at-upper")

	got, err := source.fixtureFor(fmt.Sprintf("previous episode: %s\ncurrent episode: %s", previous.marker, current.marker))
	if err != nil {
		t.Fatalf("resolving the fixture of a two-marker prompt failed: %v", err)
	}
	if got.name != current.name {
		t.Errorf("the last marker resolved to fixture %q, want the current episode's fixture %q", got.name, current.name)
	}

	if _, err := source.fixtureFor("a prompt with no lane marker at all"); err == nil {
		t.Fatalf("a prompt with no fixture marker resolved to a fixture; the client would script responses for an unknown call")
	}
}

// sectionText returns the text between two delimiters.
func sectionText(text, open, close string) (string, bool) {
	_, rest, found := strings.Cut(text, open)
	if !found {
		return "", false
	}
	body, _, found := strings.Cut(rest, close)
	if !found {
		return "", false
	}
	return body, true
}

// jsonStringOrNull renders an empty bound as JSON null.
func jsonStringOrNull(value string) string {
	if value == "" {
		return "null"
	}
	return fmt.Sprintf("%q", value)
}

// mustTime parses a pinned instant or panics: a malformed fixture instant is
// a defect in this file, not a run condition.
func mustTime(value string) time.Time {
	parsed, err := time.Parse(time.RFC3339Nano, value)
	if err != nil {
		panic(fmt.Sprintf("the lane corpus pins the malformed instant %q: %v", value, err))
	}
	return parsed.UTC()
}
