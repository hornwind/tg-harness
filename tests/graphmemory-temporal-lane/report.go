package temporallane

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

// report is one run's record: which providers were exercised, which shapes
// ran, which fixtures seeded the graph, and the pinned search recipe. It is
// written to a file and echoed into the test log, so a reader can tell a
// complete run from one that skipped every endpoint.
type report struct {
	groupID      string
	gateRequired bool
	recipePin    string
	fixtures     []string
	providers    []*providerReport
}

// providerReport is one provider's slice of the run.
type providerReport struct {
	name      string
	endpoint  string
	group     string
	skipped   bool
	detail    string
	edgeCount int
	generates map[string]int
	shapes    []shapeOutcome
}

// shapeOutcome is one shape's comparison on one provider.
type shapeOutcome struct {
	name     string
	expected int
	admitted int
	equal    bool
}

// skip records a provider that was not exercised, with the reason.
func (r *report) skip(name, detail string) {
	r.providers = append(r.providers, &providerReport{name: name, skipped: true, detail: detail})
}

// exercised registers a provider that is about to run.
func (r *report) exercised(name, endpoint, group string) *providerReport {
	out := &providerReport{name: name, endpoint: endpoint, group: group, generates: map[string]int{}}
	r.providers = append(r.providers, out)
	return out
}

// exercisedCount reports how many providers actually ran.
func (r *report) exercisedCount() int {
	count := 0
	for _, provider := range r.providers {
		if !provider.skipped {
			count++
		}
	}
	return count
}

// record stores one shape's outcome.
func (p *providerReport) record(name string, expected, admitted int, equal bool) {
	p.shapes = append(p.shapes, shapeOutcome{name: name, expected: expected, admitted: admitted, equal: equal})
}

// render produces the human-readable report.
func (r *report) render() string {
	var b strings.Builder
	b.WriteString("graph memory temporal lane run\n")
	_, _ = fmt.Fprintf(&b, "group: %s\n", r.groupID)
	_, _ = fmt.Fprintf(&b, "gate required: %t\n", r.gateRequired)
	_, _ = fmt.Fprintf(&b, "recipe pin: %s\n", r.recipePin)
	_, _ = fmt.Fprintf(&b, "fixtures: %s\n", strings.Join(r.fixtures, ", "))
	_, _ = fmt.Fprintf(&b, "providers exercised: %d\n", r.exercisedCount())
	if r.exercisedCount() == 0 {
		b.WriteString("notice: zero providers exercised; every provider was skipped because no endpoint was configured, so this run verified nothing\n")
	}
	for _, provider := range r.providers {
		if provider.skipped {
			_, _ = fmt.Fprintf(&b, "\nprovider %s: SKIPPED (%s)\n", provider.name, provider.detail)
			continue
		}
		_, _ = fmt.Fprintf(&b, "\nprovider %s: EXERCISED (endpoint %s, group %s)\n", provider.name, provider.endpoint, provider.group)
		_, _ = fmt.Fprintf(&b, "  stored facts: %d\n", provider.edgeCount)
		_, _ = fmt.Fprintf(&b, "  generate calls: %s\n", renderCallCounts(provider.generates))
		for _, shape := range provider.shapes {
			verdict := "PASS"
			if !shape.equal {
				verdict = "FAIL"
			}
			_, _ = fmt.Fprintf(&b, "  shape %-34s %s (expected %d, admitted %d)\n",
				shape.name, verdict, shape.expected, shape.admitted)
		}
	}
	return b.String()
}

// renderCallCounts renders the scripted generation call tally in name order,
// which is the evidence that the script covered everything the corpus
// triggered.
func renderCallCounts(counts map[string]int) string {
	if len(counts) == 0 {
		return "none"
	}
	names := slices.Sorted(maps.Keys(counts))
	parts := make([]string, len(names))
	for i, name := range names {
		parts[i] = fmt.Sprintf("%s x%d", name, counts[name])
	}
	return strings.Join(parts, ", ")
}

// write stores the report under dir and returns the path it wrote.
func (r *report) write(dir string) (string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", fmt.Errorf("creating the report directory %q failed: %w", dir, err)
	}
	path := filepath.Join(dir, fmt.Sprintf("temporal-lane-%s.txt", time.Now().UTC().Format("20060102T150405Z")))
	if err := os.WriteFile(path, []byte(r.render()), 0o644); err != nil {
		return "", fmt.Errorf("writing the run report to %q failed: %w", path, err)
	}
	return path, nil
}
