// TASK-002 offline tests: override set, needle capture, provenance redaction,
// and the read-only proof. Everything runs against the synthetic
// testdata/config-fixture.yaml copied into a per-test temporary directory;
// the deployed agent file is never read. No container, credentials, model,
// or network.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
)

// copyFixtureConfig copies the tracked fixture into a private temporary
// directory and returns the copy's path, so no test ever fingerprints or
// mutates the tracked file.
func copyFixtureConfig(t *testing.T) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "config-fixture.yaml"))
	if err != nil {
		t.Fatalf("read the tracked configuration fixture: %v", err)
	}
	path := filepath.Join(t.TempDir(), "config-fixture.yaml")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("copy the configuration fixture into the test directory: %v", err)
	}
	return path
}

// loadFixtureConfig loads a private copy of the fixture through the
// production loader.
func loadFixtureConfig(t *testing.T) (*config.Config, string) {
	t.Helper()
	path := copyFixtureConfig(t)
	cfg, err := loadConfigFile(path)
	if err != nil {
		t.Fatalf("load the fixture configuration through the production loader: %v", err)
	}
	return cfg, path
}

// flattenConfig renders every exported leaf of a Config into a dotted-path
// map so two snapshots can be diffed field by field. Unexported fields are
// skipped; slices and maps are formatted whole, which is deterministic for
// the before/after comparison on one unmutated-except-overrides object.
func flattenConfig(prefix string, v reflect.Value, out map[string]string) {
	switch v.Kind() {
	case reflect.Pointer:
		if v.IsNil() {
			out[prefix] = "<nil>"
			return
		}
		flattenConfig(prefix, v.Elem(), out)
	case reflect.Struct:
		t := v.Type()
		for i := range t.NumField() {
			if t.Field(i).PkgPath != "" { // unexported
				continue
			}
			path := t.Field(i).Name
			if prefix != "" {
				path = fmt.Sprintf("%s.%s", prefix, t.Field(i).Name)
			}
			flattenConfig(path, v.Field(i), out)
		}
	default:
		out[prefix] = fmt.Sprintf("%v", v.Interface())
	}
}

func TestApplyOverridesChangesExactlyDeclaredFields(t *testing.T) {
	cfg, _ := loadFixtureConfig(t)
	if cfg.GraphMemory.Bolt.URI == defaultBoltURI {
		t.Fatalf("the fixture bolt.uri equals defaultBoltURI %q, so override row 1 would be a no-op; fix the fixture to use a different deployed URI", defaultBoltURI)
	}
	before := map[string]string{}
	flattenConfig("", reflect.ValueOf(cfg), before)
	applyOverrides(cfg, defaultBoltURI)
	after := map[string]string{}
	flattenConfig("", reflect.ValueOf(cfg), after)

	changed := make([]string, 0, 8)
	for k, v := range after {
		if before[k] != v {
			changed = append(changed, k)
		}
	}
	want := []string{
		"GraphMemory.Bolt.URI", "GraphMemory.Bolt.Username", "GraphMemory.Bolt.Password",
		"DBPath", "GraphMemory.Journal.RetryBase", "GraphMemory.Journal.RetryCap",
		"GraphMemory.Journal.MaxAttempts", "GraphMemory.Journal.JobTimeout",
	}
	slices.Sort(changed)
	slices.Sort(want)
	if !slices.Equal(changed, want) {
		t.Errorf("the changed field set %v does not equal the eight declared rows %v", changed, want)
	}
	if len(changed) != 8 {
		t.Errorf("the changed field count is %d, want exactly 8", len(changed))
	}
}

func TestApplyOverridesClearsBothBoltCredentials(t *testing.T) {
	cfg, _ := loadFixtureConfig(t)
	applyOverrides(cfg, defaultBoltURI)
	if cfg.GraphMemory.Bolt.Username != "" || cfg.GraphMemory.Bolt.Password != "" {
		t.Errorf("both bolt credentials must be empty after the override, got username set %v and password set %v",
			cfg.GraphMemory.Bolt.Username != "", cfg.GraphMemory.Bolt.Password != "")
	}
}

func TestApplyOverridesPreservesDrainGraceAndConcurrency(t *testing.T) {
	cfg, _ := loadFixtureConfig(t)
	applyOverrides(cfg, defaultBoltURI)
	j := cfg.GraphMemory.Journal
	preserved := []struct {
		field string
		got   any
		want  any
	}{
		{"GraphMemory.Journal.DrainGrace", j.DrainGrace, "30s"},
		{"GraphMemory.Journal.WorkerConcurrency", j.WorkerConcurrency, 4},
		{"GraphMemory.Journal.PerChatLimit", j.PerChatLimit, 128},
		{"GraphMemory.Journal.GlobalLimit", j.GlobalLimit, 4096},
		{"GraphMemory.Journal.MaxEntryBytes", j.MaxEntryBytes, 64 * 1024},
	}
	for _, p := range preserved {
		if p.got != p.want {
			t.Errorf("%s was changed to %v, want the deployed value %v preserved", p.field, p.got, p.want)
		}
	}
}

func TestApplyOverridesBoltURIFromOption(t *testing.T) {
	cfg, _ := loadFixtureConfig(t)
	custom := "bolt://127.0.0.1:19999"
	records := applyOverrides(cfg, custom)
	if cfg.GraphMemory.Bolt.URI != custom {
		t.Errorf("bolt URI is %q after the override, want the option value %q", cfg.GraphMemory.Bolt.URI, custom)
	}
	row := records[0]
	if row.Field != "graph_memory.bolt.uri" {
		t.Fatalf("the first override row is %q, want graph_memory.bolt.uri", row.Field)
	}
	if row.Deployed != "bolt://127.0.0.1:17687" {
		t.Errorf("row 1 deployed value is %q, want the fixture URI bolt://127.0.0.1:17687", row.Deployed)
	}
	if row.Effective != custom {
		t.Errorf("row 1 effective value is %q, want the option value %q", row.Effective, custom)
	}
}

func TestCaptureSecretsPreOverrideNeedleSet(t *testing.T) {
	cfg, _ := loadFixtureConfig(t)
	s := captureSecrets(cfg)
	want := []secretNeedle{
		{Label: "bot-token", Value: "fixture-bot-token-0000000000"},
		{Label: "model-key", Value: "fixture-model-key-1111111111"},
		{Label: "bolt-password", Value: "fixture-bolt-password-4444444444"},
		{Label: "embedder-key", Value: "fixture-embedder-key-2222222222"},
		{Label: "reranker-key", Value: "fixture-reranker-key-3333333333"},
		{Label: "openai-api-key", Value: "fixture-openai-key-6666666666"},
		{Label: "falkor-password", Value: "fixture-falkor-password-5555555555"},
	}
	got := s.Needles()
	if len(got) != len(want) {
		t.Fatalf("the fixture yields %d needles, want %d", len(got), len(want))
	}
	for _, w := range want {
		if !slices.Contains(got, w) {
			t.Errorf("needle pair %q is missing from the captured set", w.Label)
		}
	}
	applyOverrides(cfg, defaultBoltURI)
	if cfg.GraphMemory.Bolt.Password != "" {
		t.Errorf("the override must empty the bolt password in the configuration")
	}
	held := slices.Contains(got, secretNeedle{Label: "bolt-password", Value: "fixture-bolt-password-4444444444"})
	if !held {
		t.Errorf("the pre-override bolt password must survive the override inside the needle set")
	}
}

func TestCaptureSecretsLabelsCoverSevenClasses(t *testing.T) {
	cfg, _ := loadFixtureConfig(t)
	s := captureSecrets(cfg)
	wantLabels := []string{
		"bot-token", "model-key", "bolt-password", "embedder-key",
		"reranker-key", "openai-api-key", "falkor-password",
	}
	labels := make([]string, 0, len(wantLabels))
	for _, n := range s.Needles() {
		if n.Value == "" {
			t.Errorf("needle %q carries an empty Value; empty needles are skipped and must never be captured", n.Label)
		}
		if !slices.Contains(labels, n.Label) {
			labels = append(labels, n.Label)
		}
	}
	slices.Sort(labels)
	slices.Sort(wantLabels)
	if !slices.Equal(labels, wantLabels) {
		t.Errorf("the distinct label set %v does not equal the seven frozen class names %v", labels, wantLabels)
	}

	first := s.Needles()
	if len(first) == 0 {
		t.Fatalf("the fixture must yield at least one needle")
	}
	first[0] = secretNeedle{Label: "mutated", Value: "mutated"}
	if s.Needles()[0].Label == "mutated" {
		t.Errorf("Needles() must return a copy; mutating the returned slice changed the holder")
	}
}

func TestCaptureSecretsSkipsEmptyAndDeduplicates(t *testing.T) {
	cfg := &config.Config{}
	// Empty values in every skipped class; one key shared by two model
	// entries, and the same key under a different label, which must NOT
	// deduplicate because the pair (Label, Value) differs.
	cfg.Models = []config.ModelConfig{
		{Name: "a", APIKey: "shared-key"},
		{Name: "b", APIKey: "shared-key"},
		{Name: "c", APIKey: ""},
	}
	cfg.Embedders = []config.EmbedderConfig{{Name: "e", APIKey: "shared-key"}}
	s := captureSecrets(cfg)

	counts := map[string]int{}
	for _, n := range s.Needles() {
		counts[n.Label]++
	}
	if counts["model-key"] != 1 {
		t.Errorf("two model entries sharing one key must deduplicate to a single model-key needle, got %d", counts["model-key"])
	}
	if counts["embedder-key"] != 1 {
		t.Errorf("want one embedder-key needle, got %d", counts["embedder-key"])
	}
	if counts["bot-token"] != 0 {
		t.Errorf("an empty bot token must be skipped, got %d bot-token needles", counts["bot-token"])
	}
	if counts["bolt-password"] != 0 {
		t.Errorf("an empty bolt password must be skipped, got %d bolt-password needles", counts["bolt-password"])
	}
	if total := len(s.Needles()); total != 2 {
		t.Errorf("want exactly the model-key and embedder-key needles, got %d", total)
	}
}

func TestProvenanceNeverContainsANeedle(t *testing.T) {
	cfg, _ := loadFixtureConfig(t)
	s := captureSecrets(cfg)
	records := applyOverrides(cfg, defaultBoltURI)
	prov := buildConfigProvenance(cfg, records, "fingerprint-placeholder")

	blob, err := json.Marshal(prov)
	if err != nil {
		t.Fatalf("marshal configProvenance: %v", err)
	}
	for _, n := range s.Needles() {
		if strings.Contains(fmt.Sprintf("%v", prov), n.Value) {
			t.Errorf("the %q needle value leaked into the fmt rendering of configProvenance", n.Label)
		}
		if strings.Contains(string(blob), n.Value) {
			t.Errorf("the %q needle value leaked into the JSON rendering of configProvenance", n.Label)
		}
	}
}

func TestOverrideRecordRedactsSecretRows(t *testing.T) {
	cfg, _ := loadFixtureConfig(t)
	needles := captureSecrets(cfg)
	records := applyOverrides(cfg, defaultBoltURI)

	if len(records) != 8 {
		t.Fatalf("the override list holds %d rows, want exactly 8", len(records))
	}
	if records[1].Field != "graph_memory.bolt.username" || records[2].Field != "graph_memory.bolt.password" {
		t.Fatalf("rows 2 and 3 are %q and %q, want the bolt username and password rows in table order", records[1].Field, records[2].Field)
	}
	for _, i := range []int{1, 2} {
		if records[i].Deployed != "<set>" {
			t.Errorf("row %s deployed value is %q, want the presence marker <set>", records[i].Field, records[i].Deployed)
		}
		if records[i].Effective != "<empty>" {
			t.Errorf("row %s effective value is %q, want the presence marker <empty>", records[i].Field, records[i].Effective)
		}
	}
	for _, rec := range records {
		for _, n := range needles.Needles() {
			if strings.Contains(rec.Deployed, n.Value) || strings.Contains(rec.Effective, n.Value) {
				t.Errorf("override row %s leaks the %q needle value", rec.Field, n.Label)
			}
		}
	}
}

func TestLoadConfigFileMissingPathAborts(t *testing.T) {
	absent := filepath.Join(t.TempDir(), "absent.yaml")
	_, err := loadConfigFile(absent)
	if err == nil {
		t.Fatalf("a missing configuration file must abort the load")
	}
	if !strings.Contains(err.Error(), absent) {
		t.Errorf("the abort error must name the missing path %q, got %q", absent, err.Error())
	}
}

func TestLoadConfigFileRejectsInvalidConfig(t *testing.T) {
	path := filepath.Join(t.TempDir(), "invalid.yaml")
	// The token is the first validation check; everything else inherits the
	// valid viper defaults, so this file isolates one validation failure.
	body := "tg_token: \"\"\n"
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatalf("write the invalid configuration: %v", err)
	}
	if _, err := loadConfigFile(path); err == nil {
		t.Fatalf("an invalid configuration must abort the load even though InitConfig returns a non-nil cfg on validation failure")
	}
}

// TestLoadAndOverrideConfigNeedleOrderAndPointerIdentity pins the two hook
// invariants the rest of the suite cannot see: the needle capture must run
// BEFORE applyOverrides (row 3 empties the bolt password, and empty values
// are skipped, so a post-override capture silently degrades the SEC-1 scan
// to six classes while every other test stays green), and r.cfg must be the
// same pointer InitConfig installed as the global singleton (SetConfig at
// pkg/config/config.go:507), so in-place overrides reach every config-derived
// consumer. A copy would desynchronize the singleton.
func TestLoadAndOverrideConfigNeedleOrderAndPointerIdentity(t *testing.T) {
	path := copyFixtureConfig(t)
	r := &run{opts: options{ConfigPath: path, BoltURI: defaultBoltURI}}
	if err := loadAndOverrideConfig(context.TODO(), r); err != nil {
		t.Fatalf("load and override the fixture copy: %v", err)
	}
	want := secretNeedle{Label: "bolt-password", Value: "fixture-bolt-password-4444444444"}
	if !slices.Contains(r.secrets.Needles(), want) {
		t.Errorf("the pre-override bolt-password needle is missing from r.secrets; captureSecrets must run before applyOverrides, or the SEC-1 scan degrades to six classes")
	}
	if r.cfg.GraphMemory.Bolt.Password != "" {
		t.Errorf("the override must have emptied the bolt password inside r.cfg")
	}
	if installed := config.GetConfig(); installed != r.cfg {
		t.Errorf("r.cfg must pointer-equal the installed global configuration; overriding a copy would leave the singleton unaware of the eight rows")
	}
}

func TestConfigFileUnchangedByLoadAndOverride(t *testing.T) {
	path := copyFixtureConfig(t)
	mtime0, hash0, err := configFileFingerprint(path)
	if err != nil {
		t.Fatalf("fingerprint the fixture before loading: %v", err)
	}
	cfg, err := loadConfigFile(path)
	if err != nil {
		t.Fatalf("load the fixture configuration: %v", err)
	}
	applyOverrides(cfg, defaultBoltURI)
	mtime1, hash1, err := configFileFingerprint(path)
	if err != nil {
		t.Fatalf("fingerprint the fixture after the override: %v", err)
	}
	if !mtime0.Equal(mtime1) {
		t.Errorf("the configuration file mtime changed across the load and override: %v -> %v", mtime0, mtime1)
	}
	if hash0 != hash1 {
		t.Errorf("the configuration file content hash changed across the load and override: %.16s -> %.16s", hash0, hash1)
	}
}
