// Assembly and teardown for the verification run. Four regions, in file
// order: the deployed configuration load, the eight in-memory overrides, the
// pre-override secret needle set, and the redacted provenance record
// (TASK-002); dependency construction in production order (TASK-005); the
// scope context and the command's own verification connection (TASK-008);
// and the LIFO teardown sequencer with its whole-database wipe (TASK-006),
// which closes every owned resource, proves the database empty, and leaves
// the borrowed pool and registries alone.
package main

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/embedders"
	"github.com/hornwind/tg-harness/internal/ai/graphwire"
	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/rerankers"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/neo4j/neo4j-go-driver/v5/neo4j"
	"github.com/spf13/cobra"
)

// The eight FR-5 override values that are not option-derived constants.
// Deployed values live in the agent file; these are the effective values a
// verification run forces in memory after validation.
const (
	overrideRetryBase   = "2s"
	overrideRetryCap    = "20s"
	overrideMaxAttempts = 2
	overrideJobTimeout  = "5m"
)

// Presence markers replace credential values in overrideRecord rows. A
// secret's deployed or effective state is reportable; its value never is.
const (
	secretPresent = "<set>"
	secretAbsent  = "<empty>"
)

// SchemaFraming values derived from ModelConfig.JSONSchemaResponseFormat.
const (
	schemaFramingNative = "native-json-schema"
	schemaFramingPrompt = "schema-as-prompt"
)

// overrideRecord is one declared override. Secret-bearing rows record a
// presence marker, never the value.
type overrideRecord struct {
	Field     string // dotted config key, e.g. "graph_memory.bolt.password"
	Deployed  string // pre-override value, or "<set>"/"<empty>" for secrets
	Effective string
}

// secretNeedle is one labeled pre-override secret. Label is the CLASS NAME
// (never a secret value); Value is the secret itself. TASK-017 scans Value
// and reports Label only, which is what makes the record's "needles checked
// (labels + count)" sanitization heading satisfiable (INDEX R5).
type secretNeedle struct {
	Label string
	Value string
}

// secretSet holds the labeled needles. It is never serialized, never printed,
// and never logged, and it has no String() method. The never-print guarantee
// applies to Value; Label is a class name and is safe to report.
type secretSet struct {
	needles []secretNeedle
}

// Needles returns a copy so a caller cannot mutate the holder. No String()
// method exists on secretSet or secretNeedle: a Value must never reach a
// serializer, a logger, or an error string. TASK-017 reports Label only.
func (s secretSet) Needles() []secretNeedle {
	out := make([]secretNeedle, len(s.needles))
	copy(out, s.needles)
	return out
}

type modelProvenance struct {
	Name          string
	ModelID       string
	EndpointHost  string
	Temperature   float32
	ThinkingMode  string
	SchemaFraming string // "native-json-schema" or "schema-as-prompt"
}

type endpointProvenance struct {
	Name       string
	Host       string
	Model      string
	Dimensions int    // embedders only; zero for rerankers
	Protocol   string // rerankers only; empty for embedders
}

type configProvenance struct {
	Overrides               []overrideRecord
	Models                  []modelProvenance
	Embedders               []endpointProvenance
	Rerankers               []endpointProvenance
	TierDefault             string
	TierSmall               string
	EffectiveExtractionMode string
	NodeCap                 int
	FactsCap                int
	ResultBudget            int
	EpisodesDefaultLimit    int
	EpisodesMaxLimit        int
	NodeMinCosine           *float64
	FactsMinCosine          *float64
	RerankerMinScore        *float64
	RerankerName            string
	VectorDimension         int
	ConfigFingerprint       string // SHA-256 of the file bytes, not a secret
}

// loadConfigFile runs the production loader against an explicit path using a
// private cobra command. It never writes the file and never prints its
// content; the loader itself prints only the path it was given. root.Execute
// is NOT called: InitConfig reads the flag set directly.
func loadConfigFile(path string) (*config.Config, error) {
	root := &cobra.Command{
		Use: "graphtools-e2e-config",
		Run: func(*cobra.Command, []string) {},
	}
	// Mandatory: bindFlags rejects a command without the "token" flag.
	config.SetFlags(root)
	if err := root.PersistentFlags().Set("config", path); err != nil {
		return nil, fmt.Errorf("load configuration: could not set the config flag to %q: %v; pass a valid file path and rerun", path, err)
	}
	cfg, err := config.InitConfig(root)
	if err != nil {
		// InitConfig returns a non-nil cfg on validation failure; the error
		// is still an abort, so the partially validated cfg is discarded.
		return nil, fmt.Errorf("load configuration: the production loader rejected %q: %v; fix the configuration file or point --config-path at a valid deployed agent file and rerun", path, err)
	}
	return cfg, nil
}

// applyOverrides mutates cfg in place so the installed global singleton sees
// the same values, and returns one record per declared row. Exactly eight
// rows (FR-5); a ninth row is caught by the exact-changed-set test.
func applyOverrides(cfg *config.Config, boltURI string) []overrideRecord {
	records := make([]overrideRecord, 0, 8)

	records = append(records, overrideRecord{
		Field:     "graph_memory.bolt.uri",
		Deployed:  cfg.GraphMemory.Bolt.URI,
		Effective: boltURI,
	})
	cfg.GraphMemory.Bolt.URI = boltURI

	records = append(records, overrideRecord{
		Field:     "graph_memory.bolt.username",
		Deployed:  secretPresence(cfg.GraphMemory.Bolt.Username),
		Effective: secretAbsent,
	})
	records = append(records, overrideRecord{
		Field:     "graph_memory.bolt.password",
		Deployed:  secretPresence(cfg.GraphMemory.Bolt.Password),
		Effective: secretAbsent,
	})
	// Both bolt credentials clear together: the production validator rejects
	// a password without a username, and the pair invariant must hold if
	// anything re-validates.
	cfg.GraphMemory.Bolt.Username = ""
	cfg.GraphMemory.Bolt.Password = ""

	records = append(records, overrideRecord{
		Field:     "db_path",
		Deployed:  cfg.DBPath,
		Effective: tmpBoltDir,
	})
	cfg.DBPath = tmpBoltDir

	records = append(records, overrideRecord{
		Field:     "graph_memory.journal.retry_base",
		Deployed:  cfg.GraphMemory.Journal.RetryBase,
		Effective: overrideRetryBase,
	})
	cfg.GraphMemory.Journal.RetryBase = overrideRetryBase

	records = append(records, overrideRecord{
		Field:     "graph_memory.journal.retry_cap",
		Deployed:  cfg.GraphMemory.Journal.RetryCap,
		Effective: overrideRetryCap,
	})
	cfg.GraphMemory.Journal.RetryCap = overrideRetryCap

	records = append(records, overrideRecord{
		Field:     "graph_memory.journal.max_attempts",
		Deployed:  strconv.Itoa(cfg.GraphMemory.Journal.MaxAttempts),
		Effective: strconv.Itoa(overrideMaxAttempts),
	})
	cfg.GraphMemory.Journal.MaxAttempts = overrideMaxAttempts

	records = append(records, overrideRecord{
		Field:     "graph_memory.journal.job_timeout",
		Deployed:  cfg.GraphMemory.Journal.JobTimeout,
		Effective: overrideJobTimeout,
	})
	cfg.GraphMemory.Journal.JobTimeout = overrideJobTimeout

	return records
}

// secretPresence reports a credential's presence without its value.
func secretPresence(v string) string {
	if v == "" {
		return secretAbsent
	}
	return secretPresent
}

// captureSecrets snapshots the pre-override deployed secrets as LABELED
// needles, skipping empties and deduplicating on (Label, Value). It never
// prints or logs a Value. Labels are the seven frozen class names (E18).
func captureSecrets(cfg *config.Config) secretSet {
	var needles []secretNeedle
	add := func(label, value string) {
		if value == "" {
			// An empty needle would match every artifact in the scan.
			return
		}
		for _, n := range needles {
			if n.Label == label && n.Value == value {
				return
			}
		}
		needles = append(needles, secretNeedle{Label: label, Value: value})
	}
	add("bot-token", cfg.TgToken)
	for i := range cfg.Models {
		add("model-key", cfg.Models[i].APIKey)
	}
	add("bolt-password", cfg.GraphMemory.Bolt.Password)
	for i := range cfg.Embedders {
		add("embedder-key", cfg.Embedders[i].APIKey)
	}
	for i := range cfg.Rerankers {
		add("reranker-key", cfg.Rerankers[i].APIKey)
	}
	add("openai-api-key", cfg.OpenAIAPIKey)
	add("falkor-password", cfg.GraphMemory.Password)
	return secretSet{needles: needles}
}

// configFileFingerprint returns the modification time and the SHA-256 hex of
// the file bytes. It opens the file read-only and never logs the content.
func configFileFingerprint(path string) (time.Time, string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return time.Time{}, "", fmt.Errorf("fingerprint configuration file: could not stat %q: %v; check that the path exists and is readable, and rerun", path, err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return time.Time{}, "", fmt.Errorf("fingerprint configuration file: could not read %q: %v; check the file permissions and rerun", path, err)
	}
	sum := sha256.Sum256(data)
	return info.ModTime(), hex.EncodeToString(sum[:]), nil
}

func buildConfigProvenance(cfg *config.Config, records []overrideRecord, fingerprint string) configProvenance {
	prov := configProvenance{
		Overrides:               records,
		TierDefault:             cfg.GraphMemory.LLMBackends.Default,
		TierSmall:               cfg.GraphMemory.LLMBackends.Small,
		EffectiveExtractionMode: cfg.GraphMemory.ResolvedSingleEpisodeExtraction(),
		NodeCap:                 cfg.GraphMemory.Search.NodeCap,
		FactsCap:                cfg.GraphMemory.Search.FactsCap,
		ResultBudget:            cfg.GraphMemory.Search.ResultBudgetBytes,
		EpisodesDefaultLimit:    cfg.GraphMemory.Search.EpisodesDefaultLimit,
		EpisodesMaxLimit:        cfg.GraphMemory.Search.EpisodesMaxLimit,
		NodeMinCosine:           cfg.GraphMemory.Search.NodeMinCosineScore,
		FactsMinCosine:          cfg.GraphMemory.Search.FactsMinCosineScore,
		RerankerMinScore:        cfg.GraphMemory.Search.RerankerMinScore,
		RerankerName:            cfg.GraphMemory.RerankerName,
		VectorDimension:         cfg.GraphMemory.VectorDimension,
		ConfigFingerprint:       fingerprint,
	}
	for i := range cfg.Models {
		framing := schemaFramingPrompt
		if cfg.Models[i].JSONSchemaResponseFormat {
			framing = schemaFramingNative
		}
		prov.Models = append(prov.Models, modelProvenance{
			Name:          cfg.Models[i].Name,
			ModelID:       cfg.Models[i].Model,
			EndpointHost:  endpointHost(cfg.Models[i].URL),
			Temperature:   cfg.Models[i].Temperature,
			ThinkingMode:  cfg.Models[i].ThinkingMode,
			SchemaFraming: framing,
		})
	}
	for i := range cfg.Embedders {
		prov.Embedders = append(prov.Embedders, endpointProvenance{
			Name:       cfg.Embedders[i].Name,
			Host:       endpointHost(cfg.Embedders[i].BaseURL),
			Model:      cfg.Embedders[i].Model,
			Dimensions: cfg.Embedders[i].Dimensions,
		})
	}
	for i := range cfg.Rerankers {
		prov.Rerankers = append(prov.Rerankers, endpointProvenance{
			Name:     cfg.Rerankers[i].Name,
			Host:     endpointHost(cfg.Rerankers[i].BaseURL),
			Model:    cfg.Rerankers[i].Model,
			Protocol: cfg.Rerankers[i].Protocol,
		})
	}
	return prov
}

// endpointHost reduces a base URL to its host so provenance never records a
// full URL that could carry userinfo or query credentials. An unparseable
// URL yields an empty host, which the record shows as drift.
func endpointHost(rawURL string) string {
	u, err := url.Parse(rawURL)
	if err != nil {
		return ""
	}
	return u.Host
}

// ---------------------------------------------------------------------------
// Stack construction (TASK-005). The block below reproduces the production
// graph-memory composition root from exported APIs alone, in production
// order, with recording transports injected at the two HTTP seams. The
// config block above is unchanged; TASK-008's scope context and verification
// connection follow this block, TASK-006's teardown sequencer follows those,
// and assembleStack installs its teardown closure at Step 13.
// ---------------------------------------------------------------------------

// journalFileName is the database file opened inside the overridden dbPath.
// Production joins the configured directory and its database file name the
// same way; the journal gets its own file, never the router's data.db.
const journalFileName = "journal.db"

// journalCtxBucket mirrors the production context bucket name passed to the
// repository opener. Chat buckets are created elsewhere from the exact
// decimal chat ID, never with a prefix.
const journalCtxBucket = "contexts"

// defaultModelRequestTimeout reproduces the unexported production default
// for model entries declaring no request_timeout of their own.
const defaultModelRequestTimeout = 15 * time.Minute

// tierProvenance carries the EFFECTIVE per-tier model behavior read back
// from the registry after registration, so a drift between the deployed
// entry and what the run actually used is visible in the evidence record.
type tierProvenance struct {
	Tier         string  // "default" or "small"
	BackendName  string  // the configured tier value, equal to a model entry name
	Model        string  // the wire model id
	Temperature  float32 // effective, post-registration
	ThinkingMode string  // effective, post-normalization
	JSONSchema   bool    // true = native schema payload, false = schema-as-prompt
}

// scoreRow is one captured pre-fusion channel measurement.
type scoreRow struct {
	Tool            string
	Group           string
	Method          string // the string form, taken at record time
	Count           int
	Min             float64
	Max             float64
	CosineConverted bool
	HasThreshold    bool
	Candidates      []candidateRow
}

// candidateRow is one captured per-candidate measurement carried by a
// score row. It holds identities, scores, and the admission verdict only.
type candidateRow struct {
	Method    string // the string form, taken at record time
	UUID      string
	Score     float64
	CosineRaw float64
	Admitted  bool
}

// scoreCapture collects score observations for the evidence record. It
// REPLACES the production log observer; it never logs and never compares a
// score against a threshold. A mutex is required: one search may fan its
// scopes out concurrently.
type scoreCapture struct {
	mu   sync.Mutex
	rows []scoreRow
}

func (c *scoreCapture) record(tool, group string, obs search.ScoreObservation) {
	c.mu.Lock()
	defer c.mu.Unlock()
	row := scoreRow{
		Tool:            tool,
		Group:           group,
		Method:          obs.Method.String(),
		Count:           obs.Count,
		Min:             obs.Min,
		Max:             obs.Max,
		CosineConverted: obs.CosineConverted,
		HasThreshold:    obs.HasThreshold,
	}
	for _, candidate := range obs.Candidates {
		row.Candidates = append(row.Candidates, candidateRow{
			Method:    candidate.Method.String(),
			UUID:      candidate.UUID,
			Score:     candidate.Score,
			CosineRaw: candidate.CosineRaw,
			Admitted:  candidate.Admitted,
		})
	}
	c.rows = append(c.rows, row)
}

// snapshot returns a deep copy, so a later search cannot mutate the record
// a consumer already took.
func (c *scoreCapture) snapshot() []scoreRow {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]scoreRow, len(c.rows))
	for i, row := range c.rows {
		row.Candidates = slices.Clone(row.Candidates)
		out[i] = row
	}
	return out
}

// toolSet collects registered tools by name AND in registration order. A
// map alone cannot verify order, so the ordered slice is the observable
// for the nine-tool registration-order pin.
type toolSet struct {
	byName map[string]graphtools.Tool
	order  []string
}

func (s *toolSet) register(t graphtools.Tool) error {
	name := t.Name()
	if _, exists := s.byName[name]; exists {
		return fmt.Errorf("tool %q is already registered; graph-tool names must be unique, remove the duplicate registration and rerun", name)
	}
	if s.byName == nil {
		s.byName = make(map[string]graphtools.Tool)
	}
	s.byName[name] = t
	s.order = append(s.order, name)
	return nil
}

// stack is the assembled verification stack. The verification-connection
// fields at the end are TASK-008's; the scope context itself is stateless
// and never lands on the stack.
type stack struct {
	service        *memory.Service
	shaper         *memory.SearchShaper
	engine         *graphmemory.GraphMemory // owned by the service; never closed separately
	repo           *bboltstor.Repository    // owned by this command; teardown closes it last
	tools          *toolSet
	scores         *scoreCapture
	target         graphwire.StorageTarget
	tiers          []tierProvenance
	journalAbsPath string
	rerankerEntry  *rerankers.Entry // nil when no reranker resolved
	durations      journalDurations
	// teardown runs the LIFO close sequence installed by installTeardown.
	// Every step runs even when an earlier one fails; the returned slice
	// carries one named error per failed step.
	teardown func(ctx context.Context) []error

	// teardownSequence is the close-sequence observable: the step names in
	// execution order, written by the teardown closure and read by the
	// evidence writer. A step is recorded BEFORE it runs, so a failing or
	// hanging step is still attributable to its position.
	teardownSequence []string

	// verifyDriver is the command's own assertion-and-wipe connection, held
	// as the interface VALUE, never a pointer to it. It is opened READ-WRITE
	// because it performs the teardown wipe. TASK-007's preflight opens it
	// and assigns both fields below before any scenario runs; TASK-006's
	// teardown reads them. assembleStack does not open it, because preflight
	// must check emptiness BEFORE assembly writes anything.
	verifyDriver   neo4j.DriverWithContext
	verifyDatabase string // resolved database name every verification session targets

	// keepData preserves the graph data and indexes for post-test inspection.
	// Set from the run options after assembly; teardown then skips the wipe
	// and the post-wipe emptiness assertion together. Every close still runs.
	keepData bool
}

// journalDurations reproduces the unexported production journal timing
// values; the field names keep their config roles.
type journalDurations struct {
	retryBase  time.Duration
	retryCap   time.Duration
	jobTimeout time.Duration
	drainGrace time.Duration
}

// parseJournalDurations parses the four journal duration strings. The
// production parser is unexported, so this is the second reproduced helper
// (the config loader in the block above is the first). A validated enabled
// configuration always parses; a failure is a construction error naming
// the field, the value, and the remedy.
func parseJournalDurations(j config.GraphMemoryJournalConfig) (journalDurations, error) {
	var d journalDurations
	for _, slot := range []struct {
		field string
		value string
		out   *time.Duration
	}{
		{"journal.retry_base", j.RetryBase, &d.retryBase},
		{"journal.retry_cap", j.RetryCap, &d.retryCap},
		{"journal.job_timeout", j.JobTimeout, &d.jobTimeout},
		{"journal.drain_grace", j.DrainGrace, &d.drainGrace},
	} {
		parsed, err := time.ParseDuration(slot.value)
		if err != nil {
			return journalDurations{}, fmt.Errorf(
				"graph_memory.%s %q is not a valid duration; fix the journal configuration or disable graph_memory.enabled",
				slot.field, slot.value)
		}
		*slot.out = parsed
	}
	return d, nil
}

// modelRequestTimeout reproduces the production fallback: an empty or
// invalid request_timeout selects the fifteen-minute default.
func modelRequestTimeout(s string) time.Duration {
	if s == "" {
		return defaultModelRequestTimeout
	}
	if d, err := time.ParseDuration(s); err == nil {
		return d
	}
	return defaultModelRequestTimeout
}

// resolveRecordingReranker reproduces the production router's reranker
// resolution and then builds a RECORDING client for the resolved entry:
// the registry's own client has no injected transport, so traffic capture
// needs a second client whose only delta is the HTTP transport. The
// resolved entry is returned so provenance can name the endpoint host,
// model, and protocol without a key.
func resolveRecordingReranker(
	g *config.GraphMemoryConfig,
	reg *rerankers.Registry,
	transport http.RoundTripper,
	log *logging.Logger,
) (crossencoder.CrossEncoder, *rerankers.Entry, error) {
	if g.RerankerName == "" {
		if g.Search.RerankerMinScore != nil {
			log.WithFloat64("reranker_min_score", *g.Search.RerankerMinScore).
				Warn("graph_memory.search.reranker_min_score is set but graph_memory.reranker_name is empty; the floor is ignored")
		}
		return nil, nil, nil
	}
	registered, err := reg.Get(g.RerankerName)
	if err != nil {
		// A missing reference is a hard construction error, never a
		// warning: downgrading it would silently disable the cross-encoder
		// recipe and turn every cross-language rescue verdict into
		// "not applicable" while the run still passed.
		return nil, nil, fmt.Errorf(
			"graph memory reranker resolution failed: graph_memory.reranker_name %q is unresolvable: %w; fix the rerankers section or the graph_memory.reranker_name reference and rerun",
			g.RerankerName, err)
	}
	entry := registered.Entry
	client, err := crossencoder.New(crossencoder.Config{
		BaseURL:  entry.BaseURL,
		APIKey:   entry.APIKey,
		Model:    entry.Model,
		Protocol: entry.Protocol,
		Timeout:  entry.Timeout,
		HTTP:     &http.Client{Transport: transport},
	})
	if err != nil {
		return nil, nil, fmt.Errorf(
			"building the recording reranker client for graph_memory.reranker_name %q failed: %v; check the entry's base URL, model, protocol, and timeout, and rerun",
			g.RerankerName, err)
	}
	log.WithString("reranker", g.RerankerName).
		WithString("protocol", cmp.Or(entry.Protocol, config.RerankerProtocolTEI)).
		Info("graph memory cross-encoder reranker enabled (recording client)")
	return client, &entry, nil
}

// findModelEntry returns the models[] entry whose Name equals name.
func findModelEntry(cfg *config.Config, name string) (config.ModelConfig, bool) {
	for i := range cfg.Models {
		if cfg.Models[i].Name == name {
			return cfg.Models[i], true
		}
	}
	return config.ModelConfig{}, false
}

// registerRecordingBackends builds one chat client per DISTINCT model entry
// the two graphmemory tiers reference and registers it under the entry's
// own name with the entry's FULL ModelConfig, so temperature, thinking
// mode, and the schema flag cross to the registry unchanged. It never
// calls the full registry filler: that also scans the skill and agent
// loaders and starts a health checker, none of which belong in a
// verification run. A tier naming no models[] entry is a construction
// error; the filler's first-model fallback is deliberately not reproduced.
func registerRecordingBackends(
	cfg *config.Config,
	g *config.GraphMemoryConfig,
	transport http.RoundTripper,
) ([]tierProvenance, error) {
	registry := core.GetBackendRegistry()
	tiers := []struct{ field, backend string }{
		{"default", g.LLMBackends.Default},
		{"small", g.LLMBackends.Small},
	}

	entries := make(map[string]config.ModelConfig, len(tiers))
	for _, tier := range tiers {
		if _, resolved := entries[tier.backend]; resolved {
			continue
		}
		entry, ok := findModelEntry(cfg, tier.backend)
		if !ok {
			return nil, fmt.Errorf(
				"graph_memory.llm_backends.%s %q does not name a configured models[] entry; set the tier to a configured model name and rerun",
				tier.field, tier.backend)
		}
		entries[tier.backend] = entry
	}

	seen := make(map[string]bool, len(tiers))
	for _, tier := range tiers {
		if seen[tier.backend] {
			continue
		}
		seen[tier.backend] = true
		entry := entries[tier.backend]
		client, err := openai.New(
			openai.WithModel(entry.Model),
			openai.WithBaseURL(entry.URL),
			openai.WithToken(entry.APIKey),
			openai.WithHTTPClient(&http.Client{
				Timeout:   modelRequestTimeout(entry.RequestTimeout),
				Transport: transport,
			}),
		)
		if err != nil {
			return nil, fmt.Errorf(
				"building the recording chat client for model entry %q failed: %v; check the entry's url, model, and api_key, and rerun",
				entry.Name, err)
		}
		// The entry crosses UNCHANGED: a reconstructed subset would lose
		// temperature, thinking mode, or the schema flag and silently
		// change every prompt the run sends.
		if err := registry.RegisterBackend(entry.Name, entry, true, entry.Purpose, client); err != nil {
			return nil, fmt.Errorf(
				"registering the recording backend for model entry %q failed: %v; resolve the registry conflict and rerun",
				entry.Name, err)
		}
	}

	// One provenance row per TIER, with the effective values read back
	// through the registry getters: the registered struct is private, and
	// the raw config alone cannot show the normalized thinking mode.
	provenance := make([]tierProvenance, 0, len(tiers))
	for _, tier := range tiers {
		b, err := registry.GetBackend(tier.backend)
		if err != nil {
			return nil, fmt.Errorf(
				"reading graph_memory.llm_backends.%s %q back from the backend registry failed: %v; the registration step above must have failed, check its error",
				tier.field, tier.backend, err)
		}
		provenance = append(provenance, tierProvenance{
			Tier:         tier.field,
			BackendName:  tier.backend,
			Model:        entries[tier.backend].Model,
			Temperature:  b.GetTemperature(),
			ThinkingMode: string(b.GetThinkingMode()),
			JSONSchema:   b.SupportsJSONSchemaResponseFormat(),
		})
	}
	return provenance, nil
}

// openJournalRepository creates the overridden db_path directory, opens the
// journal repository at journal.db inside it, and verifies the resolved
// location. It returns the repository and the verified ABSOLUTE path for
// provenance; a location mismatch is a construction error, never silent
// drift.
func openJournalRepository(cfg *config.Config) (*bboltstor.Repository, string, error) {
	if err := os.MkdirAll(cfg.DBPath, 0o755); err != nil {
		return nil, "", fmt.Errorf(
			"creating the journal database directory %q failed: %v; check the permissions under the db_path override and rerun",
			cfg.DBPath, err)
	}
	expected := filepath.Join(cfg.DBPath, journalFileName)
	repo, err := bboltstor.OpenOrCreateRepository(expected, journalCtxBucket)
	if err != nil {
		return nil, "", fmt.Errorf(
			"opening the journal repository at %q failed: %v; check that the path is writable and no other process holds the file, and rerun",
			expected, err)
	}
	if _, err := os.Stat(expected); err != nil {
		repo.Close()
		return nil, "", fmt.Errorf(
			"verifying the journal repository location failed: the opened file %q cannot be stated: %v; check the path and rerun",
			expected, err)
	}
	abs, err := filepath.Abs(expected)
	if err != nil {
		repo.Close()
		return nil, "", fmt.Errorf(
			"resolving the absolute journal repository path for %q failed: %v; check the working directory and rerun",
			expected, err)
	}
	joined, err := filepath.EvalSymlinks(expected)
	if err != nil {
		repo.Close()
		return nil, "", fmt.Errorf(
			"resolving symlinks on the journal repository path %q failed: %v; check the path and rerun",
			expected, err)
	}
	// EvalSymlinks returns a relative input relatively, and the dbPath
	// override may itself be relative, so make the resolved form absolute
	// before comparing it against the absolute side.
	joinedAbs, err := filepath.Abs(joined)
	if err != nil {
		repo.Close()
		return nil, "", fmt.Errorf(
			"resolving the absolute journal repository path for the symlink-resolved journal location %q failed: %v; check the working directory and rerun",
			joined, err)
	}
	// The working directory may itself be reached through a symlink, and
	// filepath.Abs preserves that logical prefix, so resolve the absolute
	// joined form as well. Both sides are then physical absolute paths.
	joinedResolved, err := filepath.EvalSymlinks(joinedAbs)
	if err != nil {
		repo.Close()
		return nil, "", fmt.Errorf(
			"resolving symlinks on the absolute journal repository path %q failed: %v; check the path and rerun",
			joinedAbs, err)
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		repo.Close()
		return nil, "", fmt.Errorf(
			"resolving symlinks on the absolute journal repository path %q failed: %v; check the path and rerun",
			abs, err)
	}
	if joinedResolved != resolved {
		repo.Close()
		return nil, "", fmt.Errorf(
			"the journal repository opened at %q resolves to %q, not %q; the journal must live at the joined path under the overridden dbPath, check for symlink interference and rerun",
			expected, joinedResolved, resolved)
	}
	return repo, abs, nil
}

// assembleStack reproduces the production composition root in production
// order. cfg is the EFFECTIVE (post-override) configuration whose pointer
// the loader installed; the transports are the recording transports, one
// for the chat seam and one for the reranker seam. Configuration must
// already be loaded and installed before this call: the pool accessor
// derives its options from it.
//
// OWNERSHIP, for the teardown: the service owns the graph engine
// (service Close closes it, so nothing here closes the engine separately
// once the service exists), this command owns the journal repository
// (closed last, after the service), and the agent pool, the backend
// registry, and both endpoint registries are borrowed and never closed.
func assembleStack(
	ctx context.Context,
	cfg *config.Config,
	chatTransport http.RoundTripper,
	rerankTransport http.RoundTripper,
) (*stack, error) {
	g := cfg.GetGraphMemoryConfig()
	componentLog := logging.GetLogger().WithString("component", "graphtools-e2e")

	// Step 1 (spec 1): the pool comes from the shared manager AFTER the
	// configuration load, so its options are config-derived. The explicit
	// initializer is never called: it takes options, wins the same
	// sync.Once, and would discard the deployed agent-pool settings.
	pool := agentpool.GetManager().Pool()

	// Step 2 (spec 12, moved ahead of the service that consumes its
	// values): production parses the journal durations first too.
	durations, err := parseJournalDurations(g.Journal)
	if err != nil {
		return nil, err
	}

	// Step 3 (spec 4): the recording chat backends, registered with each
	// entry's full model config before any wiring runs.
	tiers, err := registerRecordingBackends(cfg, g, chatTransport)
	if err != nil {
		return nil, err
	}

	// Step 4 (spec 2): the embedder registry is the first constructed
	// resource on the wiring path; its error returns with nothing to close.
	embedderReg, err := embedders.InitFromConfig(cfg.Embedders)
	if err != nil {
		return nil, err
	}

	// Step 5 (spec 3): the reranker registry mirrors the embedder one; the
	// resolved recording client (nil when disabled) is injected below.
	rerankerReg, err := rerankers.InitFromConfig(cfg.Rerankers)
	if err != nil {
		return nil, err
	}
	reranker, rerankerEntry, err := resolveRecordingReranker(g, rerankerReg, rerankTransport, componentLog)
	if err != nil {
		return nil, err
	}

	// Step 6 (spec 5): the builder closes its own storage backend on
	// internal failure, so a build error never leaks one here.
	gm, target, err := graphwire.BuildGraphMemory(graphwire.ConstructParams{
		Config:    cfg,
		Registry:  core.GetBackendRegistry(),
		Pool:      pool,
		Embedders: embedderReg,
		Reranker:  reranker,
		Logger:    componentLog,
	})
	if err != nil {
		return nil, err
	}

	// Step 7 (spec 6): the engine adapter is the single engine seam.
	enginePort := memory.NewEngineAdapter(gm)

	// Step 8 (spec 7): the journal repository, opened and location-verified
	// at its absolute path under the overridden dbPath.
	repo, journalAbsPath, err := openJournalRepository(cfg)
	if err != nil {
		_ = gm.Close()
		return nil, err
	}

	// Step 9 (spec 8): the service takes the parsed durations. A rejection
	// leaves the engine and the repository as the constructed owned
	// resources; both close before the rejection passes through.
	svc, err := memory.NewService(
		enginePort,
		repo,
		bboltstor.JournalAdmissionLimits{
			PerChatLimit:  g.Journal.PerChatLimit,
			GlobalLimit:   g.Journal.GlobalLimit,
			MaxEntryBytes: g.Journal.MaxEntryBytes,
		},
		memory.SchedulerConfig{
			WorkerConcurrency: g.Journal.WorkerConcurrency,
			RetryBase:         durations.retryBase,
			RetryCap:          durations.retryCap,
			MaxAttempts:       g.Journal.MaxAttempts,
			JobTimeout:        durations.jobTimeout,
		},
		memory.ServiceOptions{
			Repo:         repo,
			EngineCloser: gm,
			DrainGrace:   durations.drainGrace,
			Target: memory.TargetIdentity{
				Provider: target.Provider,
				Endpoint: target.Endpoint,
				Database: target.Database,
				Routing:  target.Routing,
			},
		},
	)
	if err != nil {
		repo.Close()
		_ = gm.Close()
		return nil, err
	}

	// Step 10 (spec 9): the capturing recorder REPLACES the production log
	// observer, so score evidence lands in artifacts instead of stderr. The
	// derived enablement carrier is set here only, and only when a
	// reranker actually resolved.
	searchCfg := g.Search
	searchCfg.RerankerEnabled = reranker != nil
	capture := &scoreCapture{}
	shaper := memory.NewSearchShaper(enginePort, searchCfg, nil, capture.record)

	// Step 11 (spec 10): start runs the bounded journal scan and launches
	// the scheduler. On failure the service Close is the single close for
	// the service, the owned engine, and the repository ownership claim;
	// the repository itself is this command's own and closes after it.
	if err := svc.Start(ctx); err != nil {
		_ = svc.Close()
		repo.Close()
		return nil, fmt.Errorf("failed to start graph memory service: %w", err)
	}

	// Step 12 (spec 11): the nine tools register into the local toolSet in
	// production order. Nothing is registered globally, so a failure needs
	// no withdrawal.
	set := &toolSet{}
	if err := graphtools.RegisterTools(set.register, graphtools.Deps{
		Submitter:           svc,
		Lifecycle:           svc,
		NodeSearcher:        shaper,
		FactSearcher:        shaper,
		EpisodeLister:       shaper,
		EpisodeEntityReader: svc,
		EdgeDeleter:         svc,
		NodeDeleter:         svc,
		EpisodeDeleter:      svc,
		TripletAdder:        svc,
		Limits:              g.Tools,
		EpisodeLimits: graphtools.EpisodeLimits{
			Default: g.Search.EpisodesDefaultLimit,
			Max:     g.Search.EpisodesMaxLimit,
		},
		ResultCaps: graphtools.ResultCaps{
			NodeCap:           g.Search.NodeCap,
			FactsCap:          g.Search.FactsCap,
			ResultBudgetBytes: g.Search.ResultBudgetBytes,
		},
	}); err != nil {
		_ = svc.Close()
		repo.Close()
		return nil, fmt.Errorf("failed to register graph memory tools: %w", err)
	}

	// Step 13 (spec 13): install the LIFO teardown. Every owned resource
	// exists by now, so the closure captures the complete set; the borrowed
	// pool and registries are deliberately absent from it.
	assembled := &stack{
		service:        svc,
		shaper:         shaper,
		engine:         gm,
		repo:           repo,
		tools:          set,
		scores:         capture,
		target:         target,
		tiers:          tiers,
		journalAbsPath: journalAbsPath,
		rerankerEntry:  rerankerEntry,
		durations:      durations,
	}
	assembled.installTeardown()
	return assembled, nil
}

// ---------------------------------------------------------------------------
// Scope context and verification connection (TASK-008). The scope helper
// builds the context whose two markers the guard at the top of every
// graph-tool Call requires; the verification helpers open and drive the
// command's own read-write Neo4j-family connection for raw Cypher
// assertions and the teardown wipe. This connection runs statements only:
// it never calls the engine's EnsureReady and never installs schema, so
// schema installation happens exactly once through the engine's own handle.
// TASK-006 (wipe), TASK-007 (preflight), and TASK-009 through TASK-016
// consume these helpers; no later region opens a session of its own.
// ---------------------------------------------------------------------------

// defaultMemgraphDatabase is the name an empty bolt.database resolves to for
// the memgraph provider (pkg/config/graphmemory.go, GraphMemoryBoltConfig).
const defaultMemgraphDatabase = "memgraph"

// scopeContext builds the context every graph-tool Call requires: an
// explicitly present main tool scope plus a request ID carrying the trusted
// chat ID. It derives nothing else. ScopeMain is the zero value of
// ToolScope, so the marker must be attached explicitly; the guard reads
// presence, not the value, and rejects an absent marker. The chat ID lives
// inside the request ID string, which is the only chat-ID channel the guard
// reads. The group is computed by the guard from the chat ID and is never
// passed as a tool argument.
func scopeContext(ctx context.Context, chatID int64) context.Context {
	ctx = requeststate.WithToolScope(ctx, requeststate.ScopeMain)
	return requeststate.SetRequestIDInContext(ctx, requeststate.GenerateRequestID(chatID))
}

// verificationDatabaseName resolves the database the verification session
// targets. The provider is memgraph for this command; an empty configured
// database resolves to the provider default, never into query text.
func verificationDatabaseName(g *config.GraphMemoryConfig) string {
	return cmp.Or(g.Bolt.Database, defaultMemgraphDatabase)
}

// openVerificationDriver opens the command's own assertion-and-wipe
// connection. It is opened READ-WRITE because it performs the teardown
// wipe. Both-empty credentials select no authentication, which is what the
// override set installs for the throwaway container; a non-empty username
// selects basic authentication. The URI is the only connection parameter
// named in the failure message: credentials must never reach an error
// string. ctx is part of the frozen signature but is not forwarded: the
// pinned SDK's driver construction takes no context, and reachability
// checks belong to preflight, not to this opener.
func openVerificationDriver(ctx context.Context, bolt config.GraphMemoryBoltConfig) (neo4j.DriverWithContext, error) {
	auth := neo4j.NoAuth()
	if bolt.Username != "" {
		auth = neo4j.BasicAuth(bolt.Username, bolt.Password, "")
	}
	driver, err := neo4j.NewDriverWithContext(bolt.URI, auth)
	if err != nil {
		return nil, fmt.Errorf(
			"opening the verification connection failed: the Neo4j-family driver rejected the bolt URI %q: %v; start the throwaway container (docker compose -f deployments/graphmemory/compose.yaml --profile memgraph up -d) and rerun",
			bolt.URI, err)
	}
	return driver, nil
}

// verificationSessionConfig is the one session shape every verification
// statement uses. AccessMode is explicit: the same connection performs the
// teardown wipe.
func verificationSessionConfig(database string) neo4j.SessionConfig {
	return neo4j.SessionConfig{
		DatabaseName: database,
		AccessMode:   neo4j.AccessModeWrite,
	}
}

// execStatement runs one write statement and consumes its summary. One
// session per statement, closed before returning, mirroring the in-repo
// precedent (the factprobe pilot): a leaked session holds a connection from
// the driver pool and can outlive the wipe.
func execStatement(ctx context.Context, driver neo4j.DriverWithContext, database, cypher string, params map[string]any) error {
	session := driver.NewSession(ctx, verificationSessionConfig(database))
	defer session.Close(ctx)
	result, err := session.Run(ctx, cypher, params)
	if err != nil {
		return err
	}
	_, err = result.Consume(ctx)
	return err
}

// queryRecords runs one read statement and collects its records. Used by
// the emptiness predicate (TASK-007) and the database-side assertions
// (TASK-011). Session lifetime matches execStatement: one session per
// statement, closed before returning.
func queryRecords(ctx context.Context, driver neo4j.DriverWithContext, database, cypher string, params map[string]any) ([]*neo4j.Record, error) {
	session := driver.NewSession(ctx, verificationSessionConfig(database))
	defer session.Close(ctx)
	result, err := session.Run(ctx, cypher, params)
	if err != nil {
		return nil, err
	}
	return result.Collect(ctx)
}

// ---------------------------------------------------------------------------
// LIFO teardown (TASK-006). The sequencer below runs every close in LIFO
// order and never lets one failure skip a later step (FR-16, FR-17). The
// wipe and the post-wipe assertion run over the verification connection,
// because the service close has already closed the engine's storage handle
// by then. The emptiness predicate and the four index names are TASK-007's
// (main.go); this region consumes them and re-declares neither (SEC-4).
//
// The agent pool and the embedder and reranker registries appear nowhere
// here: they are borrowed, and process exit ends them. No engine-close step
// exists either — closeOrdered closes the engine the service owns.
// ---------------------------------------------------------------------------

// wipeDataCypher deletes every node and relationship. It is whole-database
// on purpose: the broad preflight predicate has already proved everything
// present is this run's own data (SEC-4).
const wipeDataCypher = "MATCH (n) DETACH DELETE n"

// teardownStep is one named teardown action. A small named-field struct
// keeps the order explicit and makes the sequencer testable without a live
// stack.
type teardownStep struct {
	name string
	run  func() error
}

// teardownReport carries the execution-order observable and every failure.
type teardownReport struct {
	sequence []string
	failures []error
}

// runTeardown executes every step in order. A failing step is recorded and
// the sequence CONTINUES: repository close and directory removal must never
// be skipped because an earlier step failed.
func runTeardown(steps []teardownStep) teardownReport {
	report := teardownReport{sequence: make([]string, 0, len(steps))}
	for _, step := range steps {
		// Recorded BEFORE the run, so a failing or hanging step is still
		// attributable to its position.
		report.sequence = append(report.sequence, step.name)
		if err := step.run(); err != nil {
			report.failures = append(report.failures,
				fmt.Errorf("teardown step %s failed: %w", step.name, err))
		}
	}
	return report
}

// wipeGraph deletes all data and drops all four graph-memory text indexes
// over the verification connection. It never touches the engine's closed
// handle.
func wipeGraph(ctx context.Context, driver neo4j.DriverWithContext, database string) error {
	if err := execStatement(ctx, driver, database, wipeDataCypher, nil); err != nil {
		return fmt.Errorf(
			"the teardown wipe %q failed against database %q: %v; this run's data is still in the throwaway container, destroy the container and its volume before the next run",
			wipeDataCypher, database, err)
	}
	log := logging.GetLogger().WithString("component", "graphtools-e2e")
	for _, name := range graphMemoryTextIndexes {
		// A drop error is an OBSERVATION, never a gate: an absent index is a
		// legitimate post-condition when the run aborted before the engine's
		// first use, and matching the driver's error text to tell the two
		// apart is fragile. The post-wipe predicate is the verdict authority
		// and names any index that survived.
		if err := execStatement(ctx, driver, database,
			fmt.Sprintf("DROP TEXT INDEX %s", name), nil); err != nil {
			log.WithString("index", name).
				WithString("database", database).
				WithError(err).
				Warn("the teardown text-index drop did not take effect; the post-wipe emptiness assertion reports any index that survived")
		}
	}
	return nil
}

// teardownSteps builds the teardown steps in LIFO order. It only CAPTURES
// handles inside closures; it never dereferences them at build time, so the
// order is inspectable offline without a live stack. With keep-data set, the
// wipe and the post-wipe emptiness assertion are omitted together.
func (s *stack) teardownSteps(ctx context.Context) []teardownStep {
	steps := []teardownStep{
		// The service owns the engine: this close drains admitted callers and
		// in-flight jobs within the drain grace, then closes the engine. No
		// separate engine close exists or is permitted.
		{name: "service-close", run: func() error { return s.service.Close() }},
		{name: "graph-wipe", run: func() error {
			return wipeGraph(ctx, s.verifyDriver, s.verifyDatabase)
		}},
		// The SAME predicate preflight used, wrapped with the post-wipe cause:
		// a surviving index here is a drop that did not take effect, NOT an
		// emptied deployed base, and the operator action differs.
		{name: "post-wipe-emptiness", run: func() error {
			st, err := readGraphState(ctx, s.verifyDriver, s.verifyDatabase)
			if err != nil {
				return err
			}
			if err := evaluateEmptiness(st); err != nil {
				return fmt.Errorf(
					"post-wipe assertion failed: this run's wipe did not leave the database empty, so a data delete or an index drop did not take effect: %w; inspect the wipe step's reported failures and rerun against a fresh container", err)
			}
			return nil
		}},
		{name: "verification-close", run: func() error { return s.verifyDriver.Close(ctx) }},
		// Repository.Close returns nothing: bboltstor logs its own failure, so
		// this step records completion, not an error. Called exactly once.
		{name: "repository-close", run: func() error { s.repo.Close(); return nil }},
		// The overridden dbPath directory, derived from the verified absolute
		// journal path so the location is declared in exactly one place.
		// RemoveAll is idempotent, so the registered cleanup's second removal
		// is a harmless no-op.
		{name: "tmpbolt-remove", run: func() error {
			return os.RemoveAll(filepath.Dir(s.journalAbsPath))
		}},
	}
	if s.keepData {
		logging.GetLogger().WithString("component", "graphtools-e2e").
			Info("keep-data is set: this run's graph data and indexes are preserved for inspection; the teardown wipe and emptiness assertion were skipped, so wipe the database manually before reusing it")
		// The wipe and its emptiness assertion are skipped TOGETHER: the
		// assertion would fail on the preserved data. Every close still runs.
		steps = slices.DeleteFunc(steps, func(st teardownStep) bool {
			return st.name == "graph-wipe" || st.name == "post-wipe-emptiness"
		})
	}
	return steps
}

// installTeardown installs the LIFO teardown closure. assembleStack calls it
// once, after every owned resource exists. The closure stores the close
// sequence on the stack for the evidence writer and returns every failure.
func (s *stack) installTeardown() {
	s.teardown = func(ctx context.Context) []error {
		report := runTeardown(s.teardownSteps(ctx))
		s.teardownSequence = report.sequence
		return report.failures
	}
}
