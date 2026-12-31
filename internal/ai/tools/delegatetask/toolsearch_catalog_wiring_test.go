package delegatetask_test

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/internal/ai/tools/orchestrator"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// protectedOverrides are the extra_deferred names that gained protection to
// keep fork/main eligible sets equal; every parity test below runs once per
// name with a fitting MCP fixture keeping FINAL nonempty.
var protectedOverrides = []string{
	"context_compaction",
	"attach_files",
	"image_generation",
	"aletheia_solve",
}

// catalogTool is a registered fixture tool with a configurable name.
type catalogTool struct {
	name string
	call func(context.Context, string) (string, error)
}

func (t *catalogTool) Name() string        { return t.name }
func (t *catalogTool) Description() string { return "catalog wiring fixture tool" }
func (t *catalogTool) Call(ctx context.Context, input string) (string, error) {
	if t.call != nil {
		return t.call(ctx, input)
	}
	return "ok", nil
}
func (t *catalogTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.name,
			Description: t.Description(),
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
	}
}
func (t *catalogTool) ValidateParameters(params map[string]any) error { return nil }
func (t *catalogTool) HasRequestScopedState() bool                    { return false }

// catalogBucket is a minimal working ContextBucket with seeded history.
type catalogBucket struct {
	messages []*models.Message
}

func (b *catalogBucket) CreateNestedBucket(string) error { return nil }

func (b *catalogBucket) StoreMessages(_ string, msgs []models.Message) error {
	for i := range msgs {
		c := msgs[i]
		b.messages = append(b.messages, &c)
	}
	return nil
}

func (b *catalogBucket) StoreAndSwitchContext(_ string, msgs []*models.Message) error {
	b.messages = append([]*models.Message(nil), msgs...)
	return nil
}

func (b *catalogBucket) GetLastMessage(string) (*models.Message, error) {
	if len(b.messages) == 0 {
		return nil, fmt.Errorf("no messages")
	}
	return b.messages[len(b.messages)-1], nil
}

func (b *catalogBucket) ShrinkTo(_ string, _ int) error { return nil }
func (b *catalogBucket) Set(string, []byte) error       { return nil }
func (b *catalogBucket) Get(string) ([]byte, error)     { return nil, fmt.Errorf("key not found") }

func (b *catalogBucket) GetCurrentContext(string) ([]*models.Message, error) {
	out := make([]*models.Message, len(b.messages))
	copy(out, b.messages)
	return out, nil
}

// catalogRepo serves one working bucket or a read failure.
type catalogRepo struct {
	bucket models.ContextBucket
	err    error
}

func (r *catalogRepo) CreateBucket(string) error      { return nil }
func (r *catalogRepo) DeleteBucket(string) error      { return nil }
func (r *catalogRepo) InitContextBucket(string) error { return nil }
func (r *catalogRepo) GetCtxBucket(string) (models.ContextBucket, error) {
	if r.err != nil {
		return nil, r.err
	}
	return r.bucket, nil
}
func (r *catalogRepo) GetRunBucket(string) (models.RunBucket, error) {
	return nil, fmt.Errorf("run buckets are unsupported by the catalog repository")
}
func (r *catalogRepo) GetBuckets() ([]string, error)   { return nil, nil }
func (r *catalogRepo) GetTgBuckets() ([]string, error) { return nil, nil }
func (r *catalogRepo) Close()                          {}

// wireMessage is one decoded chat-completions request message.
type wireMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func decodeWire(t *testing.T, body string) []wireMessage {
	t.Helper()
	var decoded struct {
		Messages []wireMessage `json:"messages"`
	}
	require.NoError(t, json.Unmarshal([]byte(body), &decoded))
	return decoded.Messages
}

// captureGlobalLogs swaps the global logging singleton for an observer and
// returns the observer; restored on cleanup.
func captureGlobalLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	observedCore, logs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(observedCore).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return logs
}

// newCatalogExecutor builds a real tool executor over the given repository
// with the deferred fixtures registered, under an empty config so the
// construction-time startup block is a disabled no-op.
func newCatalogExecutor(t *testing.T, repo models.Repository, names ...string) *tools.ToolExecutor {
	t.Helper()
	prev := config.GetConfig()
	fresh := *prev
	fresh.ToolSearch = config.ToolSearchConfig{}
	config.SetConfig(&fresh)
	t.Cleanup(func() { config.SetConfig(prev) })
	t.Cleanup(func() { toolsearch.SetActive(nil) })

	executor, err := tools.NewToolExecutor(repo)
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	for _, name := range names {
		registered := false
		for _, existing := range executor.ListTools() {
			if existing == name {
				registered = true
				break
			}
		}
		if !registered {
			require.NoError(t, executor.RegisterTool(&catalogTool{name: name}))
		}
	}
	return executor
}

// wireActiveSet finalizes and publishes the active set for one override:
// the protected name stays eager with a rejection warning while the fitting
// MCP fixture keeps FINAL nonempty.
func wireActiveSet(t *testing.T, executor *tools.ToolExecutor, override string) *toolsearch.DeferredSet {
	t.Helper()
	cfg := config.ToolSearchConfig{Enabled: true, ExtraDeferred: []string{override}}
	obs := captureGlobalLogs(t)
	set := toolsearch.Finalize(cfg, toolsearch.DeriveCandidates(executor, cfg), toolsearch.ResolvedSummaries{}, orchestrator.ExcludedTools())

	warned := false
	for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		if !strings.Contains(e.Message, "toolsearch override rejected") {
			continue
		}
		for _, f := range e.Context {
			if f.Key == "tool" && f.String == override {
				warned = true
			}
		}
	}
	assert.True(t, warned, "the protected override %q must be rejected with a warning", override)

	require.NotNil(t, set, "the fitting MCP fixture must keep FINAL nonempty")
	assert.False(t, set.IsDeferred(override), "the protected override must stay eager")
	assert.True(t, set.IsDeferred("mcp_fit_x"), "the fitting MCP fixture must be deferred")
	toolsearch.SetActive(set)
	return set
}

func runLeaf(t *testing.T, executor *tools.ToolExecutor, fork bool, history []llms.MessageContent, catalog, prompt string) []string {
	t.Helper()
	backendName := fmt.Sprintf("catalog-leaf-%s", prompt)
	requests := newWiringLeafServer(t, backendName, 200000, fmt.Sprintf(wiringPlainBody, 2000))
	backend := wiringBackend(t, backendName)
	parent := delegatetask.Parent{
		Tools: executor.GetFilteredToolSchemas(), Backend: backend, Sampling: backend.GetScaledParameters(0),
		Catalog: catalog,
	}
	bound := delegatetask.NewExecutionExecutor(parent, executor).(lightweight.ToolRoundBinder).BindToolRound(lightweight.ToolRound{
		History: history,
	})
	input := fmt.Sprintf(`{"prompt": %q, "fork_context": %t}`, prompt, fork)
	out, err := bound.ProcessToolCall(wiringLeafCtx(), wiringDelegateToolCall("catalog-test", input))
	require.NoError(t, err)
	assert.Equal(t, "leaf done", out)
	return requests()
}

// assertCatalogInsertion proves the A body equals the B body plus exactly
// one inserted system message whose text is the given catalog, positioned
// before the final human message.
func assertCatalogInsertion(t *testing.T, withSet, withoutSet []wireMessage, catalog string) {
	t.Helper()
	require.NotEmpty(t, withoutSet)
	require.Equal(t, "user", withoutSet[len(withoutSet)-1].Role,
		"the legacy body must end with the task prompt")

	require.Len(t, withSet, len(withoutSet)+1,
		"the active-set body must differ from the legacy one by exactly one catalog message")

	inserted := -1
	for i := range withSet {
		if withSet[i].Content == catalog {
			inserted = i
			break
		}
	}
	require.GreaterOrEqual(t, inserted, 0, "the catalog message must be present verbatim")
	require.Less(t, inserted, len(withSet)-1, "the catalog must precede the final human message")
	assert.Equal(t, withSet[0].Role, withSet[inserted].Role,
		"the catalog travels with the static context block's wire role, not the task prompt's")

	stripped := append(append([]wireMessage(nil), withSet[:inserted]...), withSet[inserted+1:]...)
	assert.Equal(t, withoutSet, stripped,
		"everything except the catalog must be byte-identical to the legacy prefix")
}

// schemaParity pins the schema arrays of the two declared surfaces: the
// main no-options array equals the fork-mode filtered array by decoded
// value, both carrying the eager natives, the deferred names removed, and
// the pair appended in order.
func schemaParity(t *testing.T, executor *tools.ToolExecutor, override string) {
	t.Helper()
	main := executor.GetToolSchemas()
	fork := executor.GetFilteredToolSchemas()
	assert.Equal(t, main, fork, "main and effective delegate fork arrays must be identical by decoded value")

	names := schemaNamesOf(main)
	assert.Equal(t, "search_tools", names[len(names)-2])
	assert.Equal(t, "call_tool", names[len(names)-1])
	assert.NotContains(t, names, "mcp_fit_x", "the deferred fixture must be absent from the eager array")
	assert.Contains(t, names, override, "the protected override must stay in the eager array")
}

func schemaNamesOf(schemas []llms.Tool) []string {
	names := make([]string, 0, len(schemas))
	for _, schema := range schemas {
		names = append(names, schema.Function.Name)
	}
	return names
}

func TestForkKeepsLiveCatalogVerbatim(t *testing.T) {
	wiringSetupConfig(t)
	repo := &catalogRepo{bucket: &catalogBucket{messages: []*models.Message{{Role: "user", Text: "stored-history"}}}}

	for _, override := range protectedOverrides {
		t.Run(override, func(t *testing.T) {
			executor := newCatalogExecutor(t, repo, override, "mcp_fit_x")
			set := wireActiveSet(t, executor, override)
			schemaParity(t, executor, override)

			catalog := set.Catalog(requeststate.ScopeMain)
			require.NotEmpty(t, catalog)
			assert.Equal(t, catalog, set.Catalog(requeststate.ScopeSubagentLeaf))
			history := []llms.MessageContent{
				llms.TextParts(llms.ChatMessageTypeSystem, "caller instructions"),
				llms.TextParts(llms.ChatMessageTypeSystem, catalog),
				llms.TextParts(llms.ChatMessageTypeHuman, "live-history"),
			}
			bodies := runLeaf(t, executor, true, history, "separate catalog must not be appended", "fork task")
			require.Len(t, bodies, 1)
			assert.Equal(t, []wireMessage{
				{Role: "system", Content: "caller instructions"},
				{Role: "system", Content: catalog},
				{Role: "user", Content: "live-history"},
				{Role: "user", Content: "fork task"},
			}, decodeWire(t, bodies[0]))
			var request struct{ Tools json.RawMessage }
			require.NoError(t, json.Unmarshal([]byte(bodies[0]), &request))
			expectedTools, err := json.Marshal(executor.GetToolSchemas())
			require.NoError(t, err)
			assert.JSONEq(t, string(expectedTools), string(request.Tools))
		})
	}
}

// TestIsolatedCatalogUsesLeafScope pins the isolated construction: with no
// parent-provided catalog, the active set's leaf-scope catalog appears
// between the reminder block and the task prompt.
func TestIsolatedCatalogUsesLeafScope(t *testing.T) {
	wiringSetupConfig(t)
	executor := newCatalogExecutor(t, wiringRepository{}, "mcp_fit_x")
	set := wireActiveSet(t, executor, "context_compaction")

	withSet := decodeWire(t, runLeaf(t, executor, false, nil, "", "isolated task")[0])
	toolsearch.SetActive(nil)
	withoutSet := decodeWire(t, runLeaf(t, executor, false, nil, "", "isolated task")[0])
	toolsearch.SetActive(set)

	assertCatalogInsertion(t, withSet, withoutSet, set.Catalog(requeststate.ScopeSubagentLeaf))
}

// TestIsolatedFallbackUsesIsolatedScope pins the fork-fallback path: a fork
// request with an empty source runs the isolated construction, which carries
// the leaf-scope catalog.
func TestIsolatedFallbackUsesIsolatedScope(t *testing.T) {
	wiringSetupConfig(t)
	executor := newCatalogExecutor(t, wiringRepository{}, "mcp_fit_x")
	set := wireActiveSet(t, executor, "attach_files")

	withSet := decodeWire(t, runLeaf(t, executor, true, nil, "", "fallback task")[0])
	toolsearch.SetActive(nil)
	withoutSet := decodeWire(t, runLeaf(t, executor, true, nil, "", "fallback task")[0])
	toolsearch.SetActive(set)

	require.NotEmpty(t, withoutSet)
	assert.Contains(t, withoutSet[0].Content, "specialized autonomous AI sub-agent")
	assertCatalogInsertion(t, withSet, withoutSet, set.Catalog(requeststate.ScopeSubagentLeaf))
}

// TestIsolatedCatalogHonorsExplicitParentCatalog pins that a non-empty
// parent catalog replaces the active set's rendering on both isolated
// constructions: the broader active-set catalog is not emitted alongside it.
func TestIsolatedCatalogHonorsExplicitParentCatalog(t *testing.T) {
	wiringSetupConfig(t)
	executor := newCatalogExecutor(t, wiringRepository{}, "mcp_fit_x", "mcp_drop_me")
	set := wireActiveSet(t, executor, "context_compaction")
	defaultCatalog := set.Catalog(requeststate.ScopeSubagentLeaf)
	require.Contains(t, defaultCatalog, "mcp_drop_me")

	narrowConfig := config.ToolSearchConfig{Enabled: true, AlwaysEager: []string{"mcp_drop_me"}}
	narrowSet := toolsearch.Finalize(narrowConfig, toolsearch.DeriveCandidates(executor, narrowConfig), toolsearch.ResolvedSummaries{}, nil)
	narrowCatalog := narrowSet.Catalog(requeststate.ScopeSubagentLeaf)
	require.NotEmpty(t, narrowCatalog)
	require.NotEqual(t, defaultCatalog, narrowCatalog)

	for _, tc := range []struct {
		name string
		fork bool
	}{
		{name: "explicit isolated"},
		{name: "empty source fallback", fork: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			withParent := decodeWire(t, runLeaf(t, executor, tc.fork, nil, narrowCatalog, tc.name)[0])
			for _, message := range withParent {
				assert.NotEqual(t, defaultCatalog, message.Content,
					"the active set's broader catalog must not be appended when the parent supplies one")
			}
			toolsearch.SetActive(nil)
			withoutCatalog := decodeWire(t, runLeaf(t, executor, tc.fork, nil, "", tc.name)[0])
			toolsearch.SetActive(set)
			assertCatalogInsertion(t, withParent, withoutCatalog, narrowCatalog)
		})
	}
}

func (b *catalogBucket) ReadCompactionState(keys []string) ([]*models.Message, map[string][]byte, string, error) {
	values := make(map[string][]byte, len(keys))
	for _, key := range keys {
		values[key] = append([]byte(nil), []byte(nil)...)
	}
	return append([]*models.Message(nil), b.messages...), values, "fixture", nil
}

func (b *catalogBucket) CommitCompactionState(_ []*models.Message, _ map[string][]byte, _ string, _ []*models.Message, _ map[string][]byte) error {
	return fmt.Errorf("this context fixture supports read-only builds")
}
