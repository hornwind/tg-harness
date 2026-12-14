// External test package: internal/ai/tools imports this adapter package, so
// an internal test file could not import internal/ai/tools without an import
// cycle. Registry-level tests therefore run from package contextstatus_test.
package contextstatus_test

import (
	"context"
	"slices"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	toolspkg "github.com/hornwind/tg-harness/internal/ai/tools"
	cstool "github.com/hornwind/tg-harness/internal/ai/tools/contextstatus"
	"github.com/hornwind/tg-harness/internal/ai/tools/parallel"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/wiki/toolprovider"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// setupTestConfig initializes configuration the same way the tool executor
// tests do; NewToolExecutor reads the global config during construction.
func setupTestConfig(t *testing.T) {
	t.Helper()
	if !config.IsInitialized() {
		config.SetConfig(&config.Config{
			TgToken:                  "test_token",
			DBPath:                   "/tmp/test.db",
			Models:                   []config.ModelConfig{},
			OpenAIAPIKey:             "test_api_key",
			MainSystemPromptFilePath: "",
			GreetPrompt:              "",
			CooldownAnswerPrompt:     "",
			SummarizationPrompt:      "",
			ReplyAnswerPrompt:        "",
			LogLevel:                 "error",
			ImageGeneration: config.ImageGenerationConfig{
				Endpoint: "https://127.0.0.1:8080",
				Model:    "qwen-image-3.0",
			},
			ImagesDir: "/tmp/generated_images",
		})
	}
}

// testRepository is the minimal repository the executor construction path
// needs; no tool runs against it in these tests.
type testRepository struct{}

func (testRepository) CreateBucket(string) error      { return nil }
func (testRepository) DeleteBucket(string) error      { return nil }
func (testRepository) InitContextBucket(string) error { return nil }
func (testRepository) GetCtxBucket(string) (models.ContextBucket, error) {
	return nil, nil //nolint:nilnil // unused stub: the real repo errors instead of returning nil
}
func (testRepository) GetRunBucket(string) (models.RunBucket, error) {
	return nil, nil //nolint:nilnil // unused stub: the real repo errors instead of returning nil
}
func (testRepository) GetBuckets() ([]string, error)   { return nil, nil }
func (testRepository) GetTgBuckets() ([]string, error) { return nil, nil }
func (testRepository) Close()                          {}

// schemaNames extracts the function names from a schema array.
func schemaNames(schemas []llms.Tool) []string {
	names := make([]string, 0, len(schemas))
	for _, s := range schemas {
		names = append(names, s.Function.Name)
	}
	return names
}

func TestSchemaShape(t *testing.T) {
	tool := cstool.New()
	schema := tool.GetOpenAISchema()

	assert.Equal(t, "function", schema.Type)
	require.NotNil(t, schema.Function)
	assert.Equal(t, contextstatus.ToolName, schema.Function.Name)
	assert.Equal(t, tool.Description(), schema.Function.Description)
	assert.Contains(t, schema.Function.Description, "latest model response")

	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok, "parameters must be a schema object")
	assert.Equal(t, "object", params["type"])
	props, ok := params["properties"].(map[string]any)
	require.True(t, ok, "properties must be an object")
	assert.Empty(t, props, "the tool takes no arguments")
	if required, exists := params["required"]; exists {
		assert.Empty(t, required, "the tool has no required arguments")
	}

	assert.NoError(t, tool.ValidateParameters(nil))
	assert.NoError(t, tool.ValidateParameters(map[string]any{}))
	assert.NoError(t, tool.ValidateParameters(map[string]any{"junk": 42}))
	assert.False(t, tool.HasRequestScopedState(), "the adapter is stateless")
}

func TestRegisteredOnce(t *testing.T) {
	setupTestConfig(t)
	// Real construction path: NewToolExecutor runs the full registration.
	// Registering manually on a fresh registry would pass even if the
	// registration line were missing.
	executor, err := toolspkg.NewToolExecutor(testRepository{})
	require.NoError(t, err)

	names := schemaNames(executor.GetToolSchemas())
	count := 0
	for _, name := range names {
		if name == contextstatus.ToolName {
			count++
		}
	}
	assert.Equal(t, 1, count, "exactly one context_status entry must be registered")

	// The registered schema is the adapter's own schema, unchanged.
	want := cstool.New().GetOpenAISchema()
	for _, s := range executor.GetToolSchemas() {
		if s.Function.Name == contextstatus.ToolName {
			assert.Equal(t, want, s)
			break
		}
	}
}

func TestForkMainSchemaParity(t *testing.T) {
	setupTestConfig(t)
	executor, err := toolspkg.NewToolExecutor(testRepository{})
	require.NoError(t, err)

	// The main conversation sends the full schema array; a fork leaf request
	// sends the same unfiltered array so the rendered tools block stays
	// identical. Both must stay equal and name-ascending.
	main := executor.GetToolSchemas()
	fork := executor.GetFilteredToolSchemas()
	require.NotEmpty(t, main)
	assert.Equal(t, main, fork, "fork and main complete schemas must be equal")
	assert.True(t, slices.IsSorted(schemaNames(main)), "main schemas must be name-ascending")
	assert.True(t, slices.IsSorted(schemaNames(fork)), "fork schemas must be name-ascending")
	assert.Contains(t, schemaNames(main), contextstatus.ToolName)
}

// TestToolNotExcludedAnywhere pins the visibility constraints: the tool runs
// inline (never added to the parallel substrings) and stays visible to
// subagents and wiki sessions.
func TestToolNotExcludedAnywhere(t *testing.T) {
	assert.Len(t, parallel.Substrings, 29, "the parallel substring list must stay at 29 entries")
	assert.False(t, parallel.Matches(contextstatus.ToolName),
		"the status tool runs inline and must not match any parallel substring")
	assert.NotContains(t, lightweight.SubagentExcludedTools, contextstatus.ToolName)
	assert.NotContains(t, toolprovider.DefaultExcludedTools, contextstatus.ToolName)

	setupTestConfig(t)
	executor, err := toolspkg.NewToolExecutor(testRepository{})
	require.NoError(t, err)
	isolated := schemaNames(executor.GetFilteredToolSchemas(lightweight.SubagentExcludedTools...))
	assert.Contains(t, isolated, contextstatus.ToolName,
		"the isolated subagent toolset must keep the status tool visible")
}

func TestCallUsableAcknowledges(t *testing.T) {
	ctx := context.Background()
	tr := contextstatus.New(100000, contextstatus.InjectOn)
	tr.Observe(int64(72400))
	ctx = contextstatus.Bind(ctx, tr)
	tool := cstool.New()
	out, err := tool.Call(ctx, "")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	want := "Context usage: 72.4% (72,400 / 100,000 tokens), based on this execution's latest model response."
	if out != want {
		t.Fatalf("got %q, want %q", out, want)
	}
	if got := tr.Snapshot(); !got.WatermarkSet || got.Watermark != 0.724 {
		t.Fatalf("watermark not acknowledged exactly: %+v", got)
	}
}

func TestCallUsageUnavailable(t *testing.T) {
	tr := contextstatus.New(100000, contextstatus.InjectOn)
	tr.Observe(nil)
	ctx := contextstatus.Bind(context.Background(), tr)
	out, err := cstool.New().Call(ctx, "")
	require.NoError(t, err)
	assert.Equal(t, "Context usage unavailable: the latest model response did not provide a valid token count.", out)
	assert.False(t, tr.Snapshot().WatermarkSet, "an unavailable result must never advance the watermark")
}

func TestCallCapacityUnavailable(t *testing.T) {
	tr := contextstatus.New(0, contextstatus.InjectOn)
	tr.Observe(int64(72400))
	ctx := contextstatus.Bind(context.Background(), tr)
	out, err := cstool.New().Call(ctx, "")
	require.NoError(t, err)
	assert.Equal(t, "Context usage: 72,400 tokens; percentage unavailable because this execution has no configured context capacity.", out)
	assert.False(t, tr.Snapshot().WatermarkSet, "an unavailable result must never advance the watermark")
}

func TestCallUnbound(t *testing.T) {
	out, err := cstool.New().Call(context.Background(), "")
	require.NoError(t, err, "the unbound case is a normal successful result, not an error")
	assert.Equal(t, "Context usage unavailable: execution context is not bound to this invocation.", out)
}

func TestCallIgnoresInput(t *testing.T) {
	junk := `{"chat_id": -42, "override_percentage": 5, "used_tokens": 1}`
	want := "Context usage: 72.4% (72,400 / 100,000 tokens), based on this execution's latest model response."

	tr1 := contextstatus.New(100000, contextstatus.InjectOn)
	tr1.Observe(int64(72400))
	out1, err := cstool.New().Call(contextstatus.Bind(context.Background(), tr1), junk)
	require.NoError(t, err)

	tr2 := contextstatus.New(100000, contextstatus.InjectOn)
	tr2.Observe(int64(72400))
	out2, err := cstool.New().Call(contextstatus.Bind(context.Background(), tr2), "")
	require.NoError(t, err)

	assert.Equal(t, want, out1, "junk input must not change the result")
	assert.Equal(t, out1, out2)
	assert.Equal(t, tr2.Snapshot().Watermark, tr1.Snapshot().Watermark,
		"junk input must not change the acknowledged watermark")
}

func TestCallOver100Reported(t *testing.T) {
	tr := contextstatus.New(100000, contextstatus.InjectOn)
	tr.Observe(int64(105000))
	ctx := contextstatus.Bind(context.Background(), tr)
	out, err := cstool.New().Call(ctx, "")
	require.NoError(t, err)
	assert.Equal(t, "Context usage: 105.0% (105,000 / 100,000 tokens), based on this execution's latest model response.", out)
	got := tr.Snapshot()
	require.True(t, got.WatermarkSet, "a usable result must acknowledge")
	assert.Equal(t, 1.05, got.Watermark, "the watermark stores the exact unrounded ratio, display rounding never feeds back")
}

func TestCallAcknowledgeMovesDownward(t *testing.T) {
	tr := contextstatus.New(100000, contextstatus.InjectOn)
	ctx := contextstatus.Bind(context.Background(), tr)
	tool := cstool.New()

	tr.Observe(int64(80000))
	out, err := tool.Call(ctx, "")
	require.NoError(t, err)
	assert.Equal(t, "Context usage: 80.0% (80,000 / 100,000 tokens), based on this execution's latest model response.", out)
	require.Equal(t, 0.80, tr.Snapshot().Watermark)

	tr.Observe(int64(74000))
	out, err = tool.Call(ctx, "")
	require.NoError(t, err)
	assert.Equal(t, "Context usage: 74.0% (74,000 / 100,000 tokens), based on this execution's latest model response.", out)
	got := tr.Snapshot()
	require.True(t, got.WatermarkSet)
	assert.Equal(t, 0.74, got.Watermark, "a manual report replaces the watermark even when it moves down")
}

func TestConcurrentManualCalls(t *testing.T) {
	tr := contextstatus.New(100000, contextstatus.InjectOn)
	ctx := contextstatus.Bind(t.Context(), tr)
	tool := cstool.New()

	usable := "Context usage: 72.4% (72,400 / 100,000 tokens), based on this execution's latest model response."
	unavailable := "Context usage unavailable: the latest model response did not provide a valid token count."

	tr.Observe(int64(72400))
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() {
			for range 50 {
				out, err := tool.Call(ctx, "")
				if err != nil {
					t.Errorf("unexpected error: %v", err)
					return
				}
				if out != usable {
					t.Errorf("incoherent usable result: %q", out)
				}
			}
		})
	}
	wg.Wait()
	assert.Equal(t, 0.724, tr.Snapshot().Watermark, "concurrent usable calls acknowledge the same exact utilization")

	// After the observation becomes unavailable, concurrent calls must keep
	// returning the unavailable text and leave the watermark untouched.
	tr.Observe(nil)
	wg = sync.WaitGroup{}
	for range 16 {
		wg.Go(func() {
			for range 50 {
				out, err := tool.Call(ctx, "")
				if err != nil {
					t.Errorf("unexpected error: %v", err)
					return
				}
				if out != unavailable {
					t.Errorf("incoherent unavailable result: %q", out)
				}
			}
		})
	}
	wg.Wait()
	got := tr.Snapshot()
	require.True(t, got.WatermarkSet)
	assert.Equal(t, 0.724, got.Watermark, "unavailable results must never move the watermark")
}
