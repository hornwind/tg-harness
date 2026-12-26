package vision

import (
	"bytes"
	"context"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Production-default fetch config used by tests that don't assert on the
// specific values. Tests that need to verify constructor storage or propagation
// pass their own values directly to NewVisionTool.
const (
	defaultTestUA      = "Mozilla/5.0 (compatible; VisionTool/1.0)"
	defaultTestTimeout = 30 * time.Second
)

// --- Name / Description / Schema -------------------------------------------

func TestName(t *testing.T) {
	tool := NewVisionTool(defaultTestUA, defaultTestTimeout)
	assert.Equal(t, "vision_analyze", tool.Name())
}

func TestDescription_FRV1Verbatim(t *testing.T) {
	tool := NewVisionTool(defaultTestUA, defaultTestTimeout)
	desc := tool.Description()
	// FR-1 verbatim anchor: must contain the approved phrasing. Asserting key
	// substrings (not full equality) keeps the test robust to incidental
	// whitespace while still guarding the contract.
	for _, want := range []string{
		"Analyze an image with the vision model",
		"`<list_of_images>`",
		"./images",
		"image_path",
		"describe this image",
	} {
		assert.Contains(t, desc, want, "description must contain FR-1 verbatim text")
	}
}

func TestGetOpenAISchema_RequiredStringParams(t *testing.T) {
	tool := NewVisionTool(defaultTestUA, defaultTestTimeout)
	schema := tool.GetOpenAISchema()

	assert.Equal(t, "function", schema.Type)
	require.NotNil(t, schema.Function)
	assert.Equal(t, "vision_analyze", schema.Function.Name)

	props, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok, "Parameters must be a map")
	assert.Equal(t, "object", props["type"])

	properties, ok := props["properties"].(map[string]interface{})
	require.True(t, ok)
	for _, field := range []string{"image_path", "question"} {
		prop, exists := properties[field]
		require.True(t, exists, "schema must declare %q", field)
		propMap, ok := prop.(map[string]interface{})
		require.True(t, ok)
		assert.Equal(t, "string", propMap["type"], "%q must be type string", field)
	}

	required, ok := props["required"].([]string)
	require.True(t, ok, "required must be []string")
	assert.ElementsMatch(t, []string{"question"}, required)
}

func TestHasRequestScopedState(t *testing.T) {
	assert.False(t, NewVisionTool(defaultTestUA, defaultTestTimeout).HasRequestScopedState())
}

// --- ValidateParameters -----------------------------------------------------

func TestValidateParameters_NilMap(t *testing.T) {
	err := NewVisionTool(defaultTestUA, defaultTestTimeout).ValidateParameters(nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "image_path")
}

func TestValidateParameters_MissingImagePath(t *testing.T) {
	err := NewVisionTool(defaultTestUA, defaultTestTimeout).ValidateParameters(map[string]any{"question": "describe"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "image_path")
}

func TestValidateParameters_MissingQuestion(t *testing.T) {
	err := NewVisionTool(defaultTestUA, defaultTestTimeout).ValidateParameters(map[string]any{"image_path": "./images/x.jpg"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "question")
}

func TestValidateParameters_EmptyImagePath(t *testing.T) {
	err := NewVisionTool(defaultTestUA, defaultTestTimeout).ValidateParameters(map[string]any{
		"image_path": "   ",
		"question":   "describe",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "image_path")
}

func TestValidateParameters_EmptyQuestion(t *testing.T) {
	err := NewVisionTool(defaultTestUA, defaultTestTimeout).ValidateParameters(map[string]any{
		"image_path": "./images/x.jpg",
		"question":   "",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "question")
}

func TestValidateParameters_WrongType(t *testing.T) {
	err := NewVisionTool(defaultTestUA, defaultTestTimeout).ValidateParameters(map[string]any{
		"image_path": 123,
		"question":   "describe",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "string")
}

func TestValidateParameters_Valid(t *testing.T) {
	err := NewVisionTool(defaultTestUA, defaultTestTimeout).ValidateParameters(map[string]any{
		"image_path": "./images/x.jpg",
		"question":   "describe this image",
	})
	assert.NoError(t, err)
}

// --- ScopeImagePath (path-containment security boundary) --------------------
//
// imagesDir is a package var; the scoping tests override it with a t.TempDir()
// fixture so the security control can be unit-tested without a real ./images
// under the test CWD. Each test saves and restores the original value.

func TestScopeImagePath_OutsideAbsolute_Rejected(t *testing.T) {
	_, err := ScopeImagePath("/etc/passwd")
	require.Error(t, err)
	// Must name the directory constraint so the model knows what IS allowed.
	assert.Contains(t, err.Error(), imagesDir)
}

func TestScopeImagePath_Traversal_Rejected(t *testing.T) {
	_, err := ScopeImagePath("./images/../../etc/passwd")
	require.Error(t, err)
	assert.Contains(t, err.Error(), imagesDir)
}

func TestScopeImagePath_SymlinkEscape_Rejected(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	// A real file OUTSIDE the images dir, plus a symlink INSIDE pointing at it.
	outside := filepath.Join(t.TempDir(), "secret.txt")
	require.NoError(t, os.WriteFile(outside, []byte("secret"), 0o600))
	link := filepath.Join(tmp, "escape.png")
	require.NoError(t, os.Symlink(outside, link))

	_, err := ScopeImagePath(link)
	require.Error(t, err)
	// The error must surface the directory constraint (actionable for the LLM).
	assert.Contains(t, err.Error(), imagesDir)
}

func TestScopeImagePath_ValidPath_Accepted(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	// A real file inside the images dir.
	inside := filepath.Join(tmp, "ok.jpg")
	require.NoError(t, os.WriteFile(inside, []byte("x"), 0o600))

	resolved, err := ScopeImagePath(inside)
	require.NoError(t, err)
	// EvalSymlinks on an existing non-symlink returns the same absolute path.
	assert.Equal(t, inside, resolved)
}

func TestScopeImagePath_RelativePathInside_Accepted(t *testing.T) {
	// A relative path like ./images/x.jpg must resolve into the images dir.
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	inside := filepath.Join(tmp, "ok.jpg")
	require.NoError(t, os.WriteFile(inside, []byte("x"), 0o600))

	// Pass a path relative to tmp by chdir-ing there.
	chdir(t, tmp)
	resolved, err := ScopeImagePath("ok.jpg")
	require.NoError(t, err)
	assert.Equal(t, inside, resolved)
}

// chdir changes to dir for the duration of the test and restores the original
// working directory on cleanup. Used so relative-path scoping tests don't
// depend on the test process CWD.
func chdir(t *testing.T, dir string) {
	t.Helper()
	orig, err := os.Getwd()
	require.NoError(t, err)
	require.NoError(t, os.Chdir(dir))
	t.Cleanup(func() { _ = os.Chdir(orig) })
}

// --- Call stub (steps 1-4) -------------------------------------------------

func TestCall_InvalidJSON(t *testing.T) {
	_, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(context.Background(), "not json")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid parameters")
}

func TestCall_MissingParam(t *testing.T) {
	_, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(context.Background(), `{"question":"describe"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "image_path")
}

func TestCall_PathOutsideScope_Rejected(t *testing.T) {
	_, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(context.Background(),
		`{"image_path":"/etc/passwd","question":"describe this image"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), imagesDir)
}

func TestCall_ValidScopedImage_NoVisionBackend_Error(t *testing.T) {
	// TASK-003/TASK-004: a valid scoped image reaches step 6 (backend resolution).
	// With the vision seam returning the "no vision model configured" gate error
	// (simulating GetBackendByPurpose's silent fallback to a non-vision default),
	// Call returns the actionable error. This replaces the TASK-003 stub assertion.
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	jpg := generateJPEG(t)
	inside := filepath.Join(tmp, "ok.jpg")
	require.NoError(t, os.WriteFile(inside, jpg, 0o600))

	origAnalyze := analyzeImage
	analyzeImage = func(context.Context, []byte, string) (string, error) {
		return "", fmt.Errorf("no vision model is configured: register a backend with purpose vision")
	}
	t.Cleanup(func() { analyzeImage = origAnalyze })

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	out, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(context.Background(), input)

	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "no vision model")
	assert.NotContains(t, err.Error(), "%!w")
}

func TestCall_NonImageFile_Rejected(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	// A non-image file inside the allowed dir: passes scope, fails validation.
	inside := filepath.Join(tmp, "notimage.txt")
	require.NoError(t, os.WriteFile(inside, []byte("plain text, not an image"), 0o600))

	input := `{"image_path":"` + inside + `","question":"describe this image"}`
	_, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(context.Background(), input)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a valid")
}

func TestCall_MissingFile_Rejected(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	// A path inside the dir that does not exist on disk.
	missing := filepath.Join(tmp, "nope.jpg")
	input := `{"image_path":"` + missing + `","question":"describe this image"}`
	_, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(context.Background(), input)
	require.Error(t, err)
	// Actionable "file not found" naming the directory constraint.
	assert.Contains(t, err.Error(), "not found")
	assert.Contains(t, err.Error(), imagesDir)
}

// --- Exactly-one-of image source validation ---------------------------------

func TestValidateParameters_ExactlyOneSource(t *testing.T) {
	tool := NewVisionTool(defaultTestUA, defaultTestTimeout)
	tests := []struct {
		name    string
		params  map[string]any
		wantErr bool
		errPart string
	}{
		{name: "path only", params: map[string]any{"image_path": "./images/tg_1.png", "question": "q"}},
		{name: "url only", params: map[string]any{"image_url": "https://example.com/i.png", "question": "q"}},
		{name: "both present", params: map[string]any{"image_path": "./images/tg_1.png", "image_url": "https://example.com/i.png", "question": "q"}, wantErr: true, errPart: "exactly one"},
		{name: "neither present", params: map[string]any{"question": "q"}, wantErr: true, errPart: "exactly one"},
		{name: "whitespace path counts absent", params: map[string]any{"image_path": "   ", "image_url": "https://example.com/i.png", "question": "q"}},
		{name: "whitespace url counts absent", params: map[string]any{"image_path": "./images/tg_1.png", "image_url": "   ", "question": "q"}},
		{name: "empty string url explicit counts absent", params: map[string]any{"image_path": "./images/tg_1.png", "image_url": "", "question": "q"}},
		{name: "non-string url", params: map[string]any{"image_url": 42, "question": "q"}, wantErr: true, errPart: "must be a string"},
		{name: "non-string path", params: map[string]any{"image_path": 42, "question": "q"}, wantErr: true, errPart: "must be a string"},
		{name: "question still required when url only", params: map[string]any{"image_url": "https://example.com/i.png"}, wantErr: true, errPart: "question"},
		{name: "both present and question missing fires source rule first", params: map[string]any{"image_path": "./images/x.jpg", "image_url": "https://example.com/i.png"}, wantErr: true, errPart: "exactly one"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tool.ValidateParameters(tt.params)
			if tt.wantErr {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tt.errPart)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestGetOpenAISchema_ImageURL(t *testing.T) {
	tool := NewVisionTool(defaultTestUA, defaultTestTimeout)
	schema := tool.GetOpenAISchema()

	props, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok, "Parameters must be a map")

	properties, ok := props["properties"].(map[string]any)
	require.True(t, ok)

	urlProp, exists := properties["image_url"]
	require.True(t, exists, "schema must declare 'image_url'")
	urlMap, ok := urlProp.(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "string", urlMap["type"], "'image_url' must be type string")
	assert.Contains(t, urlMap["description"], "http(s) URL", "'image_url' description must mention http(s) URL")
	assert.Contains(t, urlMap["description"], "image_path", "'image_url' description must state the exactly-one-of rule")

	required, ok := props["required"].([]string)
	require.True(t, ok, "required must be []string")
	assert.ElementsMatch(t, []string{"question"}, required, "only 'question' is required; the image source is exactly-one-of")
}

// --- URL-branch Call tests (image_url source) ------------------------------
//
// These tests exercise the URL branch of Call via three package-level seams:
// FetchImageFromURL (the download), resolveVisionBackend (the LLM backend),
// and submitVisionTask (the agent submission). No network calls, no real LLM,
// no filesystem access. Each test swaps the seams it needs and restores them
// on cleanup.

func TestCall_InvalidJSON_NewShape(t *testing.T) {
	_, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(context.Background(), "not json")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid parameters")
	assert.Contains(t, err.Error(), "exactly one of")
	assert.Contains(t, err.Error(), "image_path")
	assert.Contains(t, err.Error(), "image_url")
}

// --- Constructor storage ---------------------------------------------------

func TestNewVisionTool_StoresFetchConfig(t *testing.T) {
	tool := NewVisionTool("TestAgent/1.0", 5*time.Second)
	assert.Equal(t, "TestAgent/1.0", tool.fetchUserAgent)
	assert.Equal(t, 5*time.Second, tool.fetchTimeout)
}

// --- metrics assertion matrix -----------------------------------------------

// chatCtx builds a context whose request ID embeds chatID, so metric tuples
// land on the numeric chat label instead of "unknown".
func chatCtx(t *testing.T, chatID int64) context.Context {
	t.Helper()
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(context.Background(), requestID)
}

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, "vision_analyze", result))
}

// sumVisionAnalyzeCalls sums every tool_calls_total sample whose tool label
// is vision_analyze, across all chat_id and result values.
func sumVisionAnalyzeCalls(t *testing.T) float64 {
	t.Helper()
	mfs, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != "tool_calls_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "tool" && lp.GetValue() == "vision_analyze" {
					sum += m.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

// TestVisionTool_MetricIncrements drives the instrumented Call through the
// seam-mocked success path and the parse-failure path, asserting each
// invocation increments metrics.ToolCallsTotal exactly once with the exact
// expected label tuple. Every subtest uses before/after deltas because all
// subtests share the process-global registry; the per-tool whole-vector sum
// guards against double counting.
func TestVisionTool_MetricIncrements(t *testing.T) {
	ctx := chatCtx(t, 123456)

	t.Run("seam-mocked answer", func(t *testing.T) {
		inside := writeTestImage(t)

		origAnalyze := analyzeImage
		analyzeImage = func(context.Context, []byte, string) (string, error) { return "a matrix cat", nil }
		t.Cleanup(func() { analyzeImage = origAnalyze })

		input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)

		beforeTuple := tupleValue("123456", "analyzed")
		beforeAll := sumVisionAnalyzeCalls(t)

		out, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(ctx, input)

		require.NoError(t, err)
		assert.Equal(t, "a matrix cat", out)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "analyzed"))
		assert.Equal(t, beforeAll+1, sumVisionAnalyzeCalls(t), "exactly one increment per invocation")
	})

	t.Run("malformed JSON", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "error")
		beforeAll := sumVisionAnalyzeCalls(t)

		_, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(ctx, "not json")

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "error"))
		assert.Equal(t, beforeAll+1, sumVisionAnalyzeCalls(t), "exactly one increment per invocation")
	})

	t.Run("sentinel: bare-context malformed JSON", func(t *testing.T) {
		beforeTuple := tupleValue("unknown", "error")
		beforeAll := sumVisionAnalyzeCalls(t)

		_, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(context.Background(), "not json")

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "error"))
		assert.Equal(t, beforeAll+1, sumVisionAnalyzeCalls(t), "exactly one increment per invocation")
	})
}

// generateJPEG creates a small synthetic JPEG in memory.
func generateJPEG(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 50, 50))
	for y := range 50 {
		for x := range 50 {
			img.Set(x, y, color.RGBA{R: uint8(x % 256), G: uint8(y % 256), B: 128, A: 255})
		}
	}
	var buf bytes.Buffer
	require.NoError(t, jpeg.Encode(&buf, img, &jpeg.Options{Quality: 90}))
	return buf.Bytes()
}

func writeTestImage(t *testing.T) string {
	t.Helper()
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })
	inside := filepath.Join(tmp, "ok.jpg")
	require.NoError(t, os.WriteFile(inside, generateJPEG(t), 0o600))
	return inside
}
