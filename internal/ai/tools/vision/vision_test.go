package vision

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	llms "github.com/tmc/langchaingo/llms"
)

// generateGIF creates a synthetic GIF in-memory (for the unsupported-format test).
func generateGIF(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, color.RGBA{R: uint8(x % 256), G: uint8(y % 256), B: 64, A: 255})
		}
	}
	var buf bytes.Buffer
	require.NoError(t, gif.Encode(&buf, img, &gif.Options{NumColors: 64}))
	return buf.Bytes()
}

// --- Name / Description / Schema -------------------------------------------

func TestName(t *testing.T) {
	tool := NewVisionTool()
	assert.Equal(t, "vision_analyze", tool.Name())
}

func TestDescription_FRV1Verbatim(t *testing.T) {
	tool := NewVisionTool()
	desc := tool.Description()
	// FR-1 verbatim anchor: must contain the approved phrasing. Asserting key
	// substrings (not full equality) keeps the test robust to incidental
	// whitespace while still guarding the contract.
	for _, want := range []string{
		"Analyze a local image with the vision model",
		"`<list_of_images>`",
		"./images",
		"image_path",
		"describe this image",
	} {
		assert.Contains(t, desc, want, "description must contain FR-1 verbatim text")
	}
}

func TestGetOpenAISchema_RequiredStringParams(t *testing.T) {
	tool := NewVisionTool()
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
	assert.ElementsMatch(t, []string{"image_path", "question"}, required)
}

func TestHasRequestScopedState(t *testing.T) {
	assert.False(t, NewVisionTool().HasRequestScopedState())
}

// --- ValidateParameters -----------------------------------------------------

func TestValidateParameters_NilMap(t *testing.T) {
	err := NewVisionTool().ValidateParameters(nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "image_path")
}

func TestValidateParameters_MissingImagePath(t *testing.T) {
	err := NewVisionTool().ValidateParameters(map[string]interface{}{"question": "describe"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "image_path")
}

func TestValidateParameters_MissingQuestion(t *testing.T) {
	err := NewVisionTool().ValidateParameters(map[string]interface{}{"image_path": "./images/x.jpg"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "question")
}

func TestValidateParameters_EmptyImagePath(t *testing.T) {
	err := NewVisionTool().ValidateParameters(map[string]interface{}{
		"image_path": "   ",
		"question":   "describe",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "image_path")
}

func TestValidateParameters_EmptyQuestion(t *testing.T) {
	err := NewVisionTool().ValidateParameters(map[string]interface{}{
		"image_path": "./images/x.jpg",
		"question":   "",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "question")
}

func TestValidateParameters_WrongType(t *testing.T) {
	err := NewVisionTool().ValidateParameters(map[string]interface{}{
		"image_path": 123,
		"question":   "describe",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "string")
}

func TestValidateParameters_Valid(t *testing.T) {
	err := NewVisionTool().ValidateParameters(map[string]interface{}{
		"image_path": "./images/x.jpg",
		"question":   "describe this image",
	})
	assert.NoError(t, err)
}

// --- scopeImagePath (SEC-1 security boundary) ------------------------------
//
// imagesDir is a package var; the scoping tests override it with a t.TempDir()
// fixture so the security control can be unit-tested without a real ./images
// under the test CWD. Each test saves and restores the original value.

func TestScopeImagePath_OutsideAbsolute_Rejected(t *testing.T) {
	_, err := scopeImagePath("/etc/passwd")
	require.Error(t, err)
	// Must name the directory constraint so the model knows what IS allowed.
	assert.Contains(t, err.Error(), imagesDir)
}

func TestScopeImagePath_Traversal_Rejected(t *testing.T) {
	_, err := scopeImagePath("./images/../../etc/passwd")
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

	_, err := scopeImagePath(link)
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

	resolved, err := scopeImagePath(inside)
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
	resolved, err := scopeImagePath("ok.jpg")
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

// --- validateImage ---------------------------------------------------------

func TestValidateImage_NonImage_Rejected(t *testing.T) {
	_, err := validateImage([]byte("this is not an image, just plain text bytes"))
	require.Error(t, err)
	// Actionable: names the supported formats.
	assert.Contains(t, err.Error(), "not a valid")
	assert.Contains(t, err.Error(), "JPEG")
	assert.Contains(t, err.Error(), "PNG")
	assert.Contains(t, err.Error(), "WebP")
}

func TestValidateImage_Empty_Rejected(t *testing.T) {
	_, err := validateImage(nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a valid")
}

func TestValidateImage_UnsupportedFormatGIF_Rejected(t *testing.T) {
	gifBytes := generateGIF(t, 50, 50)
	_, err := validateImage(gifBytes)
	require.Error(t, err)
	// Must name the unsupported format and the allowed set.
	assert.Contains(t, err.Error(), "not supported")
	assert.Contains(t, err.Error(), "JPEG")
	assert.Contains(t, err.Error(), "PNG")
	assert.Contains(t, err.Error(), "WebP")
}

func TestValidateImage_JPEG_Accepted(t *testing.T) {
	jpg := generateJPEG(t, 50, 50) // helper in resize_test.go (same package)
	mime, err := validateImage(jpg)
	require.NoError(t, err)
	assert.Equal(t, "image/jpeg", mime)
}

// --- Call stub (steps 1-4) -------------------------------------------------

func TestCall_InvalidJSON(t *testing.T) {
	_, err := NewVisionTool().Call(context.Background(), "not json")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid parameters")
}

func TestCall_MissingParam(t *testing.T) {
	_, err := NewVisionTool().Call(context.Background(), `{"question":"describe"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "image_path")
}

func TestCall_PathOutsideScope_Rejected(t *testing.T) {
	_, err := NewVisionTool().Call(context.Background(),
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

	jpg := generateJPEG(t, 50, 50)
	inside := filepath.Join(tmp, "ok.jpg")
	require.NoError(t, os.WriteFile(inside, jpg, 0o600))

	origResolve := resolveVisionBackend
	resolveVisionBackend = func() (visionBackend, error) {
		return nil, fmt.Errorf(
			"no vision model is configured: the resolved backend is not registered with purpose 'vision'. Register a backend with 'purpose: vision' in config and retry.",
		)
	}
	t.Cleanup(func() { resolveVisionBackend = origResolve })

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	out, err := NewVisionTool().Call(context.Background(), input)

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
	_, err := NewVisionTool().Call(context.Background(), input)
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
	_, err := NewVisionTool().Call(context.Background(), input)
	require.Error(t, err)
	// Actionable "file not found" naming the directory constraint.
	assert.Contains(t, err.Error(), "not found")
	assert.Contains(t, err.Error(), imagesDir)
}

// --- TASK-004: vision-LLM call (steps 5-9) ---------------------------------
//
// These tests exercise Call's steps 5-9 via the package-level seams
// (resolveVisionBackend, submitVisionTask). The seams let us mock the backend
// resolution and the agent submission without touching the project's global
// singletons (core.GetBackendRegistry, agentpool.GetManager) or calling a real
// LLM (project memory: no-real-llm-tests). The real seams are saved/restored
// per-test via t.Cleanup.

// fakeVisionBackend is a stub visionBackend for tests: returns a fixed purpose
// and a non-nil stub LLM. Call's defensive nil-guard rejects a nil LLM, so the
// stub LLM must be non-nil even though the submission seam is mocked and the
// LLM is never actually called.
type fakeVisionBackend struct {
	purpose models.ModelPurpose
}

func (f fakeVisionBackend) GetLLM() llms.Model              { return stubLLM{} }
func (f fakeVisionBackend) GetPurpose() models.ModelPurpose { return f.purpose }

// stubLLM is a non-nil llms.Model stub; its methods are never invoked because
// submitVisionTask is mocked in every test. It exists solely to satisfy
// Call's nil-guard on backend.GetLLM().
type stubLLM struct{}

func (stubLLM) GenerateContent(context.Context, []llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
	panic("stubLLM.GenerateContent must never be called: submitVisionTask is mocked")
}
func (stubLLM) Call(context.Context, string, ...llms.CallOption) (string, error) {
	panic("stubLLM.Call must never be called: submitVisionTask is mocked")
}

// withVisionSeeds overrides the two package-level seams for the duration of the
// test, restoring them on cleanup. Returns the submitFn so each test can close
// over its own capture variables.
func withVisionSeeds(t *testing.T, backend visionBackend, backendErr error,
	submit func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error)) {
	t.Helper()
	origResolve := resolveVisionBackend
	origSubmit := submitVisionTask
	resolveVisionBackend = func() (visionBackend, error) { return backend, backendErr }
	submitVisionTask = submit
	t.Cleanup(func() {
		resolveVisionBackend = origResolve
		submitVisionTask = origSubmit
	})
}

// writeTestImage writes a small JPEG into a temp imagesDir and returns its path.
func writeTestImage(t *testing.T) string {
	t.Helper()
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })
	inside := filepath.Join(tmp, "ok.jpg")
	require.NoError(t, os.WriteFile(inside, generateJPEG(t, 50, 50), 0o600))
	return inside
}

func TestCall_ReturnsAnswerText(t *testing.T) {
	inside := writeTestImage(t)

	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			return &agentpool.AgentResult{
				Response: &llms.ContentResponse{
					Choices: []*llms.ContentChoice{{Content: "a cat sitting on a mat"}},
				},
			}, nil
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	out, err := NewVisionTool().Call(context.Background(), input)
	require.NoError(t, err)
	assert.Equal(t, "a cat sitting on a mat", out)
}

func TestCall_MessageShape(t *testing.T) {
	inside := writeTestImage(t)

	var capturedHistory []llms.MessageContent
	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			capturedHistory = *history
			return &agentpool.AgentResult{
				Response: &llms.ContentResponse{
					Choices: []*llms.ContentChoice{{Content: "ok"}},
				},
			}, nil
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"what is this?"}`, inside)
	_, err := NewVisionTool().Call(context.Background(), input)
	require.NoError(t, err)

	require.Len(t, capturedHistory, 1, "history must be a single message")
	assert.Equal(t, llms.ChatMessageTypeHuman, capturedHistory[0].Role)

	parts := capturedHistory[0].Parts
	require.Len(t, parts, 2, "Parts must hold the text then the image, in order")

	// Part 0: TextContent with the comprehensive-describe prompt + question.
	txt, ok := parts[0].(llms.TextContent)
	require.True(t, ok, "part[0] must be TextContent")
	assert.Contains(t, txt.Text, "Fully describe and explain everything about this image")
	assert.Contains(t, txt.Text, "what is this?")

	// Part 1: ImageURLContent with a data:<mime>;base64, URL.
	img, ok := parts[1].(llms.ImageURLContent)
	require.True(t, ok, "part[1] must be ImageURLContent")
	assert.True(t, strings.HasPrefix(img.URL, "data:image/jpeg;base64,"),
		"image URL must be a base64 data URL; got %q", img.URL)

	// The base64 payload must decode back to non-empty bytes (PrepareImage output).
	b64 := strings.TrimPrefix(img.URL, "data:image/jpeg;base64,")
	decoded, derr := base64.StdEncoding.DecodeString(b64)
	require.NoError(t, derr)
	assert.NotEmpty(t, decoded)
}

func TestCall_LLMOpts_HasReturnThinking_NoTools(t *testing.T) {
	inside := writeTestImage(t)

	var capturedOpts []llms.CallOption
	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			capturedOpts = llmOpts
			return &agentpool.AgentResult{
				Response: &llms.ContentResponse{
					Choices: []*llms.ContentChoice{{Content: "ok"}},
				},
			}, nil
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	_, err := NewVisionTool().Call(context.Background(), input)
	require.NoError(t, err)

	// The vision call carries exactly two options (WithThinkingBudget +
	// WithReturnThinking) and NO WithTools (the contract: pure description,
	// no tool loop). CallOption is an opaque func, so the durable assertion is
	// the count: agenttool.Call uses 3 (adds WithTools); vision uses 2.
	require.Len(t, capturedOpts, 2, "vision llmOpts must be exactly [budget, return-thinking] (no WithTools)")
}

func TestCall_NoVisionBackend_Error(t *testing.T) {
	inside := writeTestImage(t)

	// Simulate GetBackendByPurpose's silent fallback: the seam returns a backend
	// whose purpose is NOT ModelPurposeVision. The MANDATORY purpose gate in
	// resolveVisionBackend is what production relies on; here we model the
	// outcome (the actionable error) directly at the seam.
	withVisionSeeds(t, nil, fmt.Errorf(
		"no vision model is configured: the resolved backend is not registered with purpose 'vision'. Register a backend with 'purpose: vision' in config and retry."),
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			t.Fatal("submit must not be called when backend resolution fails")
			return nil, nil
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	out, err := NewVisionTool().Call(context.Background(), input)
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "no vision model")
}

func TestCall_NilLLM_Error(t *testing.T) {
	inside := writeTestImage(t)

	// Simulate a misconfigured vision backend: purpose is correct but GetLLM()
	// returns nil. Call's defensive nil-guard must fail closed with an
	// actionable error and must NOT reach the submission seam.
	backend := nilLLMVisionBackend{}
	withVisionSeeds(t, backend, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			t.Fatal("submit must not be called when backend.GetLLM() is nil")
			return nil, nil
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	out, err := NewVisionTool().Call(context.Background(), input)
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "no LLM configured")
}

// nilLLMVisionBackend is a visionBackend whose purpose is correct (Vision) but
// whose GetLLM() returns nil - the misconfiguration TestCall_NilLLM_Error
// exercises.
type nilLLMVisionBackend struct{}

func (nilLLMVisionBackend) GetLLM() llms.Model              { return nil }
func (nilLLMVisionBackend) GetPurpose() models.ModelPurpose { return models.ModelPurposeVision }

func TestCall_EmptyAnswer_Error(t *testing.T) {
	inside := writeTestImage(t)

	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			return &agentpool.AgentResult{
				Response: &llms.ContentResponse{
					Choices: []*llms.ContentChoice{{Content: ""}},
				},
			}, nil
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	out, err := NewVisionTool().Call(context.Background(), input)
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "empty analysis")
}

func TestCall_SubmissionError_Actionable(t *testing.T) {
	inside := writeTestImage(t)

	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			return nil, fmt.Errorf("pool stopped")
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	out, err := NewVisionTool().Call(context.Background(), input)
	require.Error(t, err)
	assert.Empty(t, out)
	// Actionable: names the operation, the cause, and what to do.
	assert.Contains(t, err.Error(), "vision model call failed")
	assert.Contains(t, err.Error(), "pool stopped")
	assert.Contains(t, err.Error(), "Retry")
}

func TestCall_ResultError_Actionable(t *testing.T) {
	inside := writeTestImage(t)

	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			return &agentpool.AgentResult{
				Response: nil,
				Error:    fmt.Errorf("upstream 500"),
			}, nil
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	out, err := NewVisionTool().Call(context.Background(), input)
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "vision model returned an error")
	assert.Contains(t, err.Error(), "upstream 500")
}

func TestCall_NoChoices_Error(t *testing.T) {
	inside := writeTestImage(t)

	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			return &agentpool.AgentResult{
				Response: &llms.ContentResponse{Choices: nil},
			}, nil
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	_, err := NewVisionTool().Call(context.Background(), input)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "no response")
}

// TestCall_SingleSubmission verifies the single-call exit: SubmitSync is invoked
// exactly once (no retry/loop in the tool itself; the tool does NOT loop on
// errors per Decision 3).
func TestCall_SingleSubmission(t *testing.T) {
	inside := writeTestImage(t)

	calls := 0
	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			calls++
			return &agentpool.AgentResult{
				Response: &llms.ContentResponse{
					Choices: []*llms.ContentChoice{{Content: "done"}},
				},
			}, nil
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	_, err := NewVisionTool().Call(context.Background(), input)
	require.NoError(t, err)
	assert.Equal(t, 1, calls, "SubmitSync must be called exactly once")
}
