package vision

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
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

func TestValidateImage_NonImage_Rejected(t *testing.T) {
	_, err := ValidateImage([]byte("this is not an image, just plain text bytes"))
	require.Error(t, err)
	// Actionable: names the supported formats.
	assert.Contains(t, err.Error(), "not a valid")
	assert.Contains(t, err.Error(), "JPEG")
	assert.Contains(t, err.Error(), "PNG")
	assert.Contains(t, err.Error(), "WebP")
}

func TestValidateImage_Empty_Rejected(t *testing.T) {
	_, err := ValidateImage(nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a valid")
}

func TestValidateImage_UnsupportedFormatGIF_Rejected(t *testing.T) {
	gifBytes := generateGIF(t, 50, 50)
	_, err := ValidateImage(gifBytes)
	require.Error(t, err)
	// Must name the unsupported format and the allowed set.
	assert.Contains(t, err.Error(), "not supported")
	assert.Contains(t, err.Error(), "JPEG")
	assert.Contains(t, err.Error(), "PNG")
	assert.Contains(t, err.Error(), "WebP")
}

func TestValidateImage_JPEG_Accepted(t *testing.T) {
	jpg := generateJPEG(t, 50, 50) // helper in resize_test.go (same package)
	mime, err := ValidateImage(jpg)
	require.NoError(t, err)
	assert.Equal(t, "image/jpeg", mime)
}

// fakeVisionBackend is a stub visionBackend for tests: returns a fixed purpose
// and a non-nil stub LLM. Call's defensive nil-guard rejects a nil LLM, so the
// stub LLM must be non-nil even though the submission seam is mocked and the
// LLM is never actually called.
type fakeVisionBackend struct {
	purpose       models.ModelPurpose
	thinkingMode  llms.ThinkingMode
	contextLength int
}

func (f fakeVisionBackend) GetLLM() llms.Model              { return stubLLM{} }
func (f fakeVisionBackend) GetPurpose() models.ModelPurpose { return f.purpose }
func (f fakeVisionBackend) GetContextLength() int           { return f.contextLength }
func (f fakeVisionBackend) GetThinkingMode() llms.ThinkingMode {
	if f.thinkingMode == "" {
		return llms.ThinkingModeLow
	}
	return f.thinkingMode
}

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

func testImage(t *testing.T) []byte { t.Helper(); return generateJPEG(t, 50, 50) }

func TestAnalyze_CanceledContextDoesNotSubmit(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	withVisionSeeds(t, nil, nil,
		func(context.Context, *lightweight.Agent, *[]llms.MessageContent, []llms.CallOption) (*agentpool.AgentResult, error) {
			t.Fatal("canceled analysis must not submit an agent")
			return nil, context.Canceled
		})

	answer, err := Analyze(ctx, nil, "describe this image")

	assert.Empty(t, answer)
	require.ErrorIs(t, err, context.Canceled)
}

func TestAnalyze_InvalidImageError(t *testing.T) {
	answer, err := Analyze(context.Background(), []byte("not an image"), "describe this image")

	assert.Empty(t, answer)
	require.Error(t, err)
	invalid, ok := errors.AsType[*InvalidImageError](err)
	require.True(t, ok, "adapters must be able to distinguish decoding failures from model failures")
	require.Error(t, errors.Unwrap(invalid))
}

func TestAnalyze_ReturnsAnswerText(t *testing.T) {
	inside := testImage(t)

	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			return &agentpool.AgentResult{
				Response: &llms.ContentResponse{
					Choices: []*llms.ContentChoice{{Content: "a cat sitting on a mat"}},
				},
			}, nil
		})

	input := "describe this image"
	out, err := Analyze(context.Background(), inside, input)
	require.NoError(t, err)
	assert.Equal(t, "a cat sitting on a mat", out)
}

func TestAnalyze_MessageShape(t *testing.T) {
	inside := testImage(t)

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

	input := "what is this?"
	_, err := Analyze(context.Background(), inside, input)
	require.NoError(t, err)

	require.Len(t, capturedHistory, 1, "history must be a single message")
	assert.Equal(t, llms.ChatMessageTypeHuman, capturedHistory[0].Role)

	parts := capturedHistory[0].Parts
	require.Len(t, parts, 2, "Parts must hold the text then the image, in order")

	// Part 0: the caller's complete prompt, without a tool-specific prefix.
	txt, ok := parts[0].(llms.TextContent)
	require.True(t, ok, "part[0] must be TextContent")
	assert.Equal(t, "what is this?", txt.Text, "the shared analyzer uses the caller prompt verbatim")

	// Part 1: ImageURLContent with a data:<mime>;base64, URL.
	img, ok := parts[1].(llms.ImageURLContent)
	require.True(t, ok, "part[1] must be ImageURLContent")
	assert.True(t, strings.HasPrefix(img.URL, "data:image/jpeg;base64,"),
		"image URL must be a base64 data URL; got %q", img.URL)

	// The base64 payload must decode back to non-empty prepared image bytes.
	b64 := strings.TrimPrefix(img.URL, "data:image/jpeg;base64,")
	decoded, derr := base64.StdEncoding.DecodeString(b64)
	require.NoError(t, derr)
	assert.NotEmpty(t, decoded)
}

func TestVisionModelOptionsPin(t *testing.T) {
	inside := testImage(t)

	var capturedOpts []llms.CallOption
	backend := fakeVisionBackend{purpose: models.ModelPurposeVision, thinkingMode: llms.ThinkingModeHigh}
	withVisionSeeds(t, backend, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			capturedOpts = llmOpts
			return &agentpool.AgentResult{
				Response: &llms.ContentResponse{
					Choices: []*llms.ContentChoice{{Content: "ok"}},
				},
			}, nil
		})

	input := "describe this image"
	_, err := Analyze(context.Background(), inside, input)
	require.NoError(t, err)

	// The vision call carries exactly four options (WithThinkingBudget +
	// WithReturnThinking + WithThinkingMode + WithTools) and the tools option
	// exposes exactly one tool, the status reporter: long vision loops need
	// context-utilization warnings, but vision must not gain general tool
	// capabilities. CallOption is an opaque func, so the durable assertion is
	// the count plus the applied holder's tool list.
	require.Len(t, capturedOpts, 4, "vision llmOpts must be exactly [budget, return-thinking, mode, tools]")

	applied := &llms.CallOptions{}
	for _, opt := range capturedOpts {
		opt(applied)
	}
	require.Len(t, applied.Tools, 1, "vision exposes exactly one tool")
	assert.Equal(t, contextstatus.ToolName, applied.Tools[0].Function.Name)

	// The third option is the mode option and carries the backend's mode.
	third := &llms.CallOptions{}
	capturedOpts[2](third)
	cfg := llms.GetThinkingConfig(third)
	require.NotNil(t, cfg, "third option must be the thinking-mode option")
	assert.Equal(t, backend.GetThinkingMode(), cfg.Mode)
}

func TestAnalyze_NoVisionBackend_Error(t *testing.T) {
	inside := testImage(t)

	// Simulate GetBackendByPurpose's silent fallback: the seam returns a backend
	// whose purpose is NOT ModelPurposeVision. The MANDATORY purpose gate in
	// resolveVisionBackend is what production relies on; here we model the
	// outcome (the actionable error) directly at the seam.
	withVisionSeeds(t, nil, fmt.Errorf(
		"no vision model is configured: the resolved backend is not registered with purpose 'vision'. Register a backend with 'purpose: vision' in config and retry."),
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			t.Fatal("submit must not be called when backend resolution fails")
			panic("unreachable")
		})

	input := "describe this image"
	out, err := Analyze(context.Background(), inside, input)
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "no vision model")
}

func TestAnalyze_NilLLM_Error(t *testing.T) {
	inside := testImage(t)

	// Simulate a misconfigured vision backend: purpose is correct but GetLLM()
	// returns nil. Call's defensive nil-guard must fail closed with an
	// actionable error and must NOT reach the submission seam.
	backend := nilLLMVisionBackend{}
	withVisionSeeds(t, backend, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			t.Fatal("submit must not be called when backend.GetLLM() is nil")
			panic("unreachable")
		})

	input := "describe this image"
	out, err := Analyze(context.Background(), inside, input)
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "no LLM configured")
}

// nilLLMVisionBackend is a visionBackend whose purpose is correct (Vision) but
// whose GetLLM() returns nil - the misconfiguration TestCall_NilLLM_Error
// exercises.
type nilLLMVisionBackend struct{}

func (nilLLMVisionBackend) GetLLM() llms.Model                 { return nil }
func (nilLLMVisionBackend) GetPurpose() models.ModelPurpose    { return models.ModelPurposeVision }
func (nilLLMVisionBackend) GetThinkingMode() llms.ThinkingMode { return llms.ThinkingModeLow }
func (nilLLMVisionBackend) GetContextLength() int              { return 0 }

func TestAnalyze_EmptyAnswer_Error(t *testing.T) {
	inside := testImage(t)

	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			return &agentpool.AgentResult{
				Response: &llms.ContentResponse{
					Choices: []*llms.ContentChoice{{Content: ""}},
				},
			}, nil
		})

	input := "describe this image"
	out, err := Analyze(context.Background(), inside, input)
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "empty analysis")
}

func TestAnalyze_SubmissionError_Actionable(t *testing.T) {
	inside := testImage(t)

	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			return nil, fmt.Errorf("pool stopped")
		})

	input := "describe this image"
	out, err := Analyze(context.Background(), inside, input)
	require.Error(t, err)
	assert.Empty(t, out)
	// Actionable: names the operation, the cause, and what to do.
	assert.Contains(t, err.Error(), "vision model call failed")
	assert.Contains(t, err.Error(), "pool stopped")
	assert.Contains(t, err.Error(), "Retry")
}

func TestAnalyze_ResultError_Actionable(t *testing.T) {
	inside := testImage(t)

	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			return &agentpool.AgentResult{
				Response: nil,
				Error:    fmt.Errorf("upstream 500"),
			}, nil
		})

	input := "describe this image"
	out, err := Analyze(context.Background(), inside, input)
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "vision model returned an error")
	assert.Contains(t, err.Error(), "upstream 500")
}

func TestAnalyze_NoChoices_Error(t *testing.T) {
	inside := testImage(t)

	withVisionSeeds(t, fakeVisionBackend{purpose: models.ModelPurposeVision}, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			return &agentpool.AgentResult{
				Response: &llms.ContentResponse{Choices: nil},
			}, nil
		})

	input := "describe this image"
	_, err := Analyze(context.Background(), inside, input)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "no response")
}

// TestCall_SingleSubmission verifies the single-call exit: SubmitSync is invoked
// exactly once (no retry/loop in the tool itself; the tool does NOT loop on
// errors per Decision 3).
func TestAnalyze_SingleSubmission(t *testing.T) {
	inside := testImage(t)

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

	input := "describe this image"
	_, err := Analyze(context.Background(), inside, input)
	require.NoError(t, err)
	assert.Equal(t, 1, calls, "SubmitSync must be called exactly once")
}
