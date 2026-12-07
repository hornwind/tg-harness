package vision

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	imagevision "github.com/hornwind/tg-harness/internal/ai/vision"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCall_ForwardsScopedImageAndToolPrompt(t *testing.T) {
	path := writeTestImage(t)
	original := analyzeImage
	analyzeImage = func(_ context.Context, image []byte, prompt string) (string, error) {
		assert.Equal(t, generateJPEG(t), image)
		assert.Equal(t, "Fully describe and explain everything about this image, then answer the following question: what is this?", prompt)
		return "a cat", nil
	}
	t.Cleanup(func() { analyzeImage = original })
	result, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(context.Background(), fmt.Sprintf(`{"image_path":%q,"question":"what is this?"}`, path))
	require.NoError(t, err)
	assert.Equal(t, "a cat", result)
}

func TestCall_URLAnalysisErrors(t *testing.T) {
	originalFetch, originalAnalyze, originalCap := fetchImageFromURL, analyzeImage, maxDownloadBytes
	t.Cleanup(func() {
		fetchImageFromURL, analyzeImage, maxDownloadBytes = originalFetch, originalAnalyze, originalCap
	})
	input := `{"image_url":"https://example.com/image","question":"describe this image"}`
	tool := NewVisionTool(defaultTestUA, defaultTestTimeout)

	t.Run("successful image is passed to the shared analyzer", func(t *testing.T) {
		image := generateJPEG(t)
		fetchImageFromURL = func(url, ua string, timeout time.Duration) ([]byte, string, error) {
			assert.Equal(t, "https://example.com/image", url)
			assert.Equal(t, defaultTestUA, ua)
			assert.Equal(t, defaultTestTimeout, timeout)
			return image, "image/jpeg", nil
		}
		analyzeImage = func(_ context.Context, data []byte, prompt string) (string, error) {
			assert.Equal(t, image, data)
			assert.Contains(t, prompt, "describe this image")
			return "a sunset", nil
		}
		result, err := tool.Call(context.Background(), input)
		require.NoError(t, err)
		assert.Equal(t, "a sunset", result)
	})
	t.Run("fetch failure never calls the analyzer", func(t *testing.T) {
		fetchImageFromURL = func(string, string, time.Duration) ([]byte, string, error) {
			return nil, "", fmt.Errorf("download failed: HTTP 503")
		}
		analyzeImage = func(context.Context, []byte, string) (string, error) {
			t.Fatal("analyzer called after download failure")
			return "", nil
		}
		_, err := tool.Call(context.Background(), input)
		require.ErrorContains(t, err, "download failed: HTTP 503")
	})
	t.Run("decode errors retain content type and near-cap advice", func(t *testing.T) {
		analyzeImage = imagevision.Analyze
		for _, test := range []struct {
			name    string
			size    int
			nearCap bool
		}{{"small corrupt image", 20, false}, {"near cap", 950, true}} {
			t.Run(test.name, func(t *testing.T) {
				maxDownloadBytes = 1000
				fetchImageFromURL = func(string, string, time.Duration) ([]byte, string, error) {
					return make([]byte, test.size), "text/html", nil
				}
				_, err := tool.Call(context.Background(), input)
				require.ErrorContains(t, err, "could not be decoded")
				assert.Contains(t, err.Error(), "text/html")
				assert.Equal(t, test.nearCap, strings.Contains(err.Error(), "size cap"))
			})
		}
	})
	t.Run("model errors are not mislabeled as image errors", func(t *testing.T) {
		fetchImageFromURL = func(string, string, time.Duration) ([]byte, string, error) {
			return generateJPEG(t), "image/jpeg", nil
		}
		analyzeImage = func(context.Context, []byte, string) (string, error) {
			return "", fmt.Errorf("the vision model call failed during submission: pool stopped. Retry")
		}
		_, err := tool.Call(context.Background(), input)
		require.ErrorContains(t, err, "pool stopped")
		assert.NotContains(t, err.Error(), "could not be decoded")
		assert.NotContains(t, err.Error(), "Content-Type")
	})
}
