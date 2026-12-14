package imagegeneration

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCentralizedDefaults(t *testing.T) {
	assert.Equal(t, "./images", DefaultImagesDir)
	assert.Equal(t, 30*time.Minute, DefaultGenerateTimeout, "the per-attempt deadline is 30 minutes")
	assert.Equal(t, 1, MinImageCount)
	assert.Equal(t, 4, MaxImageCount)
	assert.Equal(t, 1, DefaultImageCount)
	assert.Equal(t, "auto", DefaultAspectRatio)
	assert.Equal(t, 16384, MaxCombinedPromptLength)
	assert.Equal(t, 32<<20, MaxDecodedImageBytes)
}

func TestAllowedAspectRatios(t *testing.T) {
	expected := []string{"auto", "9:16", "4:5", "1:1", "4:3", "3:2", "16:9", "21:9"}
	require.Equal(t, expected, AllowedAspectRatios)
}

func TestSizeForAspectRatio(t *testing.T) {
	tests := []struct {
		ratio string
		want  string
		ok    bool
	}{
		{ratio: "auto"},
		{ratio: ""},
		{ratio: "unknown"},
		{ratio: "1:1", want: "1024x1024", ok: true},
		{ratio: "4:3", want: "1152x864", ok: true},
		{ratio: "3:2", want: "1248x832", ok: true},
		{ratio: "16:9", want: "1344x768", ok: true},
		{ratio: "21:9", want: "1792x768", ok: true},
		{ratio: "4:5", want: "896x1120", ok: true},
		{ratio: "9:16", want: "768x1344", ok: true},
	}
	for _, tt := range tests {
		t.Run(tt.ratio, func(t *testing.T) {
			size, ok := sizeForAspectRatio(tt.ratio)
			assert.Equal(t, tt.ok, ok)
			assert.Equal(t, tt.want, size)
		})
	}
}

func TestSupportsNegativePrompt(t *testing.T) {
	tests := []struct {
		model string
		want  bool
	}{
		{model: "qwen-image-3.0", want: true},
		{model: "qwen-image-3.0-pro", want: true},
		{model: "qwen-image-2.1-pro", want: false},
		{model: "qwen-image-2.1-turbo", want: false},
		{model: "Qwen-Image-3.0", want: true},
		{model: "generic-model", want: true},
		{model: "", want: true},
	}
	for _, tt := range tests {
		t.Run(tt.model, func(t *testing.T) {
			assert.Equal(t, tt.want, supportsNegativePrompt(tt.model))
		})
	}
}
