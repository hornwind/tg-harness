package imagegeneration

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDefaultAPIEndpoint(t *testing.T) {
	expected := "http://localhost:5000"
	assert.Equal(t, expected, DefaultAPIEndpoint, "DefaultAPIEndpoint should match expected value")
}

func TestDefaultImagesDir(t *testing.T) {
	expected := "./images"
	assert.Equal(t, expected, DefaultImagesDir, "DefaultImagesDir should match expected value")
}

func TestDefaultGenerateTimeout(t *testing.T) {
	expected := 20 * time.Minute
	assert.Equal(t, expected, DefaultGenerateTimeout, "DefaultGenerateTimeout should be 20 minutes")
	assert.True(t, DefaultGenerateTimeout > 0, "DefaultGenerateTimeout should be positive")
}

func TestDefaultHealthTimeout(t *testing.T) {
	expected := 5 * time.Second
	assert.Equal(t, expected, DefaultHealthTimeout, "DefaultHealthTimeout should be 5 seconds")
	assert.True(t, DefaultHealthTimeout > 0, "DefaultHealthTimeout should be positive")
}

func TestAllowedAspectRatios(t *testing.T) {
	require.NotNil(t, AllowedAspectRatios, "AllowedAspectRatios should not be nil")

	expectedRatios := []string{"9:16", "4:5", "1:1", "4:3", "3:2", "16:9", "21:9"}

	// Check length
	assert.Equal(t, len(expectedRatios), len(AllowedAspectRatios),
		"AllowedAspectRatios should contain exactly 7 aspect ratios")

	// Check each expected ratio is present
	for _, expected := range expectedRatios {
		found := false
		for _, actual := range AllowedAspectRatios {
			if actual == expected {
				found = true
				break
			}
		}
		assert.True(t, found, "AllowedAspectRatios should contain %s", expected)
	}
}

func TestAllowedAspectRatiosOrder(t *testing.T) {
	// Verify the specific order of aspect ratios
	expectedOrder := []string{"9:16", "4:5", "1:1", "4:3", "3:2", "16:9", "21:9"}

	for i, expected := range expectedOrder {
		assert.Equal(t, expected, AllowedAspectRatios[i],
			"Aspect ratio at index %d should be %s", i, expected)
	}
}
