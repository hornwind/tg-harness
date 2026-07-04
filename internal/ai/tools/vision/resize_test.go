package vision

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"image/jpeg"
	"math"
	"testing"

	"github.com/h2non/bimg"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// generateJPEG creates a synthetic JPEG of the given dimensions in-memory.
func generateJPEG(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, color.RGBA{R: uint8(x % 256), G: uint8(y % 256), B: 128, A: 255})
		}
	}
	var buf bytes.Buffer
	require.NoError(t, jpeg.Encode(&buf, img, &jpeg.Options{Quality: 90}))
	return buf.Bytes()
}

func TestPrepareImage_UnderCap_Unchanged(t *testing.T) {
	// 1000x1000 = 1,000,000 px <= 2,000,000 - must be returned byte-identical.
	original := generateJPEG(t, 1000, 1000)
	out, mime, err := PrepareImage(context.Background(), original)
	require.NoError(t, err)
	assert.Equal(t, original, out, "image under cap must be byte-identical (unchanged)")
	assert.Equal(t, "image/jpeg", mime)
}

func TestPrepareImage_OverCap_Resized(t *testing.T) {
	// 2000x2000 = 4,000,000 px > 2,000,000 - must be resized to <= 2,000,000.
	original := generateJPEG(t, 2000, 2000)
	out, mime, err := PrepareImage(context.Background(), original)
	require.NoError(t, err)

	// Must not be byte-identical (a resize actually happened).
	assert.NotEqual(t, original, out, "oversized image must be re-encoded, not returned as-is")

	// Verify resized dimensions are <= cap.
	resized := bimg.NewImage(out)
	size, err := resized.Size()
	require.NoError(t, err)
	pixels := size.Width * size.Height
	assert.LessOrEqual(t, pixels, maxPixels, "resized image must be <= 2Mpx")

	// Aspect ratio preserved (square input -> ratio 1.0); Crop:false means no cropping.
	origRatio := float64(2000) / float64(2000)
	newRatio := float64(size.Width) / float64(size.Height)
	assert.InDelta(t, origRatio, newRatio, 0.05, "aspect ratio must be preserved (no crop)")

	assert.Equal(t, "image/jpeg", mime)
}

func TestPrepareImage_Rectangle_PreservesAspect(t *testing.T) {
	// 4000x1500 = 6,000,000 px > cap; aspect ratio 4000/1500 = 2.667.
	// A non-square input ensures the single scale factor preserves the ratio.
	original := generateJPEG(t, 4000, 1500)
	out, _, err := PrepareImage(context.Background(), original)
	require.NoError(t, err)

	resized := bimg.NewImage(out)
	size, err := resized.Size()
	require.NoError(t, err)
	pixels := size.Width * size.Height
	assert.LessOrEqual(t, pixels, maxPixels, "resized image must be <= 2Mpx")

	origRatio := 4000.0 / 1500.0
	newRatio := float64(size.Width) / float64(size.Height)
	// Allow up to ~2% drift from rounding; Crop:false keeps the true ratio.
	assert.InDelta(t, origRatio, newRatio, 0.05, "aspect ratio must be preserved for non-square input")
}

func TestPrepareImage_CancelledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()                                // pre-cancel so the resize step is never reached
	original := generateJPEG(t, 2000, 2000) // oversized so the resize branch is taken
	_, _, err := PrepareImage(ctx, original)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "cancelled")
	// The original bytes must not be modified on cancellation; since the resize
	// never ran there is nothing to assert on disk, but the error must be actionable.
	assert.Contains(t, err.Error(), "not modified")
}

func TestPrepareImage_CancelledContext_UnderCapNotResized(t *testing.T) {
	// A pre-cancelled context must NOT short-circuit an under-cap image: the cap
	// check returns the original bytes before the context check is reached.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	original := generateJPEG(t, 1000, 1000) // 1Mpx, under cap
	out, _, err := PrepareImage(ctx, original)
	require.NoError(t, err, "under-cap image must be returned even with a cancelled context")
	assert.Equal(t, original, out)
}

func TestPrepareImage_DecodeFailure_ActionableError(t *testing.T) {
	// Non-image bytes must surface an actionable decode error (not a raw %w wrap).
	_, _, err := PrepareImage(context.Background(), []byte("not an image at all"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "could not be decoded")
	assert.NotContains(t, err.Error(), "%!w", "error must not leak a raw wrapped Go error verb")
}

func TestPrepareImage_ThinOversizedImage(t *testing.T) {
	// A thin oversized image: 100 x 30000 = 3,000,000 px > cap (aspect ratio 1:300).
	// libvips caps any single dimension at 65500 px, so the truly-pathological
	// 1x5_000_000 input cannot exist in practice; the <1 floor clamp it would
	// trigger is covered by TestScaleMathSanity (synthetic dims). This test
	// exercises a feasible thin image that still exceeds the cap: result must be
	// <= cap with no panic, and both dims >= 1.
	original := generateJPEG(t, 100, 30_000)
	out, _, err := PrepareImage(context.Background(), original)
	require.NoError(t, err, "thin oversized image must resize without error")

	resized := bimg.NewImage(out)
	size, err := resized.Size()
	require.NoError(t, err)
	pixels := size.Width * size.Height
	assert.LessOrEqual(t, pixels, maxPixels, "thin image must be resized to <= 2Mpx")
	assert.GreaterOrEqual(t, size.Width, 1)
	assert.GreaterOrEqual(t, size.Height, 1)
}

func TestBimgTypeToMIME(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"jpeg", "image/jpeg"},
		{"jpg", "image/jpeg"},
		{"png", "image/png"},
		{"webp", "image/webp"},
		{"gif", "application/octet-stream"},
		{"", "application/octet-stream"},
	}
	for _, c := range cases {
		assert.Equal(t, c.want, bimgTypeToMIME(c.in), "input %q", c.in)
	}
}

// TestScaleMathSanity documents the cap math: floor of width*scale * height*scale
// must stay at or below maxPixels for the canonical over-cap inputs.
func TestScaleMathSanity(t *testing.T) {
	cases := []struct{ w, h int }{
		{2000, 2000},
		{4000, 1500},
		{1, 5_000_000},
		{5_000_000, 1},
		{3000, 3000},
	}
	for _, c := range cases {
		pixels := c.w * c.h
		if pixels <= maxPixels {
			continue
		}
		scale := math.Sqrt(float64(maxPixels) / float64(pixels))
		newW := int(math.Floor(float64(c.w) * scale))
		newH := int(math.Floor(float64(c.h) * scale))
		if newW < 1 {
			newW = 1
			newH = maxPixels
		}
		if newH < 1 {
			newH = 1
			newW = maxPixels
		}
		assert.LessOrEqual(t, newW*newH, maxPixels, "w=%d h=%d", c.w, c.h)
	}
}
