package vision

import (
	"context"
	"fmt"
	"math"

	"github.com/h2non/bimg"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// maxPixels is the 2-megapixel cap; images above this are resized down to
// <= maxPixels aspect-preserving. Package var per spec Decision 7 (no config;
// auditable in one place).
const maxPixels = 2_000_000

// resizeQuality is the re-encode quality for resized images (Decision Q10).
const resizeQuality = 85

// PrepareImage caps the image pixel count at maxPixels (2 megapixels).
// If the image is at or under the cap, the original bytes are returned unchanged.
// If it exceeds the cap, it is resized aspect-preserving (no cropping) to <= maxPixels,
// re-encoded in the detected format at quality 85, and the resized bytes are returned.
// The on-disk file is NEVER modified - resize is purely in-memory.
//
// Context handling: bimg/libvips is not context-aware, so a resize already in flight
// cannot be interrupted. ctx.Err() is checked BEFORE entering the resize; if the
// context is already done, an actionable error is returned without resizing.
//
// Parameters:
//   - ctx: checked for cancellation before the resize step (best-effort; see note)
//   - imgBytes: the original image bytes (must be a valid decodable image;
//     validation is the caller's responsibility, but a decode failure here is
//     surfaced as an actionable error)
//
// Returns:
//   - bytes: the (possibly resized) image bytes
//   - mime: the detected MIME type (e.g. "image/jpeg")
//   - error: actionable error if decode fails, resize fails, or context is cancelled
func PrepareImage(ctx context.Context, imgBytes []byte) (bytes []byte, mime string, err error) {
	log := logging.GetLogger().WithString("component", "vision-resize")

	img := bimg.NewImage(imgBytes)

	// Step 1: read dimensions.
	size, err := img.Size()
	if err != nil {
		return nil, "", fmt.Errorf(
			"failed to read image dimensions during resize: the image could not be decoded (it may be corrupt or an unsupported format). Original error: %s",
			err.Error(),
		)
	}
	width := size.Width
	height := size.Height
	pixels := width * height

	// Detect format/MIME for re-encoding. Image.Type() is a human-readable string
	// ("jpeg"/"png"/"webp"); bimg.DetermineImageType returns the typed enum
	// (bimg.JPEG etc.) required by bimg.Options.Type.
	imgTypeName := img.Type()
	imgType := bimg.DetermineImageType(imgBytes)
	mime = bimgTypeToMIME(imgTypeName)

	log.WithInt("width", width).WithInt("height", height).
		WithInt("pixels", pixels).WithString("mime", mime).
		Debug("image dimensions read")

	// Step 2: if at or under cap, return original bytes unchanged.
	if pixels <= maxPixels {
		log.Debug("image within cap, returning original bytes unchanged")
		return imgBytes, mime, nil
	}

	// Step 3: compute scale (aspect-preserving). A single scale factor applied to
	// both dimensions preserves the aspect ratio; floor keeps the result <= cap.
	scale := math.Sqrt(float64(maxPixels) / float64(pixels))
	newW := int(math.Floor(float64(width) * scale))
	newH := int(math.Floor(float64(height) * scale))

	// Guard: a pathologically thin image can floor a dimension below 1. Clamp it
	// to 1 and set the other to maxPixels so the payload stays valid. This shifts
	// the aspect ratio slightly, which is acceptable for this rare input.
	if newW < 1 {
		newW = 1
		newH = maxPixels // == floor(2_000_000 / 1)
	}
	if newH < 1 {
		newH = 1
		newW = maxPixels
	}

	log.WithInt("newWidth", newW).WithInt("newHeight", newH).
		WithString("reason", "image exceeds 2Mpx cap, resizing aspect-preserving").
		Info("resizing oversized image")

	// Context check BEFORE entering the resize (best-effort; an in-flight resize
	// cannot be interrupted because libvips/bimg is not context-aware).
	if err := ctx.Err(); err != nil {
		return nil, "", fmt.Errorf(
			"resize cancelled before starting: the operation context was cancelled. The original image was not modified. Reason: %s",
			err.Error(),
		)
	}

	// Step 4: resize with Crop disabled (resize, not crop), quality 85, re-encoded
	// in the detected format.
	resized, err := bimg.Resize(imgBytes, bimg.Options{
		Width:   newW,
		Height:  newH,
		Crop:    false, // resize, not crop
		Quality: resizeQuality,
		Type:    imgType,
	})
	if err != nil {
		return nil, "", fmt.Errorf(
			"failed to resize oversized image to %dx%d: the image could not be re-encoded (it may be corrupt). Original error: %s",
			newW, newH, err.Error(),
		)
	}

	// Step 5: return resized bytes and MIME. Never write to disk.
	log.WithInt("resizedBytes", len(resized)).Info("image resized successfully")
	return resized, mime, nil
}

// bimgTypeToMIME maps a bimg image type name string (e.g. "jpeg", "png", "webp",
// as returned by bimg.Image.Type()) to its MIME type. Unknown types map to a
// generic "application/octet-stream"; they should not reach here because TASK-003
// rejects unsupported formats (GIF, etc.) before calling PrepareImage.
func bimgTypeToMIME(t string) string {
	switch t {
	case "jpeg", "jpg":
		return "image/jpeg"
	case "png":
		return "image/png"
	case "webp":
		return "image/webp"
	default:
		return "application/octet-stream"
	}
}
