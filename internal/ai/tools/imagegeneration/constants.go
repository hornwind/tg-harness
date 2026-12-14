package imagegeneration

import "time"

const (
	// DefaultImagesDir is the default directory where generated images are stored.
	DefaultImagesDir = "./images"

	// DefaultGenerateTimeout bounds one provider request attempt.
	DefaultGenerateTimeout = 30 * time.Minute

	// MinImageCount and MaxImageCount bound the requested image count.
	// DefaultImageCount is the count used when a request leaves it unset.
	MinImageCount     = 1
	MaxImageCount     = 4
	DefaultImageCount = 1

	// DefaultAspectRatio lets the provider choose the image dimensions.
	DefaultAspectRatio = "auto"

	// MaxCombinedPromptLength caps the combined prompt and negative prompt.
	MaxCombinedPromptLength = 16384

	// MaxDecodedImageBytes caps the decoded image copy. The SDK may buffer the
	// raw response body first, so the cap is not a complete memory bound.
	MaxDecodedImageBytes = 32 << 20
)

// AllowedAspectRatios lists the accepted aspect-ratio selectors. The "auto"
// selector omits the provider size field.
var AllowedAspectRatios = []string{"auto", "9:16", "4:5", "1:1", "4:3", "3:2", "16:9", "21:9"}

// aspectRatioSizes maps an explicit ratio to the size sent to the provider.
// "auto" and an empty selector are absent so the size field is omitted.
var aspectRatioSizes = map[string]string{
	"1:1":  "1024x1024",
	"4:3":  "1152x864",
	"3:2":  "1248x832",
	"16:9": "1344x768",
	"21:9": "1792x768",
	"4:5":  "896x1120",
	"9:16": "768x1344",
}

// sizeForAspectRatio returns the provider size for an explicit ratio. Auto,
// empty, and unknown selectors report false so the caller omits the size.
func sizeForAspectRatio(ratio string) (string, bool) {
	size, ok := aspectRatioSizes[ratio]
	return size, ok
}

// supportsNegativePrompt reports whether the configured model accepts a
// negative prompt. Matching is exact and case-sensitive; unknown or generic
// models keep the parameter and let the provider decide.
func supportsNegativePrompt(model string) bool {
	switch model {
	case "qwen-image-3.0", "qwen-image-3.0-pro":
		return true
	case "qwen-image-2.1-pro", "qwen-image-2.1-turbo":
		return false
	default:
		return true
	}
}
