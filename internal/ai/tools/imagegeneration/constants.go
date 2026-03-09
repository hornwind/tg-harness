package imagegeneration

import "time"

const (
	// DefaultAPIEndpoint is the default URL for the image generation API
	DefaultAPIEndpoint = "http://localhost:5000"

	// DefaultImagesDir is the default directory where generated images are stored
	DefaultImagesDir = "./images"

	// DefaultGenerateTimeout is the default timeout for image generation operations
	DefaultGenerateTimeout = 20 * time.Minute

	// DefaultHealthTimeout is the default timeout for health check operations
	DefaultHealthTimeout = 5 * time.Second
)

var (
	// AllowedAspectRatios contains all supported aspect ratio formats for image generation
	AllowedAspectRatios = []string{"9:16", "4:5", "1:1", "4:3", "3:2", "16:9", "21:9"}
)
