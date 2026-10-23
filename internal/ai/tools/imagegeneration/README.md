# Image Generation Tool

This package provides error definitions and constants for the FLUX.2 Image Generation API integration. It serves as the foundation for image generation tools in the AI tools module.

## Overview

The imagegeneration package defines:
- **Standardized errors** for image generation operations
- **Configuration constants** for API endpoints, timeouts, and storage
- **Supported aspect ratios** for image generation

This package is designed to be imported by other tool implementations that integrate with the LangChain tool registry system.

## Package Contents

### Errors

The package exports five predefined errors for image generation operations:

| Error | Category | Description |
|-------|----------|-------------|
| `ErrInvalidPrompt` | Input validation | Returned when the prompt parameter is empty or invalid |
| `ErrInvalidAspectRatio` | Input validation | Returned when the aspect ratio is not in the allowed list |
| `ErrAPIUnhealthy` | API health | Returned when the image generation API health check fails |
| `ErrGenerationInProgress` | State management | Returned when attempting to start a generation while one is already active |
| `ErrNetworkFailure` | Network | Returned when unable to connect to the image generation service |

### Constants

The package exports four constants for configuration:

| Constant | Type | Default Value | Description |
|----------|------|---------------|-------------|
| `DefaultAPIEndpoint` | string | `"http://localhost:5000"` | Default URL for the image generation API |
| `DefaultImagesDir` | string | `"./images"` | Default directory for storing generated images |
| `DefaultGenerateTimeout` | time.Duration | `10 * time.Minute` | Timeout for image generation requests |
| `DefaultHealthTimeout` | time.Duration | `5 * time.Second` | Timeout for health check requests |

### Allowed Aspect Ratios

The package exports a variable containing all supported aspect ratio formats:

```go
AllowedAspectRatios = []string{"9:16", "4:5", "1:1", "4:3", "3:2", "16:9", "21:9"}
```

These ratios cover common use cases:
- **9:16** - Portrait/Story format
- **4:5** - Instagram portrait
- **1:1** - Square format
- **4:3** - Standard photo
- **3:2** - Classic photo ratio
- **16:9** - Widescreen/landscape
- **21:9** - Ultra-wide cinematic

## Directory Structure

```
internal/ai/tools/imagegeneration/
├── README.md           # This file
├── errors.go           # Error definitions
├── errors_test.go      # Error tests
├── constants.go        # Configuration constants
└── constants_test.go   # Constants tests
```

## Usage

### Importing Errors

```go
import (
    "errors"
    "github.com/hornwind/tg-harness/internal/ai/tools/imagegeneration"
)

func validateInput(prompt string, aspectRatio string) error {
    if prompt == "" {
        return imagegeneration.ErrInvalidPrompt
    }

    valid := false
    for _, ar := range imagegeneration.AllowedAspectRatios {
        if aspectRatio == ar {
            valid = true
            break
        }
    }
    if !valid {
        return imagegeneration.ErrInvalidAspectRatio
    }

    return nil
}
```

### Using Constants

```go
import (
    "time"
    "github.com/hornwind/tg-harness/internal/ai/tools/imagegeneration"
)

type ImageGenerator struct {
    endpoint   string
    imagesDir  string
    timeout    time.Duration
}

func NewImageGenerator() *ImageGenerator {
    return &ImageGenerator{
        endpoint:   imagegeneration.DefaultAPIEndpoint,
        imagesDir:  imagegeneration.DefaultImagesDir,
        timeout:    imagegeneration.DefaultGenerateTimeout,
    }
}

func (g *ImageGenerator) checkHealth() error {
    client := &http.Client{
        Timeout: imagegeneration.DefaultHealthTimeout,
    }
    // Health check implementation...
    return nil
}
```

### Error Handling

```go
import (
    "fmt"
    "github.com/hornwind/tg-harness/internal/ai/tools/imagegeneration"
)

func (g *ImageGenerator) Generate(prompt, aspectRatio string) error {
    // Validate inputs
    if prompt == "" {
        return fmt.Errorf("generate: %w", imagegeneration.ErrInvalidPrompt)
    }

    // Check if generation is already in progress
    if g.inProgress {
        return fmt.Errorf("generate: %w", imagegeneration.ErrGenerationInProgress)
    }

    // Check API health
    if err := g.checkHealth(); err != nil {
        return fmt.Errorf("generate: %w", imagegeneration.ErrAPIUnhealthy)
    }

    // Perform generation...
    return nil
}
```

## Configuration

### API Endpoint

The default API endpoint is `http://localhost:5000`. To override:

```go
generator.endpoint = "https://api.example.com:5000"
```

### Storage Directory

The default images directory is `./images`. To override:

```go
generator.imagesDir = "/var/lib/images"
```

### Timeouts

The default timeouts are:
- **Generation**: 10 minutes (suitable for complex image generation)
- **Health Check**: 5 seconds (quick endpoint verification)

To override:

```go
generator.timeout = 15 * time.Minute
```

## Integration with LangChain Tool Registry

This package is designed to work with the LangChain tool registry system at `internal/ai/tools/langchain_integration.go`.

### Tool Registration Pattern

```go
import (
    "github.com/hornwind/tg-harness/internal/ai/tools/imagegeneration"
    "github.com/hornwind/tg-harness/pkg/langchaingo/tools"
)

// RegisterImageGenerationTool registers the image generation tool with the registry
func RegisterImageGenerationTool() {
    tool := tools.NewTool(
        "image_generation",
        toolDescription,
        map[string]any{
            "prompt": schema{
                Type:        "string",
                Description: "Text description of the image to generate",
            },
            "aspect_ratio": schema{
                Type:        "string",
                Description: "Image aspect ratio (9:16, 4:5, 1:1, 4:3, 3:2, 16:9, 21:9)",
                Enum:        imagegeneration.AllowedAspectRatios,
            },
        },
        func(ctx context.Context, input string) (string, error) {
            // Tool implementation using errors and constants
            // ...
        },
    )
    // Register with global tool registry
}
```

## Best Practices

1. **Always validate inputs** against `AllowedAspectRatios` before making API calls
2. **Use wrapped errors** with `fmt.Errorf` and `%w` verb for error chain preservation
3. **Respect timeouts** - use the provided constants for network operations
4. **Check API health** before starting expensive generation operations
5. **Handle state errors** - prevent concurrent generation requests

## Testing

The package includes tests for all errors and constants:

```bash
# Run all tests in the package
go test ./internal/ai/tools/imagegeneration/

# Run with coverage
go test -cover ./internal/ai/tools/imagegeneration/
```

## Related Packages

- `internal/ai/tools/sequentialthinking/` - Sequential thinking tool implementation
- `internal/ai/tools/memorygraph/` - Knowledge graph tools
- `internal/ai/tools/originalseqthinking/` - Original sequential thinking implementation
- `internal/ai/tools/langchain_integration.go` - Tool registry and integration layer

## Version History

- **v1.0.0** - Initial release with FLUX.2 API support
  - Error definitions for common failure scenarios
  - Configuration constants for endpoint and timeouts
  - Aspect ratio validation support