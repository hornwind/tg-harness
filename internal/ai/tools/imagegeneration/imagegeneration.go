// Package imagegeneration provides a LangChain-compatible tool for generating images
// using an external image generation API. This tool integrates with the AI system
// to allow conversational image generation with support for multiple aspect ratios.
//
// The tool implements the LangChainTool interface, enabling it to be used in
// LangChain-based AI workflows with OpenAI function calling support.
//
// Usage:
//
//	tool := imagegeneration.NewImageGenerationTool("http://localhost:5000")
//	params := map[string]interface{}{
//	    "prompt": "a sunset over mountains",
//	    "aspectRatio": "16:9",
//	}
//	paramsJSON, _ := json.Marshal(params)
//	result, err := tool.Call(ctx, string(paramsJSON))
package imagegeneration

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/go-playground/validator/v10"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/tmc/langchaingo/llms"
)

// ImageGenClientInterface defines the interface for image generation client operations.
// This interface enables mocking in unit tests while maintaining the production
// implementation's functionality.
type ImageGenClientInterface interface {
	CheckHealth(ctx context.Context) (bool, error)
	Generate(ctx context.Context, prompt, aspectRatio, negativePrompt string) ([]byte, error)
	Close()
}

// ImageGenerationParams defines the parameters for image generation with validation tags.
type ImageGenerationParams struct {
	Prompt         string `validate:"required,min=1,max=4000"`
	NegativePrompt string `validate:"omitempty,max=4000"`
	AspectRatio    string `validate:"omitempty,oneof=9:16 4:5 1:1 4:3 3:2 16:9 21:9"`
}

// ImageGenerationTool implements the tools.LangChainTool interface for image generation.
// It wraps the ImageGenClient to provide a tool interface that can be used
// in LangChain-based AI workflows.
//
// The tool uses a stateless, concurrency-controlled design with a semaphore
// to limit parallel image generation requests, preventing resource exhaustion
// when multiple goroutines attempt to generate images simultaneously.
type ImageGenerationTool struct {
	client         ImageGenClientInterface
	apiEndpoint    string
	imagesDir      string
	concurrencySem chan struct{}
	log            *logging.Logger
}

// NewImageGenerationTool creates a new ImageGenerationTool with the specified API endpoint and images directory.
//
// Parameters:
//   - apiEndpoint: The base URL of the image generation API service
//   - imagesDir: Directory path where generated images will be saved. If empty string is provided,
//     DefaultImagesDir will be used. The directory will be created if it does not exist.
//
// Returns:
//   - *ImageGenerationTool: A configured tool instance ready for use
//
// The constructor creates the images directory using os.MkdirAll with permissions 0755.
// If the directory creation fails, a panic occurs since a working images directory is essential.
//
// Example:
//
//	tool := imagegeneration.NewImageGenerationTool("http://localhost:5000", "/tmp/images")
//	defer tool.Close()
func NewImageGenerationTool(apiEndpoint, imagesDir string) *ImageGenerationTool {
	// Use DefaultImagesDir if empty string provided
	if imagesDir == "" {
		imagesDir = DefaultImagesDir
	}

	// Create the images directory during construction
	if err := os.MkdirAll(imagesDir, 0755); err != nil {
		panic(fmt.Sprintf("failed to create images directory %s: %v", imagesDir, err))
	}

	return &ImageGenerationTool{
		client:         NewClient(apiEndpoint),
		apiEndpoint:    apiEndpoint,
		imagesDir:      imagesDir,
		concurrencySem: make(chan struct{}, 1), // Allow 1 concurrent generation
		log:            logging.GetLogger(),
	}
}

// Close performs cleanup for the tool and its underlying client.
func (t *ImageGenerationTool) Close() {
	if t.client != nil {
		t.client.Close()
	}
}

// Name returns the tool name for LangChain integration.
func (t *ImageGenerationTool) Name() string {
	return "image_generation"
}

// Description returns the tool description for AI understanding.
// This description explains the tool's purpose, model, async delivery, parameters, and usage guidelines.
func (t *ImageGenerationTool) Description() string {
	return `Generate images using Z-Image, a state-of-the-art text-to-image model, with customizable aspect ratios.
This tool creates high-quality images using Z-Image AI model and delivers them asynchronously via file paths.

Model: Z-Image with 4B text encoder model

Async Delivery: Images are generated asynchronously and delivered as file paths rather than inline data.
The tool returns a file path to the saved image, which can be shared or displayed after generation completes.

When to use this tool:
- User requests image generation, visual content, or artwork creation
- User asks for AI-generated illustrations, graphics, or visual representations
- User wants images depicting concepts, scenes, objects, or abstract ideas
- User requests specific visual styles, compositions, or artistic interpretations
- User needs images with particular dimensions, aspect ratios, or formats

How to use:
1. If the user hasn't given enough details or hasn't described what the resulting image should look like, think through the possible details and enrich the prompt.
2. Always think through the prompt thoroughly in several steps and imagine enough details
3. Craft prompts in 3-8 sentences carefully to avoid ambiguity or misinterpretation by the text encoder model. Use explicit, concrete descriptions rather than abstract or metaphorical language that could be interpreted in multiple ways
4. Optionally specify an aspect ratio based on the intended use case
5. Optionally specify a negative prompt to guide generation away from unwanted content
6. The tool generates the image and returns a file path for access

Supported aspect ratios:
- 9:16 (Portrait/Vertical - best for mobile wallpapers, Stories)
- 4:5 (Portrait - Instagram feed, social media posts)
- 1:1 (Square - best for avatars, Instagram posts, thumbnails)
- 4:3 (Standard - traditional photo format, presentations)
- 3:2 (Classic - 35mm film format, photography)
- 16:9 (Landscape/Standard Widescreen - best for desktop, YouTube, banners)
- 21:9 (Ultrawide - cinematic format, panoramic views)

Parameters:
- prompt (required): Text description of the image to generate. Prompt must be only in English. Be descriptive and specific for best results.
  Include details about style, composition, lighting, mood, and key elements.
- aspectRatio (optional): Aspect ratio for the generated image. Defaults to "1:1" if not specified.
- negativePrompt (optional): Negative prompt to guide generation away from unwanted content. Use to specify
  elements to avoid (e.g., 'blurry, low quality, distorted, watermark, text').

Example prompt:

A majestic western dragon perches on the jagged summit of a wind-scoured cliff at early morning, scales catching a thin rim of golden backlight from the rising sun while the valley below still sleeps in cool blue mist. Its body is three-quarters profile to the viewer, powerful hindquarters braced on the rock and forelimbs splayed slightly forward as if feeling the first warmth of day, muscles and tendon defined under layered, iridescent scales. The long tail is a study in counterbalance: thick at the base, it coils once around a protruding boulder, then extends outward along the cliff edge with the tip hooked into a narrow fissure - the plated tail-rings and small barbs reflecting the rim light and suggesting latent motion. The wings are described in meticulous placement: the left wing half-unfurled, shoulder pivot angled to lift the leading edge toward the sunrise so translucent membranes glow with veins of warm light, while the right wing is drawn closer to the body, elbow tucked and primary feathers fanned slightly to maintain balance against the gusts. Atmosphere: thin, crisp air with drifting sea-spray mist, scattered lichen on the stone, a few distant silhouettes of gulls, and a cinematic low-angle composition that emphasizes silhouette, texture, and the dramatic backlighting for a hyper-detailed, photoreal finish
`
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
func (t *ImageGenerationTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "image_generation",
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"prompt": map[string]interface{}{
						"type":        "string",
						"description": "Text description of the image to generate. Be descriptive and specific for best results.",
						"minLength":   1,
						"maxLength":   8000,
					},
					"aspectRatio": map[string]interface{}{
						"type":        "string",
						"description": "Aspect ratio for the generated image. Supported: 9:16, 4:5, 1:1, 4:3, 3:2, 16:9, 21:9. Defaults to 1:1.",
						"enum":        AllowedAspectRatios,
						"default":     "1:1",
					},
					"negativePrompt": map[string]interface{}{
						"type":        "string",
						"description": "Negative prompt to guide generation away from unwanted content (e.g., 'blurry, low quality, distorted'). Optional.",
						"maxLength":   8000,
					},
				},
				"required": []string{"prompt"},
			},
		},
	}
}

// ValidateParameters validates the input parameters for the tool using go-playground/validator.
// It converts the map to ImageGenerationParams struct and validates against struct tags.
func (t *ImageGenerationTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("parameter validation failed: parameters cannot be nil")
	}

	// Convert map to struct for validation
	var validateParams ImageGenerationParams

	// Extract prompt with safe type assertion
	prompt, exists := params["prompt"]
	if !exists {
		return fmt.Errorf("parameter validation failed: %w: missing prompt", ErrInvalidPrompt)
	}

	promptStr, ok := prompt.(string)
	if !ok {
		return fmt.Errorf("parameter validation failed: %w: prompt must be a string", ErrInvalidPrompt)
	}
	validateParams.Prompt = promptStr

	// Extract aspect_ratio with safe type assertion (optional)
	if aspectRatio, exists := params["aspectRatio"]; exists {
		aspectRatioStr, ok := aspectRatio.(string)
		if !ok {
			return fmt.Errorf("parameter validation failed: aspectRatio parameter must be a string")
		}
		validateParams.AspectRatio = aspectRatioStr
	}

	// Extract negativePrompt with safe type assertion (optional)
	if negativePrompt, exists := params["negativePrompt"]; exists {
		negativePromptStr, ok := negativePrompt.(string)
		if !ok {
			return fmt.Errorf("parameter validation failed: negativePrompt parameter must be a string")
		}
		validateParams.NegativePrompt = negativePromptStr
	}

	// Create validator with required struct enabled
	validate := validator.New(validator.WithRequiredStructEnabled())

	// Validate struct
	if err := validate.Struct(validateParams); err != nil {
		return fmt.Errorf("parameter validation failed: %w", err)
	}

	return nil
}

// extractChatID parses the chat ID from a request ID string.
// The request ID format must be: req_<chatID>_<timestamp>
//
// Parameters:
//   - requestID: The request ID string to parse
//
// Returns:
//   - int64: The parsed chat ID
//   - error: An error if the format is invalid or chatID cannot be parsed
//
// Example:
//
//	chatID, err := extractChatID("req_123456789_1705612345678900")
//	// chatID == 123456789, err == nil
func extractChatID(requestID string) (int64, error) {
	// Expected format: req_<chatID>_<timestamp>
	parts := strings.Split(requestID, "_")
	if len(parts) != 3 || parts[0] != "req" {
		return 0, fmt.Errorf("invalid requestID format: %s", requestID)
	}
	chatID, err := strconv.ParseInt(parts[1], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("invalid chatID in requestID: %w", err)
	}
	return chatID, nil
}

// saveImage saves image data to disk with a unique timestamp-based filename
// in the format YYYYMMDD_HHMMSS_milliseconds.png (e.g., img_20250118_143052.123.png).
// The millisecond component ensures uniqueness for rapid sequential image generation.
func (t *ImageGenerationTool) saveImage(data []byte) (string, error) {
	// Ensure images directory exists
	if err := os.MkdirAll(t.imagesDir, 0755); err != nil {
		t.log.WithString("path", t.imagesDir).
			WithError(err).
			Error("Failed to create images directory")
		return "", fmt.Errorf("failed to create images directory: %w", err)
	}

	// Generate unique filename using timestamp with milliseconds
	now := time.Now()
	timestamp := now.Format("20060102_150405")
	milliseconds := now.Nanosecond() / 1000000
	filename := fmt.Sprintf("img_%s_%d.png", timestamp, milliseconds)

	// Use filepath.Join for safe path construction
	filePath := filepath.Join(t.imagesDir, filename)

	// Write image data to file
	if err := os.WriteFile(filePath, data, 0644); err != nil {
		t.log.WithString("path", filePath).
			WithError(err).
			Error("Failed to write image file")
		return "", fmt.Errorf("failed to write image file: %w", err)
	}

	// Log successful save
	t.log.WithString("path", filePath).
		WithInt("size", len(data)).
		Info("Image saved successfully")

	return filePath, nil
}

// Call implements the tools.LangChainTool interface for LangChain compatibility.
// It parses JSON input, validates parameters, and executes image generation.
func (t *ImageGenerationTool) Call(ctx context.Context, input string) (string, error) {
	// Parse input as JSON parameters
	var params map[string]interface{}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf("failed to parse input: %w", err)
	}

	// Validate parameters first
	if err := t.ValidateParameters(params); err != nil {
		return "", fmt.Errorf("parameter validation failed: %w", err)
	}

	// Extract prompt with safe type assertion
	prompt, ok := params["prompt"].(string)
	if !ok {
		return "", fmt.Errorf("prompt parameter is not a string")
	}

	// Extract aspect_ratio with safe type assertion, default to '1:1' if not provided
	aspectRatio := "1:1"
	if ar, exists := params["aspectRatio"]; exists {
		if arStr, ok := ar.(string); ok {
			aspectRatio = arStr
		}
	}

	// Extract negativePrompt with safe type assertion, default to empty string
	negativePrompt := ""
	if np, exists := params["negativePrompt"]; exists {
		if npStr, ok := np.(string); ok {
			negativePrompt = npStr
		}
	}

	// Extract chatID from request state context for queue delivery
	requestID, exists := requeststate.GetRequestIDFromContext(ctx)
	if !exists {
		t.log.Error("Request ID not found in context")
		return "", fmt.Errorf("request ID not found in context")
	}

	// Parse requestID format: req_<chatID>_<timestamp>
	chatID, err := extractChatID(requestID)
	if err != nil {
		t.log.WithString("request_id", requestID).
			WithError(err).
			Error("Failed to parse chatID from request ID")
		return "", fmt.Errorf("failed to parse chatID from request ID '%s': %w", requestID, err)
	}

	// Log the generation request
	t.log.WithString("prompt", prompt).
		WithString("aspect_ratio", aspectRatio).
		WithInt64("chat_id", chatID).
		WithString("request_id", requestID).
		Info("Executing image generation tool")

	// Health check - ensure API is available before proceeding
	healthy, err := t.client.CheckHealth(ctx)
	if err != nil || !healthy {
		t.log.WithBool("healthy", healthy).
			WithError(err).
			Warn("Image generation API health check failed")
		if err != nil {
			return "", fmt.Errorf("API unhealthy: %w: %w", ErrAPIUnhealthy, err)
		}
		return "", fmt.Errorf("API unhealthy: %w", ErrAPIUnhealthy)
	}

	// Semaphore-based concurrency control
	select {
	case t.concurrencySem <- struct{}{}:
		// Acquired semaphore
	default:
		// Semaphore full
		return "", ErrGenerationInProgress
	}

	// Spawn background goroutine for async generation
	go func(chatID int64, prompt string, aspectRatio string, negativePrompt string) {
		defer func() { <-t.concurrencySem }()

		// Create fresh context with timeout
		genCtx, cancel := context.WithTimeout(context.Background(), DefaultGenerateTimeout)
		defer cancel()

		// Log generation start
		t.log.WithString("prompt", prompt).
			WithString("aspect_ratio", aspectRatio).
			WithInt64("chat_id", chatID).
			Info("Starting background image generation")

		// Generate the image
		imageData, err := t.client.Generate(genCtx, prompt, aspectRatio, negativePrompt)
		if err != nil {
			t.log.WithString("prompt", prompt).
				WithString("aspect_ratio", aspectRatio).
				WithInt64("chat_id", chatID).
				WithBool("success", false).
				WithError(err).
				Error("Background image generation failed")
			return
		}

		// Save image to file
		filePath, err := t.saveImage(imageData)
		if err != nil {
			t.log.WithString("prompt", prompt).
				WithString("aspect_ratio", aspectRatio).
				WithInt64("chat_id", chatID).
				WithBool("success", false).
				WithError(err).
				Error("Failed to save generated image")
			return
		}

		// Enqueue image for delivery
		if err := enqueueImage(chatID, filePath); err != nil {
			t.log.WithString("prompt", prompt).
				WithString("aspect_ratio", aspectRatio).
				WithInt64("chat_id", chatID).
				WithString("file_path", filePath).
				WithBool("success", false).
				WithError(err).
				Error("Failed to enqueue generated image")
			return
		}

		// Log successful generation
		t.log.WithString("file_path", filePath).
			WithInt("file_size", len(imageData)).
			WithInt64("chat_id", chatID).
			WithString("aspect_ratio", aspectRatio).
			WithBool("success", true).
			Info("Background image generation completed successfully")
	}(chatID, prompt, aspectRatio, negativePrompt)

	// Return acceptance message immediately
	return "Image generation request accepted. Your image is being generated and will be delivered shortly.", nil
}

// HasRequestScopedState returns false to indicate this tool is stateless and does not
// require per-request lifecycle management.
func (t *ImageGenerationTool) HasRequestScopedState() bool {
	return false
}
