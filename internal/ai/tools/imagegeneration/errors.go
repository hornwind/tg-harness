package imagegeneration

import "errors"

// Error definitions for image generation operations
var (
	// Input validation errors
	ErrInvalidPrompt      = errors.New("invalid prompt")
	ErrInvalidAspectRatio = errors.New("invalid aspect_ratio")

	// API health errors
	ErrAPIUnhealthy = errors.New("image generation API unhealthy")

	// State management errors
	ErrGenerationInProgress = errors.New("generation already in progress")

	// Network errors
	ErrNetworkFailure = errors.New("failed to connect to image generation service")
)
