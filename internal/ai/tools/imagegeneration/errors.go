package imagegeneration

import "errors"

// ProviderOutcome classifies a failed provider attempt for notices and logs.
type ProviderOutcome string

const (
	// OutcomeRejected means the provider refused the request before generation.
	OutcomeRejected ProviderOutcome = "rejected"
	// OutcomeRateLimited means the provider returned HTTP 429.
	OutcomeRateLimited ProviderOutcome = "rate-limited"
	// OutcomeUnknown means the request may have been processed; the outcome
	// and any charge are unknown.
	OutcomeUnknown ProviderOutcome = "unknown"
	// OutcomeBilledUndelivered means the provider processed the request but
	// no usable image was delivered.
	OutcomeBilledUndelivered ProviderOutcome = "billed-undelivered"
)

// ProviderError is an actionable, secret-free provider failure. It carries
// the outcome class, the provider HTTP status when one was received, and any
// accessible provider request identifier for audit logs.
type ProviderError struct {
	Outcome    ProviderOutcome
	StatusCode int
	RequestID  string
	Message    string
}

// Error returns the actionable message intended for the model and logs.
func (e *ProviderError) Error() string { return e.Message }

// Error definitions for image generation operations.
var (
	// Input validation errors
	ErrInvalidPrompt      = errors.New("invalid prompt")
	ErrInvalidAspectRatio = errors.New("invalid aspect_ratio")

	// State management errors
	ErrGenerationInProgress = errors.New("generation already in progress")
)
