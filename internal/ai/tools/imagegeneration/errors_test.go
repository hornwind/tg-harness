package imagegeneration

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestProviderOutcomeValues(t *testing.T) {
	assert.Equal(t, ProviderOutcome("rejected"), OutcomeRejected)
	assert.Equal(t, ProviderOutcome("rate-limited"), OutcomeRateLimited)
	assert.Equal(t, ProviderOutcome("unknown"), OutcomeUnknown)
	assert.Equal(t, ProviderOutcome("billed-undelivered"), OutcomeBilledUndelivered)
}

func TestProviderError(t *testing.T) {
	err := &ProviderError{
		Outcome:    OutcomeRejected,
		StatusCode: 400,
		RequestID:  "req_provider_1",
		Message:    "the request was rejected; adjust it and retry",
	}

	assert.Equal(t, "the request was rejected; adjust it and retry", err.Error())
	assert.Equal(t, OutcomeRejected, err.Outcome)
	assert.Equal(t, 400, err.StatusCode)
	assert.Equal(t, "req_provider_1", err.RequestID)
}

func TestErrorDefinitions(t *testing.T) {
	tests := []struct {
		name    string
		err     error
		wantMsg string
	}{
		{name: "ErrInvalidPrompt", err: ErrInvalidPrompt, wantMsg: "invalid prompt"},
		{name: "ErrInvalidAspectRatio", err: ErrInvalidAspectRatio, wantMsg: "invalid aspect_ratio"},
		{name: "ErrGenerationInProgress", err: ErrGenerationInProgress, wantMsg: "generation already in progress"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.EqualError(t, tt.err, tt.wantMsg)
		})
	}
}
