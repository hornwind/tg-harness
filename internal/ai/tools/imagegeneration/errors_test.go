package imagegeneration

import (
	"testing"
)

func TestErrorDefinitions(t *testing.T) {
	tests := []struct {
		name      string
		err       error
		wantMsg   string
	}{
		{
			name:    "ErrInvalidPrompt",
			err:     ErrInvalidPrompt,
			wantMsg: "invalid prompt",
		},
		{
			name:    "ErrInvalidAspectRatio",
			err:     ErrInvalidAspectRatio,
			wantMsg: "invalid aspect_ratio",
		},
		{
			name:    "ErrAPIUnhealthy",
			err:     ErrAPIUnhealthy,
			wantMsg: "image generation API unhealthy",
		},
		{
			name:    "ErrGenerationInProgress",
			err:     ErrGenerationInProgress,
			wantMsg: "generation already in progress",
		},
		{
			name:    "ErrNetworkFailure",
			err:     ErrNetworkFailure,
			wantMsg: "failed to connect to image generation service",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Test that error is non-nil
			if tt.err == nil {
				t.Errorf("%s: error variable is nil", tt.name)
			}

			// Test that error message matches expected
			if got := tt.err.Error(); got != tt.wantMsg {
				t.Errorf("%s.Error() = %q, want %q", tt.name, got, tt.wantMsg)
			}
		})
	}
}