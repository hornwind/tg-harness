package tools

import (
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
)

func TestResolveVisionFetchConfig(t *testing.T) {
	tests := []struct {
		name        string
		cfg         *config.Config
		wantUA      string
		wantTimeout time.Duration
	}{
		{
			name:        "empty config falls back",
			cfg:         &config.Config{},
			wantUA:      "Mozilla/5.0 (compatible; VisionTool/1.0)",
			wantTimeout: 30 * time.Second,
		},
		{
			name:        "explicit values propagate",
			cfg:         &config.Config{VisionFetchUserAgent: "X/1", VisionFetchTimeoutSeconds: 12},
			wantUA:      "X/1",
			wantTimeout: 12 * time.Second,
		},
		{
			name:        "whitespace-only UA falls back",
			cfg:         &config.Config{VisionFetchUserAgent: "   ", VisionFetchTimeoutSeconds: 5},
			wantUA:      "Mozilla/5.0 (compatible; VisionTool/1.0)",
			wantTimeout: 5 * time.Second,
		},
		{
			name:        "negative seconds falls back to 30",
			cfg:         &config.Config{VisionFetchTimeoutSeconds: -1},
			wantUA:      "Mozilla/5.0 (compatible; VisionTool/1.0)",
			wantTimeout: 30 * time.Second,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ua, timeout := resolveVisionFetchConfig(tt.cfg)
			assert.Equal(t, tt.wantUA, ua)
			assert.Equal(t, tt.wantTimeout, timeout)
		})
	}
}
