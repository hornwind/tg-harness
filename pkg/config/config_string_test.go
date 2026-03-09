package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// TestConfigString_WithHealthCheck verifies that health check configuration
// is properly displayed in the String() output with sensitive data masked
func TestConfigString_WithHealthCheck(t *testing.T) {
	cfg := &Config{
		TgToken:      "test_token_1234567890",
		DbPath:       "/tmp/test.db",
		OpenAIApiKey: "sk-test-key-1234567890",
		LogLevel:     "info",
		Models: []ModelConfig{
			{
				Name:       "gpt-4",
				Model:      "gpt-4",
				MaxTokens:  4000,
				HealthCheck: &HealthCheckConfig{
					Enabled:     true,
					Interval:    "30s",
					Timeout:     "5s",
					MaxFailures: 5,
					Headers: map[string]string{
						"Authorization": "Bearer secret-token-123456",
						"X-API-Key":     "my-secret-key-987654",
					},
				},
			},
		},
		HealthCheck: HealthCheckConfig{
			Enabled:     true,
			Interval:    "60s",
			Timeout:     "10s",
			MaxFailures: 3,
			Headers: map[string]string{
				"Authorization": "Bearer global-secret-abc123",
				"X-Custom-Header": "custom-value-xyz789",
			},
		},
	}

	output := cfg.String()

	// Verify basic sections exist
	assert.Contains(t, output, "Configuration:")
	assert.Contains(t, output, "HealthCheck:")

	// Verify global health check fields
	assert.Contains(t, output, "  Enabled: true")
	assert.Contains(t, output, "  Interval: 60s")
	assert.Contains(t, output, "  Timeout: 10s")
	assert.Contains(t, output, "  MaxFailures: 3")

	// Verify global health check headers are masked
	assert.Contains(t, output, "Headers:")
	assert.NotContains(t, output, "global-secret-abc123", "Should NOT contain unmasked global secret")
	assert.Contains(t, output, "Authorization: Bear****c123")
	assert.Contains(t, output, "X-Custom-Header: cust****z789")

	// Verify model health check is displayed inline
	assert.Contains(t, output, "HealthCheck: Enabled:true Interval:30s Timeout:5s MaxFailures:5")

	// Verify model health check headers are masked
	assert.NotContains(t, output, "secret-token-123456", "Should NOT contain unmasked model secret token")
	assert.Contains(t, output, "Authorization:Bear****3456")
	assert.Contains(t, output, "X-API-Key:my-s****7654")
}

// TestConfigString_HealthCheckDisabled verifies output when health check is disabled
func TestConfigString_HealthCheckDisabled(t *testing.T) {
	cfg := &Config{
		TgToken:      "test_token_1234567890",
		DbPath:       "/tmp/test.db",
		OpenAIApiKey: "sk-test-key-1234567890",
		LogLevel:     "info",
		Models: []ModelConfig{
			{
				Name:       "gpt-4",
				Model:      "gpt-4",
				MaxTokens:  4000,
				// No HealthCheck configured
			},
		},
		HealthCheck: HealthCheckConfig{
			Enabled:     false,
			Interval:    "60s",
			Timeout:     "10s",
			MaxFailures: 3,
		},
	}

	output := cfg.String()

	// Verify health check section is still present for global config
	assert.Contains(t, output, "HealthCheck:")
	assert.Contains(t, output, "  Enabled: false")
	assert.Contains(t, output, "  Interval: 60s")
	assert.Contains(t, output, "  Timeout: 10s")
	assert.Contains(t, output, "  MaxFailures: 3")

	// Model without health check should not show inline health check
	modelLine := "[0] Name: gpt-4, Model: gpt-4, MaxTokens: 4000"
	assert.Contains(t, output, modelLine)
}

// TestConfigString_HealthCheckNoHeaders verifies output when no headers are configured
func TestConfigString_HealthCheckNoHeaders(t *testing.T) {
	cfg := &Config{
		TgToken:      "test_token_1234567890",
		DbPath:       "/tmp/test.db",
		OpenAIApiKey: "sk-test-key-1234567890",
		LogLevel:     "info",
		Models:       []ModelConfig{},
		HealthCheck: HealthCheckConfig{
			Enabled:     true,
			Interval:    "60s",
			Timeout:     "10s",
			MaxFailures: 3,
			// No headers
		},
	}

	output := cfg.String()

	// Verify health check without headers works
	assert.Contains(t, output, "HealthCheck:")
	assert.NotContains(t, output, "Headers:", "Should NOT contain Headers section when no headers configured")
}

// TestFormatHealthCheck tests the formatHealthCheck helper function
func TestFormatHealthCheck(t *testing.T) {
	tests := []struct {
		name        string
		hc          *HealthCheckConfig
		contains    []string
		notContains []string
	}{
		{
			name:     "nil health check",
			hc:       nil,
			contains: []string{""},
		},
		{
			name: "health check without headers",
			hc: &HealthCheckConfig{
				Enabled:     true,
				Interval:    "30s",
				Timeout:     "5s",
				MaxFailures: 2,
			},
			contains: []string{
				"Enabled:true",
				"Interval:30s",
				"Timeout:5s",
				"MaxFailures:2",
			},
			notContains: []string{"Headers:"},
		},
		{
			name: "health check with headers",
			hc: &HealthCheckConfig{
				Enabled:     true,
				Interval:    "60s",
				Timeout:     "10s",
				MaxFailures: 3,
				Headers: map[string]string{
					"Authorization": "Bearer secret-123456",
					"X-API-Key":     "key-abc789",
				},
			},
			contains: []string{
				"Enabled:true",
				"Interval:60s",
				"Timeout:10s",
				"MaxFailures:3",
				"Headers:{",
				"Authorization:Bear****3456",
				"X-API-Key:key-****c789}",
			},
			notContains: []string{
				"secret-123456",
				"key-abc789",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := formatHealthCheck(tt.hc)
			for _, s := range tt.contains {
				assert.Contains(t, result, s, "Expected output to contain: "+s)
			}
			for _, s := range tt.notContains {
				assert.NotContains(t, result, s, "Expected output NOT to contain: "+s)
			}
		})
	}
}