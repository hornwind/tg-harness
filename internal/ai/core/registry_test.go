package core

import (
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	parameterscaling "github.com/hornwind/tg-harness/pkg/parameter-scaling"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestBackendHealthFieldsInitialization verifies that health check fields
// are correctly initialized when registering a backend
func TestBackendHealthFieldsInitialization(t *testing.T) {
	t.Run("backend health fields initialized with defaults", func(t *testing.T) {
		// Create a fresh registry
		registry := &BackendRegistry{
			backends: make(map[string]*Backend),
		}

		// Create a model config
		modelCfg := config.ModelConfig{
			Name:          "test-model",
			Url:           "https://api.openai.com/v1",
			ApiKey:        "test-key",
			Model:         "gpt-4",
			Temperature:   0.7,
			ContextLength: 4096,
		}

		// Register the backend with nil LLM (health checks don't need LLM)
		err := registry.RegisterBackend("test-backend", modelCfg, true, models.ModelPurposeChat, nil)
		assert.NoError(t, err)

		// Get the backend
		backend, err := registry.GetBackend("test-backend")
		assert.NoError(t, err)
		assert.NotNil(t, backend)

		// Verify health check fields are initialized correctly
		status := backend.GetHealthStatus()
		assert.False(t, status.HealthCheckEnabled, "health check should be disabled by default")
		assert.Equal(t, 0, status.ConsecutiveFailures, "consecutive failures should be 0")
		assert.True(t, status.LastHealthCheck.IsZero(), "last health check should be zero time")
		assert.Equal(t, "https://api.openai.com/v1/models", status.HealthCheckURL, "health check URL should be derived")
	})

	t.Run("backend with empty URL has empty health check URL", func(t *testing.T) {
		registry := &BackendRegistry{
			backends: make(map[string]*Backend),
		}

		modelCfg := config.ModelConfig{
			Name:   "test-model",
			Url:    "", // Empty URL
			ApiKey: "test-key",
			Model:  "gpt-4",
		}

		err := registry.RegisterBackend("test-backend", modelCfg, true, models.ModelPurposeChat, nil)
		assert.NoError(t, err)

		backend, err := registry.GetBackend("test-backend")
		assert.NoError(t, err)

		status := backend.GetHealthStatus()
		assert.Equal(t, "", status.HealthCheckURL, "health check URL should be empty when model URL is empty")
	})

	t.Run("backend with trailing slash in URL", func(t *testing.T) {
		registry := &BackendRegistry{
			backends: make(map[string]*Backend),
		}

		modelCfg := config.ModelConfig{
			Name:   "test-model",
			Url:    "https://api.openai.com/v1/", // Trailing slash
			ApiKey: "test-key",
			Model:  "gpt-4",
		}

		err := registry.RegisterBackend("test-backend", modelCfg, true, models.ModelPurposeChat, nil)
		assert.NoError(t, err)

		backend, err := registry.GetBackend("test-backend")
		assert.NoError(t, err)

		status := backend.GetHealthStatus()
		// Note: Current implementation simply concatenates "/models"
		// This test documents current behavior
		assert.Contains(t, status.HealthCheckURL, "/models", "should contain /models endpoint")
	})
}

// TestBackendHealthStatusMethods tests all health status helper methods
func TestBackendHealthStatusMethods(t *testing.T) {
	t.Run("IsHealthy returns true when health checks disabled", func(t *testing.T) {
		backend := &Backend{
			healthCheckEnabled:  false,
			consecutiveFailures: 0,
		}

		assert.True(t, backend.IsHealthy(), "backend should be healthy when checks disabled")
	})

	t.Run("IsHealthy with consecutive failures", func(t *testing.T) {
		tests := []struct {
			name            string
			enabled         bool
			failures        int
			expectedHealthy bool
		}{
			{
				name:            "healthy with no failures",
				enabled:         true,
				failures:        0,
				expectedHealthy: true,
			},
			{
				name:            "healthy with 1 failure",
				enabled:         true,
				failures:        1,
				expectedHealthy: true,
			},
			{
				name:            "healthy with 2 failures",
				enabled:         true,
				failures:        2,
				expectedHealthy: true,
			},
			{
				name:            "unhealthy with 3 failures",
				enabled:         true,
				failures:        3,
				expectedHealthy: false,
			},
			{
				name:            "unhealthy with 4 failures",
				enabled:         true,
				failures:        4,
				expectedHealthy: false,
			},
			{
				name:            "disabled checks always healthy",
				enabled:         false,
				failures:        100,
				expectedHealthy: true,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				backend := &Backend{
					healthCheckEnabled:  tt.enabled,
					consecutiveFailures: tt.failures,
				}

				result := backend.IsHealthy()
				assert.Equal(t, tt.expectedHealthy, result)
			})
		}
	})

	t.Run("GetHealthStatus returns complete status snapshot", func(t *testing.T) {
		now := time.Now()
		backend := &Backend{
			available:           true,
			healthCheckEnabled:  true,
			lastHealthCheck:     now,
			consecutiveFailures: 2,
			healthCheckURL:      "https://api.example.com/models",
		}

		status := backend.GetHealthStatus()

		assert.True(t, status.Available)
		assert.True(t, status.HealthCheckEnabled)
		assert.WithinDuration(t, now, status.LastHealthCheck, time.Second)
		assert.Equal(t, 2, status.ConsecutiveFailures)
		assert.Equal(t, "https://api.example.com/models", status.HealthCheckURL)
	})

	t.Run("UpdateHealthStatus with success", func(t *testing.T) {
		backend := &Backend{
			consecutiveFailures: 3,
		}

		// Simulate successful health check
		backend.UpdateHealthStatus(true)

		assert.Equal(t, 0, backend.GetConsecutiveFailures(), "failures should reset to 0")

		lastCheck := backend.GetLastHealthCheck()
		assert.False(t, lastCheck.IsZero(), "last health check should be updated")
		assert.WithinDuration(t, time.Now(), lastCheck, time.Second)
	})

	t.Run("UpdateHealthStatus with failure", func(t *testing.T) {
		backend := &Backend{
			consecutiveFailures: 1,
		}

		// Simulate failed health check
		backend.UpdateHealthStatus(false)

		assert.Equal(t, 2, backend.GetConsecutiveFailures(), "failures should increment")

		lastCheck := backend.GetLastHealthCheck()
		assert.False(t, lastCheck.IsZero(), "last health check should be updated")
	})

	t.Run("GetLastHealthCheck returns timestamp", func(t *testing.T) {
		now := time.Now()
		backend := &Backend{
			lastHealthCheck: now,
		}

		result := backend.GetLastHealthCheck()
		assert.WithinDuration(t, now, result, time.Millisecond)
	})

	t.Run("GetConsecutiveFailures returns count", func(t *testing.T) {
		backend := &Backend{
			consecutiveFailures: 5,
		}

		result := backend.GetConsecutiveFailures()
		assert.Equal(t, 5, result)
	})
}

// TestBackendSetBackendAvailability tests the SetBackendAvailability method
func TestBackendSetBackendAvailability(t *testing.T) {
	t.Run("SetBackendAvailability updates available status", func(t *testing.T) {
		backend := &Backend{
			available: false,
		}

		// Set to available
		backend.SetBackendAvailability(true)
		assert.True(t, backend.IsAvailable())

		// Set to unavailable
		backend.SetBackendAvailability(false)
		assert.False(t, backend.IsAvailable())
	})

	t.Run("SetBackendAvailability is thread-safe", func(t *testing.T) {
		backend := &Backend{
			available: false,
		}

		const numGoroutines = 100
		var wg sync.WaitGroup
		wg.Add(numGoroutines)

		// Concurrent writes
		for i := 0; i < numGoroutines; i++ {
			go func(idx int) {
				defer wg.Done()
				if idx%2 == 0 {
					backend.SetBackendAvailability(true)
				} else {
					backend.SetBackendAvailability(false)
				}
			}(i)
		}

		wg.Wait()

		// Verify the backend is still accessible (no panic/deadlock)
		// The final state is non-deterministic but should be one of the two values
		isAvailable := backend.IsAvailable()
		assert.True(t, isAvailable == true || isAvailable == false)
	})
}

// TestConcurrentHealthStatusAccess tests thread-safe access to health status
func TestConcurrentHealthStatusAccess(t *testing.T) {
	t.Run("concurrent health status updates", func(t *testing.T) {
		backend := &Backend{
			healthCheckEnabled:  true,
			consecutiveFailures: 0,
		}

		const numGoroutines = 50
		const iterationsPerGoroutine = 20
		var wg sync.WaitGroup

		// Multiple goroutines updating health status
		for i := 0; i < numGoroutines; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for j := 0; j < iterationsPerGoroutine; j++ {
					// Alternate between success and failure
					backend.UpdateHealthStatus(j%2 == 0)
					_ = backend.IsHealthy()
					_ = backend.GetHealthStatus()
					_ = backend.GetConsecutiveFailures()
					_ = backend.GetLastHealthCheck()
				}
			}()
		}

		wg.Wait()

		// Verify backend is still in a consistent state
		status := backend.GetHealthStatus()
		assert.True(t, status.ConsecutiveFailures >= 0)
		assert.False(t, status.LastHealthCheck.IsZero())
	})

	t.Run("concurrent SetBackendAvailability calls", func(t *testing.T) {
		backend := &Backend{
			available: false,
		}

		const numGoroutines = 100
		var wg sync.WaitGroup

		// Concurrent availability updates
		for i := 0; i < numGoroutines; i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				backend.SetBackendAvailability(idx%2 == 0)
			}(i)
		}

		wg.Wait()

		// Verify no race condition occurred
		_ = backend.IsAvailable()
	})

	t.Run("concurrent health status and availability updates", func(t *testing.T) {
		backend := &Backend{
			available:           true,
			healthCheckEnabled:  true,
			consecutiveFailures: 0,
		}

		const numGoroutines = 50
		var wg sync.WaitGroup

		for i := 0; i < numGoroutines; i++ {
			wg.Add(2)

			// Goroutine updating health status
			go func() {
				defer wg.Done()
				for j := 0; j < 10; j++ {
					backend.UpdateHealthStatus(j%2 == 0)
					_ = backend.GetHealthStatus()
				}
			}()

			// Goroutine updating availability
			go func() {
				defer wg.Done()
				for j := 0; j < 10; j++ {
					backend.SetBackendAvailability(j%2 == 0)
					_ = backend.IsAvailable()
				}
			}()
		}

		wg.Wait()

		// Verify consistent state
		status := backend.GetHealthStatus()
		_ = backend.IsAvailable()
		assert.True(t, status.ConsecutiveFailures >= 0)
	})
}

// TestRegistrySetBackendAvailability tests the registry-level SetBackendAvailability
func TestRegistrySetBackendAvailability(t *testing.T) {
	t.Run("SetBackendAvailability through registry", func(t *testing.T) {
		registry := &BackendRegistry{
			backends: make(map[string]*Backend),
		}

		modelCfg := config.ModelConfig{
			Name:   "test-model",
			Url:    "https://api.openai.com/v1",
			ApiKey: "",
			Model:  "gpt-4",
		}

		err := registry.RegisterBackend("test-backend", modelCfg, true, models.ModelPurposeChat, nil)
		assert.NoError(t, err)

		// Set availability through registry
		err = registry.SetBackendAvailability("test-backend", false)
		assert.NoError(t, err)

		backend, _ := registry.GetBackend("test-backend")
		assert.False(t, backend.IsAvailable())

		// Set back to available
		err = registry.SetBackendAvailability("test-backend", true)
		assert.NoError(t, err)

		assert.True(t, backend.IsAvailable())
	})

	t.Run("SetBackendAvailability for non-existent backend", func(t *testing.T) {
		registry := &BackendRegistry{
			backends: make(map[string]*Backend),
		}

		err := registry.SetBackendAvailability("non-existent", true)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "not found")
	})

	t.Run("SetBackendAvailability with empty name", func(t *testing.T) {
		registry := &BackendRegistry{
			backends: make(map[string]*Backend),
		}

		err := registry.SetBackendAvailability("", true)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "cannot be empty")
	})

	t.Run("concurrent registry availability updates", func(t *testing.T) {
		registry := &BackendRegistry{
			backends: make(map[string]*Backend),
		}

		// Register multiple backends
		for i := 0; i < 10; i++ {
			modelCfg := config.ModelConfig{
				Name:   fmt.Sprintf("backend-%d", i),
				Url:    "https://api.openai.com/v1",
				ApiKey: "",
				Model:  "gpt-4",
			}
			err := registry.RegisterBackend(fmt.Sprintf("backend-%d", i), modelCfg, true, models.ModelPurposeChat, nil)
			assert.NoError(t, err)
		}

		const numGoroutines = 50
		var wg sync.WaitGroup

		// Concurrent availability updates for different backends
		for i := 0; i < numGoroutines; i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				backendName := fmt.Sprintf("backend-%d", idx%10)
				assert.NoError(t, registry.SetBackendAvailability(backendName, idx%2 == 0))
			}(i)
		}

		wg.Wait()

		// Verify all backends are still accessible
		for i := 0; i < 10; i++ {
			backend, err := registry.GetBackend(fmt.Sprintf("backend-%d", i))
			assert.NoError(t, err)
			assert.NotNil(t, backend)
		}
	})
}

// TestHealthCheckURLDerivation tests the health check URL derivation logic
func TestHealthCheckURLDerivation(t *testing.T) {
	tests := []struct {
		name        string
		modelURL    string
		expectedURL string
	}{
		{
			name:        "OpenAI API URL",
			modelURL:    "https://api.openai.com/v1",
			expectedURL: "https://api.openai.com/v1/models",
		},
		{
			name:        "URL with trailing slash",
			modelURL:    "https://api.example.com/v1/",
			expectedURL: "https://api.example.com/v1//models",
		},
		{
			name:        "URL without path",
			modelURL:    "https://api.example.com",
			expectedURL: "https://api.example.com/models",
		},
		{
			name:        "empty URL",
			modelURL:    "",
			expectedURL: "",
		},
		{
			name:        "localhost URL",
			modelURL:    "http://localhost:11434",
			expectedURL: "http://localhost:11434/models",
		},
		{
			name:        "URL with port and path",
			modelURL:    "https://api.example.com:8080/v1",
			expectedURL: "https://api.example.com:8080/v1/models",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			registry := &BackendRegistry{
				backends: make(map[string]*Backend),
			}

			modelCfg := config.ModelConfig{
				Name:   "test-model",
				Url:    tt.modelURL,
				ApiKey: "",
				Model:  "gpt-4",
			}

			err := registry.RegisterBackend("test-backend", modelCfg, true, models.ModelPurposeChat, nil)
			assert.NoError(t, err)

			backend, err := registry.GetBackend("test-backend")
			assert.NoError(t, err)

			status := backend.GetHealthStatus()
			assert.Equal(t, tt.expectedURL, status.HealthCheckURL)
		})
	}
}

// TestBackendHealthStatusThroughLifecycle tests health status through backend lifecycle
func TestBackendHealthStatusThroughLifecycle(t *testing.T) {
	t.Run("complete health check lifecycle", func(t *testing.T) {
		backend := &Backend{
			available:           true,
			healthCheckEnabled:  true,
			consecutiveFailures: 0,
		}

		// Initial state
		assert.True(t, backend.IsHealthy())
		assert.Equal(t, 0, backend.GetConsecutiveFailures())

		// Simulate failed health checks
		backend.UpdateHealthStatus(false)
		assert.Equal(t, 1, backend.GetConsecutiveFailures())
		assert.True(t, backend.IsHealthy())

		backend.UpdateHealthStatus(false)
		assert.Equal(t, 2, backend.GetConsecutiveFailures())
		assert.True(t, backend.IsHealthy())

		// Third failure - should be unhealthy
		backend.UpdateHealthStatus(false)
		assert.Equal(t, 3, backend.GetConsecutiveFailures())
		assert.False(t, backend.IsHealthy())

		// Successful health check resets failures
		backend.UpdateHealthStatus(true)
		assert.Equal(t, 0, backend.GetConsecutiveFailures())
		assert.True(t, backend.IsHealthy())
	})

	t.Run("availability and health status interaction", func(t *testing.T) {
		backend := &Backend{
			available:           true,
			healthCheckEnabled:  true,
			consecutiveFailures: 0,
		}

		// Initially available and healthy
		assert.True(t, backend.IsAvailable())
		assert.True(t, backend.IsHealthy())

		// After failures, still available but unhealthy
		backend.UpdateHealthStatus(false)
		backend.UpdateHealthStatus(false)
		backend.UpdateHealthStatus(false)
		assert.True(t, backend.IsAvailable())
		assert.False(t, backend.IsHealthy())

		// HealthChecker would call SetBackendAvailability based on health
		if !backend.IsHealthy() {
			backend.SetBackendAvailability(false)
		}
		assert.False(t, backend.IsAvailable())
	})
}

// GetScaledParameters Tests

func TestGetScaledParameters_NilConfig(t *testing.T) {
	backend := &Backend{
		temperature:      0.7,
		topP:             0.9,
		frequencyPenalty: 0.1,
		presencePenalty:  0.2,
		scalingConfig:    nil, // No scaling
	}

	params := backend.GetScaledParameters(0.5)

	assert.InDelta(t, 0.7, params.Temperature, 0.001)
	assert.InDelta(t, 0.9, params.TopP, 0.001)
	assert.InDelta(t, 0.1, params.FrequencyPenalty, 0.001)
	assert.InDelta(t, 0.2, params.PresencePenalty, 0.001)
}

func TestGetScaledParameters_ZeroUtilization(t *testing.T) {
	backend := &Backend{
		temperature:      0.7,
		topP:             0.9,
		frequencyPenalty: 0.1,
		presencePenalty:  0.2,
		scalingConfig: &config.ScalingConfig{
			Temperature:      config.ScalingRange{StartVal: 1.0, EndVal: 0.5, Default: 0.9},
			TopP:             config.ScalingRange{StartVal: 0.95, EndVal: 0.7, Default: 0.8},
			FrequencyPenalty: config.ScalingRange{StartVal: 0.0, EndVal: 1.5, Default: 0.0},
			PresencePenalty:  config.ScalingRange{StartVal: 0.0, EndVal: 1.0, Default: 0.1},
		},
		temperatureScaler:      &parameterscaling.LinearScaler{},
		topPScaler:             &parameterscaling.LinearScaler{},
		frequencyPenaltyScaler: &parameterscaling.PowerScaler{Degree: 3.0},
		presencePenaltyScaler:  &parameterscaling.PowerScaler{Degree: 2.0},
	}

	params := backend.GetScaledParameters(0)

	// Should return defaults
	assert.InDelta(t, 0.9, params.Temperature, 0.001)
	assert.InDelta(t, 0.8, params.TopP, 0.001)
	assert.InDelta(t, 0.0, params.FrequencyPenalty, 0.001)
	assert.InDelta(t, 0.1, params.PresencePenalty, 0.001)
}

func TestGetScaledParameters_NegativeUtilization(t *testing.T) {
	backend := &Backend{
		scalingConfig: &config.ScalingConfig{
			Temperature: config.ScalingRange{StartVal: 1.0, EndVal: 0.5, Default: 0.9},
		},
		temperatureScaler: &parameterscaling.LinearScaler{},
	}

	// Negative utilization should return defaults (same as zero)
	params := backend.GetScaledParameters(-0.5)
	assert.InDelta(t, 0.9, params.Temperature, 0.001)
}

func TestGetScaledParameters_FullUtilization(t *testing.T) {
	backend := &Backend{
		temperature:      0.7,
		topP:             0.9,
		frequencyPenalty: 0.1,
		presencePenalty:  0.2,
		scalingConfig: &config.ScalingConfig{
			Temperature:      config.ScalingRange{StartVal: 1.0, EndVal: 0.5, Default: 0.9},
			TopP:             config.ScalingRange{StartVal: 0.95, EndVal: 0.7, Default: 0.8},
			FrequencyPenalty: config.ScalingRange{StartVal: 0.0, EndVal: 1.5, Default: 0.0},
			PresencePenalty:  config.ScalingRange{StartVal: 0.0, EndVal: 1.0, Default: 0.1},
		},
		temperatureScaler:      &parameterscaling.LinearScaler{},
		topPScaler:             &parameterscaling.LinearScaler{},
		frequencyPenaltyScaler: &parameterscaling.PowerScaler{Degree: 3.0},
		presencePenaltyScaler:  &parameterscaling.PowerScaler{Degree: 2.0},
	}

	params := backend.GetScaledParameters(1.0)

	// Should return endVals (linear scalers at 1.0 = endVal)
	assert.InDelta(t, 0.5, params.Temperature, 0.001)
	assert.InDelta(t, 0.7, params.TopP, 0.001)
	// Power scalers at 1.0 also return endVal
	assert.InDelta(t, 1.5, params.FrequencyPenalty, 0.001)
	assert.InDelta(t, 1.0, params.PresencePenalty, 0.001)
}

func TestGetScaledParameters_HalfUtilization(t *testing.T) {
	backend := &Backend{
		scalingConfig: &config.ScalingConfig{
			Temperature:      config.ScalingRange{StartVal: 1.0, EndVal: 0.5, Default: 0.9},
			TopP:             config.ScalingRange{StartVal: 0.95, EndVal: 0.7, Default: 0.8},
			FrequencyPenalty: config.ScalingRange{StartVal: 0.0, EndVal: 1.5, Default: 0.0},
			PresencePenalty:  config.ScalingRange{StartVal: 0.0, EndVal: 1.0, Default: 0.1},
		},
		temperatureScaler:      &parameterscaling.LinearScaler{},
		topPScaler:             &parameterscaling.LinearScaler{},
		frequencyPenaltyScaler: &parameterscaling.PowerScaler{Degree: 3.0},
		presencePenaltyScaler:  &parameterscaling.PowerScaler{Degree: 2.0},
	}

	params := backend.GetScaledParameters(0.5)

	// Linear scaler at 0.5 = midpoint
	assert.InDelta(t, 0.75, params.Temperature, 0.001)
}

func TestGetScaledParameters_QuarterUtilization(t *testing.T) {
	backend := &Backend{
		scalingConfig: &config.ScalingConfig{
			Temperature:      config.ScalingRange{StartVal: 1.0, EndVal: 0.5, Default: 0.9},
			TopP:             config.ScalingRange{StartVal: 0.95, EndVal: 0.7, Default: 0.8},
			FrequencyPenalty: config.ScalingRange{StartVal: 0.0, EndVal: 1.5, Default: 0.0},
			PresencePenalty:  config.ScalingRange{StartVal: 0.0, EndVal: 1.0, Default: 0.1},
		},
		temperatureScaler:      &parameterscaling.LinearScaler{},
		topPScaler:             &parameterscaling.LinearScaler{},
		frequencyPenaltyScaler: &parameterscaling.PowerScaler{Degree: 3.0},
		presencePenaltyScaler:  &parameterscaling.PowerScaler{Degree: 2.0},
	}

	params := backend.GetScaledParameters(0.25)

	// Linear scaler at 0.25 = 1/4 of the way from startVal to endVal
	// startVal(1.0) + 0.25 * (endVal(0.5) - startVal(1.0)) = 1.0 + 0.25 * (-0.5) = 0.875
	assert.InDelta(t, 0.875, params.Temperature, 0.001)
}

func TestGetScaledParameters_ExceedsOneUtilization(t *testing.T) {
	// Test that utilization > 1.0 is clamped
	backend := &Backend{
		scalingConfig: &config.ScalingConfig{
			Temperature:      config.ScalingRange{StartVal: 1.0, EndVal: 0.5, Default: 0.9},
			TopP:             config.ScalingRange{StartVal: 0.95, EndVal: 0.7, Default: 0.8},
			FrequencyPenalty: config.ScalingRange{StartVal: 0.0, EndVal: 1.5, Default: 0.0},
			PresencePenalty:  config.ScalingRange{StartVal: 0.0, EndVal: 1.0, Default: 0.1},
		},
		temperatureScaler:      &parameterscaling.LinearScaler{},
		topPScaler:             &parameterscaling.LinearScaler{},
		frequencyPenaltyScaler: &parameterscaling.PowerScaler{Degree: 3.0},
		presencePenaltyScaler:  &parameterscaling.PowerScaler{Degree: 2.0},
	}

	params := backend.GetScaledParameters(1.5)

	// Should be clamped to 1.0 by the scaler
	assert.InDelta(t, 0.5, params.Temperature, 0.001)
}

// newTestRegistry returns a fresh BackendRegistry isolated from the package
// global singleton so capability tests cannot leak state into other tests.
func newTestRegistry() *BackendRegistry {
	return &BackendRegistry{backends: make(map[string]*Backend)}
}

// TestRegisterBackend_Capabilities_Explicit_OrderPreserved verifies that
// explicitly listed capabilities are stored verbatim with insertion order
// preserved.
func TestRegisterBackend_Capabilities_Explicit_OrderPreserved(t *testing.T) {
	r := newTestRegistry()
	cfg := config.ModelConfig{
		Name: "m1",
		Capabilities: []models.Capability{
			models.CapabilityImageUnderstanding,
			models.CapabilityText,
			models.CapabilityAudioUnderstanding,
		},
	}
	require.NoError(t, r.RegisterBackend("m1", cfg, true, models.ModelPurposeDefault, nil))

	b, err := r.GetBackend("m1")
	require.NoError(t, err)
	want := []models.Capability{
		models.CapabilityImageUnderstanding,
		models.CapabilityText,
		models.CapabilityAudioUnderstanding,
	}
	assert.Equal(t, want, b.GetCapabilities())
}

// TestRegisterBackend_Capabilities_Empty_DefaultsToText verifies that an
// omitted or empty capabilities list is normalized to [CapabilityText].
func TestRegisterBackend_Capabilities_Empty_DefaultsToText(t *testing.T) {
	r := newTestRegistry()
	cfg := config.ModelConfig{Name: "m1"}
	require.NoError(t, r.RegisterBackend("m1", cfg, true, models.ModelPurposeDefault, nil))

	b, err := r.GetBackend("m1")
	require.NoError(t, err)
	assert.Equal(t, []models.Capability{models.CapabilityText}, b.GetCapabilities())
}

// TestRegisterBackend_Capabilities_TextWithOthers_NoReorder verifies that
// an explicit text entry listed alongside other capabilities is stored
// as-is, without reordering or duplication.
func TestRegisterBackend_Capabilities_TextWithOthers_NoReorder(t *testing.T) {
	r := newTestRegistry()
	cfg := config.ModelConfig{
		Name: "m1",
		Capabilities: []models.Capability{
			models.CapabilityText,
			models.CapabilityVideoUnderstanding,
		},
	}
	require.NoError(t, r.RegisterBackend("m1", cfg, true, models.ModelPurposeDefault, nil))

	b, err := r.GetBackend("m1")
	require.NoError(t, err)
	assert.Equal(t,
		[]models.Capability{models.CapabilityText, models.CapabilityVideoUnderstanding},
		b.GetCapabilities(),
	)
}

// TestRegisterBackend_Capabilities_Duplicates_DedupedFirstWins verifies
// that duplicate entries are deduplicated at registration, insertion order
// is preserved, and the first occurrence wins. Deduplication is not an error.
func TestRegisterBackend_Capabilities_Duplicates_DedupedFirstWins(t *testing.T) {
	r := newTestRegistry()
	cfg := config.ModelConfig{
		Name: "m1",
		Capabilities: []models.Capability{
			models.CapabilityImageUnderstanding,
			models.CapabilityText,
			models.CapabilityImageUnderstanding,
			models.CapabilityText,
			models.CapabilityAudioUnderstanding,
		},
	}
	require.NoError(t, r.RegisterBackend("m1", cfg, true, models.ModelPurposeDefault, nil))

	b, err := r.GetBackend("m1")
	require.NoError(t, err)
	assert.Equal(t,
		[]models.Capability{
			models.CapabilityImageUnderstanding,
			models.CapabilityText,
			models.CapabilityAudioUnderstanding,
		},
		b.GetCapabilities(),
	)
}

// TestRegisterBackend_DefaultInheritsFirstModelCapabilities verifies that a
// backend registered under the name "default" from a given ModelConfig
// exposes that model's normalized capabilities. FillRegistry performs this
// same registration for cfg.Models[0]; this test calls it directly.
func TestRegisterBackend_DefaultInheritsFirstModelCapabilities(t *testing.T) {
	r := newTestRegistry()
	first := config.ModelConfig{
		Name: "first",
		Capabilities: []models.Capability{
			models.CapabilityText,
			models.CapabilityImageUnderstanding,
		},
	}
	require.NoError(t, r.RegisterBackend("first", first, true, models.ModelPurposeDefault, nil))
	require.NoError(t, r.RegisterBackend("default", first, true, models.ModelPurposeDefault, nil))

	b, err := r.GetBackend("default")
	require.NoError(t, err)
	assert.Equal(t,
		[]models.Capability{models.CapabilityText, models.CapabilityImageUnderstanding},
		b.GetCapabilities(),
	)
}

// TestGetCapabilities_ReturnsDefensiveCopy verifies that the slice returned
// by GetCapabilities is independent of the backend's internal storage:
// mutating the returned slice must not affect subsequent reads.
func TestGetCapabilities_ReturnsDefensiveCopy(t *testing.T) {
	r := newTestRegistry()
	cfg := config.ModelConfig{
		Name: "m1",
		Capabilities: []models.Capability{
			models.CapabilityText,
			models.CapabilityImageUnderstanding,
		},
	}
	require.NoError(t, r.RegisterBackend("m1", cfg, true, models.ModelPurposeDefault, nil))

	b, err := r.GetBackend("m1")
	require.NoError(t, err)

	first := b.GetCapabilities()
	first[0] = models.CapabilityVideoUnderstanding
	first = append(first[:0], models.CapabilityAudioUnderstanding)
	assert.Equal(t, []models.Capability{models.CapabilityAudioUnderstanding}, first)

	again := b.GetCapabilities()
	assert.Equal(t,
		[]models.Capability{models.CapabilityText, models.CapabilityImageUnderstanding},
		again,
		"mutating a returned slice must not affect the backend's stored capabilities",
	)
}

// TestBackend_GetName_ReturnsRegistryKey verifies that the name passed to
// RegisterBackend is stored on the Backend and recoverable via GetName(),
// both through the direct GetBackend lookup and the GetBackendByPurpose
// path (which is how callers behind the purpose-based routing retrieve a
// backend without knowing its key).
func TestBackend_GetName_ReturnsRegistryKey(t *testing.T) {
	r := newTestRegistry()
	cfg := config.ModelConfig{Name: "default"}
	require.NoError(t, r.RegisterBackend("default", cfg, true, models.ModelPurposeDefault, nil))

	b, err := r.GetBackend("default")
	require.NoError(t, err)
	assert.Equal(t, "default", b.GetName())

	bp, err := r.GetBackendByPurpose(models.ModelPurposeDefault)
	require.NoError(t, err)
	assert.Equal(t, "default", bp.GetName())
}

// TestRegisterBackend_ThinkingMode_Empty_DefaultsToXHigh verifies that an
// omitted thinking mode normalizes to the fork default (xhigh) at
// registration, so every backend carries a concrete mode.
func TestRegisterBackend_ThinkingMode_Empty_DefaultsToXHigh(t *testing.T) {
	r := newTestRegistry()
	cfg := config.ModelConfig{Name: "m1"}
	require.NoError(t, r.RegisterBackend("m1", cfg, true, models.ModelPurposeDefault, nil))

	b, err := r.GetBackend("m1")
	require.NoError(t, err)
	assert.Equal(t, llms.ThinkingModeXHigh, b.GetThinkingMode())
}

// TestRegisterBackend_ThinkingMode_ExplicitValue_StoredConverted verifies
// that an explicit config value is stored as the fork type, both through
// GetBackend and the GetBackendByPurpose routing path.
func TestRegisterBackend_ThinkingMode_ExplicitValue_StoredConverted(t *testing.T) {
	r := newTestRegistry()
	cfg := config.ModelConfig{Name: "m1", ThinkingMode: "low"}
	require.NoError(t, r.RegisterBackend("m1", cfg, true, models.ModelPurposeDefault, nil))

	b, err := r.GetBackend("m1")
	require.NoError(t, err)
	assert.Equal(t, llms.ThinkingModeLow, b.GetThinkingMode())

	bp, err := r.GetBackendByPurpose(models.ModelPurposeDefault)
	require.NoError(t, err)
	assert.Equal(t, llms.ThinkingModeLow, bp.GetThinkingMode())
}

// TestRegisterBackend_ThinkingMode_ExplicitNone_NotReDefaulted verifies
// that an explicit "none" survives registration and reads back as
// ThinkingModeNone: the accessor never re-defaults an unset-looking value.
func TestRegisterBackend_ThinkingMode_ExplicitNone_NotReDefaulted(t *testing.T) {
	r := newTestRegistry()
	cfg := config.ModelConfig{Name: "m1", ThinkingMode: "none"}
	require.NoError(t, r.RegisterBackend("m1", cfg, true, models.ModelPurposeDefault, nil))

	b, err := r.GetBackend("m1")
	require.NoError(t, err)
	assert.Equal(t, llms.ThinkingModeNone, b.GetThinkingMode())
}
