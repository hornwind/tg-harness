package core

import (
	"crypto/sha256"
	"fmt"
	"net/url"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	parameterscaling "github.com/hornwind/tg-harness/pkg/parameter-scaling"
)

var (
	log = logging.GetLogger()

	// Global llm registry instance
	globalRegistry *BackendRegistry
)

const autoCompactTriggerPercentage = 75

// BackendRegistry implements a registry for managing LmBackend instances
type BackendRegistry struct {
	backends map[string]*Backend
	// order records registration order so configuration order is stable even
	// though backends is a map. Protected by mu.
	order []string
	mu    sync.RWMutex
}

// HealthStatus represents the current health status of a backend
type HealthStatus struct {
	Available           bool      `json:"available"`
	HealthCheckEnabled  bool      `json:"healthCheckEnabled"`
	LastHealthCheck     time.Time `json:"lastHealthCheck"`
	ConsecutiveFailures int       `json:"consecutiveFailures"`
	HealthCheckURL      string    `json:"healthCheckURL"`
}

type Backend struct {
	chatOrigin          messagestorage.Origin
	name                string // registry key, set once at registration; read-only thereafter, safe to read without the mutex
	available           bool
	healthCheckEnabled  bool
	temperature         float32
	topP                float32
	frequencyPenalty    float32
	presencePenalty     float32
	llmBackend          *openai.LLM
	contextLength       int
	maxTokens           int
	triggerCompactionAt int
	consecutiveFailures int

	// Parameter scaling fields
	scalingConfig          *config.ScalingConfig            // Scaling configuration (nil = disabled)
	temperatureScaler      parameterscaling.ParameterScaler // Scaler for temperature
	topPScaler             parameterscaling.ParameterScaler // Scaler for topP
	frequencyPenaltyScaler parameterscaling.ParameterScaler // Scaler for frequency penalty
	presencePenaltyScaler  parameterscaling.ParameterScaler // Scaler for presence penalty

	purpose         models.ModelPurpose
	capabilities    []models.Capability
	thinkingMode    llms.ThinkingMode // set once at registration; read-only thereafter, safe to read without the mutex
	healthCheckURL  string
	apiKey          string // API key for authentication in health checks
	lastHealthCheck time.Time
	mu              sync.RWMutex

	// The following fields are set once at registration and are read-only
	// thereafter, so they are safe to read without the mutex.
	registrationOrigin string
	automaticAlias     bool
	requestTimeout     time.Duration

	// jsonSchemaResponseFormat records the ModelConfig structured-output
	// switch; set once at registration; read-only thereafter, safe to
	// read without the mutex.
	jsonSchemaResponseFormat bool
}

// ChatOrigin identifies the configured target independently of its registry alias.
// Endpoint routing and credential changes behind the same endpoint/model are invisible.
func (b *Backend) ChatOrigin() messagestorage.Origin { return b.chatOrigin }

func configuredChatOrigin(model config.ModelConfig) messagestorage.Origin {
	endpoint := strings.TrimSuffix(model.URL, "/")
	if endpoint == "" {
		endpoint = "https://api.openai.com/v1"
	}
	if parsed, err := url.Parse(endpoint); err == nil {
		parsed.User = nil
		parsed.Fragment = ""
		parsed.Scheme = strings.ToLower(parsed.Scheme)
		parsed.Host = strings.ToLower(parsed.Host)
		endpoint = parsed.String()
	}
	fingerprint := sha256.Sum256([]byte(endpoint))
	return messagestorage.Origin{API: "openai_chat", Backend: fmt.Sprintf("chat-%x", fingerprint), Model: model.Model}
}

// GetName returns the backend's registry key (e.g. "default").
func (b *Backend) GetName() string {
	return b.name
}

// ConfigurationOrigin identifies the configuration entry that produced this
// backend. Distinct explicit registrations have distinct origins even when
// endpoint, model and credentials match. A synthesized default alias shares
// the origin of the entry it mirrors. The value contains no credentials.
func (b *Backend) ConfigurationOrigin() string {
	return b.registrationOrigin
}

// IsAutomaticAlias reports whether the backend was synthesized as the
// automatic default alias of a configured entry.
func (b *Backend) IsAutomaticAlias() bool {
	return b.automaticAlias
}

// GetRequestTimeout returns the per-request timeout derived from the model
// configuration, normalized with the same default used by the HTTP client.
func (b *Backend) GetRequestTimeout() time.Duration {
	return b.requestTimeout
}

// SetBackendAvailability sets the availability status of a backend (thread-safe)
func (b *Backend) SetBackendAvailability(available bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.available = available
}

// IsAvailable checks if the backend is available (thread-safe)
func (b *Backend) IsAvailable() bool {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.available
}

// SetTemperature sets the temperature for the backend
func (b *Backend) SetTemperature(temperature float32) {
	b.temperature = temperature
}

// GetTemperature gets the temperature for the backend
func (b *Backend) GetTemperature() float32 {
	return b.temperature
}
func (b *Backend) GetTopP() float32 {
	return b.topP
}
func (b *Backend) GetFrequencyPenalty() float32 {
	return b.frequencyPenalty
}
func (b *Backend) GetPresencePenalty() float32 {
	return b.presencePenalty
}

func (b *Backend) GetPurpose() models.ModelPurpose {
	return b.purpose
}

// GetCapabilities returns the backend's capabilities as a defensive copy.
// The slice is always non-empty for any backend created via RegisterBackend
// (it contains at least CapabilityText). Callers may mutate the returned
// slice without affecting the backend.
func (b *Backend) GetCapabilities() []models.Capability {
	out := make([]models.Capability, len(b.capabilities))
	copy(out, b.capabilities)
	return out
}
func (b *Backend) GetContextLength() int {
	return b.contextLength
}

// GetMaxTokens returns the configured maximum-token planning hint from
// ModelConfig.MaxTokens. Zero means unset. It is a planning value only and
// must not override actual generation parameters.
func (b *Backend) GetMaxTokens() int {
	return b.maxTokens
}

func (b *Backend) GetTriggerCompactionAt() int {
	return b.triggerCompactionAt
}

// GetThinkingMode returns the backend's thinking mode. Always concrete:
// registration replaces an empty config value with the default (xhigh).
func (b *Backend) GetThinkingMode() llms.ThinkingMode {
	return b.thinkingMode
}

// SupportsJSONSchemaResponseFormat reports whether this backend opted
// into native per-call json_schema response formats via its ModelConfig.
func (b *Backend) SupportsJSONSchemaResponseFormat() bool {
	return b.jsonSchemaResponseFormat
}

func (b *Backend) GetLLM() *openai.LLM {
	return b.llmBackend
}

// ScaledParameters holds the calculated parameter values after scaling.
// These values are ready to be passed directly to LLM options.
type ScaledParameters struct {
	Temperature      float64
	TopP             float64
	FrequencyPenalty float64
	PresencePenalty  float64
}

// GetScaledParameters calculates scaled parameters based on utilization.
// utilization must be in range [0.0, 1.0] - caller is responsible for clamping
// via parameterscaling.Ratio() or equivalent.
//
// Behavior:
//   - If scalingConfig is nil (scaling disabled), returns fixed values from backend config
//   - If utilization <= 0 (new conversation), returns Default values from scaling config
//   - Otherwise, scales each parameter using its configured scaler
//
// The method uses different scaling algorithms per parameter type:
//   - Temperature: Linear (uniform transition)
//   - TopP: Linear (uniform transition)
//   - FrequencyPenalty: Power(d3) (delayed acceleration, aggressive at high utilization)
//   - PresencePenalty: Power(d2) (moderate delay, smoother transition)
func (b *Backend) GetScaledParameters(utilization float64) ScaledParameters {
	// If no scaling config, return fixed values
	if b.scalingConfig == nil {
		return ScaledParameters{
			Temperature:      float64(b.temperature),
			TopP:             float64(b.topP),
			FrequencyPenalty: float64(b.frequencyPenalty),
			PresencePenalty:  float64(b.presencePenalty),
		}
	}

	// If utilization <= 0, return defaults (new conversation)
	if utilization <= 0 {
		return ScaledParameters{
			Temperature:      float64(b.scalingConfig.Temperature.Default),
			TopP:             float64(b.scalingConfig.TopP.Default),
			FrequencyPenalty: float64(b.scalingConfig.FrequencyPenalty.Default),
			PresencePenalty:  float64(b.scalingConfig.PresencePenalty.Default),
		}
	}

	// Scale each parameter - scalers clamp utilization internally as safety net
	return ScaledParameters{
		Temperature: b.temperatureScaler.Scale(
			float64(b.scalingConfig.Temperature.StartVal),
			float64(b.scalingConfig.Temperature.EndVal),
			utilization),
		TopP: b.topPScaler.Scale(
			float64(b.scalingConfig.TopP.StartVal),
			float64(b.scalingConfig.TopP.EndVal),
			utilization),
		FrequencyPenalty: b.frequencyPenaltyScaler.Scale(
			float64(b.scalingConfig.FrequencyPenalty.StartVal),
			float64(b.scalingConfig.FrequencyPenalty.EndVal),
			utilization),
		PresencePenalty: b.presencePenaltyScaler.Scale(
			float64(b.scalingConfig.PresencePenalty.StartVal),
			float64(b.scalingConfig.PresencePenalty.EndVal),
			utilization),
	}
}

// IsHealthy returns true if health check is enabled and consecutive failures are below threshold
func (b *Backend) IsHealthy() bool {
	b.mu.RLock()
	defer b.mu.RUnlock()

	// If health checks are disabled, consider it healthy
	if !b.healthCheckEnabled {
		return true
	}

	// Default threshold is 3 consecutive failures
	const maxFailures = 3
	return b.consecutiveFailures < maxFailures
}

// GetHealthStatus returns a snapshot of the backend's health status
func (b *Backend) GetHealthStatus() HealthStatus {
	b.mu.RLock()
	defer b.mu.RUnlock()

	return HealthStatus{
		Available:           b.available,
		HealthCheckEnabled:  b.healthCheckEnabled,
		LastHealthCheck:     b.lastHealthCheck,
		ConsecutiveFailures: b.consecutiveFailures,
		HealthCheckURL:      b.healthCheckURL,
	}
}

// UpdateHealthStatus updates the health check status after a check
func (b *Backend) UpdateHealthStatus(success bool) {
	b.mu.Lock()
	defer b.mu.Unlock()

	b.lastHealthCheck = time.Now()
	if success {
		b.consecutiveFailures = 0
	} else {
		b.consecutiveFailures++
	}
}

// GetLastHealthCheck returns the timestamp of the last health check
func (b *Backend) GetLastHealthCheck() time.Time {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.lastHealthCheck
}

// GetConsecutiveFailures returns the count of consecutive health check failures
func (b *Backend) GetConsecutiveFailures() int {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.consecutiveFailures
}

// GetAPIKey returns the API key for the backend (thread-safe)
// This is used for authentication in health checks and should be handled securely.
func (b *Backend) GetAPIKey() string {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return b.apiKey
}

// NewBackendRegistry creates a new backend registry and sets it as global
func newBackendRegistry() *BackendRegistry {
	registry := &BackendRegistry{
		backends: make(map[string]*Backend),
	}
	globalRegistry = registry
	log.Infof("global backend registry created and set")
	return registry
}

// GetBackendRegistry returns the global backend registry instance
func GetBackendRegistry() *BackendRegistry {
	if globalRegistry == nil {
		log.Warn("global registry is nil, creating new one")
		return newBackendRegistry()
	}
	return globalRegistry
}

// normalizeCapabilities deduplicates a capability list preserving order (first
// occurrence wins) and applies the text default: an empty input becomes
// [CapabilityText]. The registry trusts that values were validated at config
// load and does not re-check them here.
func normalizeCapabilities(in []models.Capability) []models.Capability {
	seen := make(map[models.Capability]struct{})
	out := make([]models.Capability, 0, len(in))
	for _, c := range in {
		if _, dup := seen[c]; dup {
			continue
		}
		seen[c] = struct{}{}
		out = append(out, c)
	}
	if len(out) == 0 {
		out = []models.Capability{models.CapabilityText}
	}
	return out
}

// registrationMetadata carries provenance recorded alongside a backend.
// Explicit registrations use the registry key as their origin; FillRegistry
// marks the synthesized default alias with the origin of the entry it clones.
type registrationMetadata struct {
	origin         string
	automaticAlias bool
}

// RegisterBackend registers a new backend with the system
func (r *BackendRegistry) RegisterBackend(name string, model config.ModelConfig, available bool, purpose models.ModelPurpose, backend *openai.LLM) error {
	return r.registerBackend(name, model, available, purpose, backend, registrationMetadata{origin: name})
}

func (r *BackendRegistry) registerBackend(name string, model config.ModelConfig, available bool, purpose models.ModelPurpose, backend *openai.LLM, meta registrationMetadata) error {
	if name == "" {
		log.Error("backend name cannot be empty")
		return fmt.Errorf("backend name cannot be empty")
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if r.backends == nil {
		r.backends = make(map[string]*Backend)
	}

	// Check if backend already exists
	if _, exists := r.backends[name]; exists {
		log.Warnf("backend %s already exists, overwriting", name)
	}
	if !slices.Contains(r.order, name) {
		r.order = append(r.order, name)
	}

	origin := meta.origin
	if origin == "" {
		origin = name
	}

	// Derive health check URL from model URL
	healthCheckURL := model.URL
	if healthCheckURL != "" {
		healthCheckURL = healthCheckURL + "/models"
	}

	// Initialize scalers if scaling config is provided
	var scaling *config.ScalingConfig
	var tempScaler, topPScaler, freqScaler, presScaler parameterscaling.ParameterScaler

	if model.Scaling != nil {
		scaling = model.Scaling
		tempScaler = &parameterscaling.LinearScaler{}
		topPScaler = &parameterscaling.LinearScaler{}
		freqScaler, _ = parameterscaling.NewPowerScaler(3.0) //nolint:errcheck // degree=2.0 always valid
		presScaler, _ = parameterscaling.NewPowerScaler(3.0) //nolint:errcheck // degree=3.0 always valid
		log.Debugf("parameter scaling enabled for backend %s", name)
	}

	// Default trigger compaction at 75% of context length if not provided
	if model.TriggerCompactionAt == 0 {
		model.TriggerCompactionAt = model.ContextLength * autoCompactTriggerPercentage / 100
	}

	// An unset thinking mode normalizes to the fork default so every
	// backend carries a concrete mode; an explicit value was already
	// validated by config load, so the conversion cannot fail.
	thinkingMode := llms.ThinkingMode(model.ThinkingMode)
	if model.ThinkingMode == "" {
		thinkingMode = llms.ThinkingModeXHigh
	}

	r.backends[name] = &Backend{
		chatOrigin:          configuredChatOrigin(model),
		name:                name,
		available:           available,
		temperature:         model.Temperature,
		topP:                model.TopP,
		frequencyPenalty:    model.FrequencyPenalty,
		presencePenalty:     model.PresencePenalty,
		contextLength:       model.ContextLength,
		maxTokens:           model.MaxTokens,
		triggerCompactionAt: model.TriggerCompactionAt,
		purpose:             config.NormalizePurpose(purpose),
		capabilities:        normalizeCapabilities(model.Capabilities),
		thinkingMode:        thinkingMode,
		llmBackend:          backend,
		healthCheckEnabled:  false,       // Default to disabled for backward compatibility
		lastHealthCheck:     time.Time{}, // Zero value
		consecutiveFailures: 0,
		healthCheckURL:      healthCheckURL,
		apiKey:              model.APIKey,
		// Parameter scaling fields
		scalingConfig:          scaling,
		temperatureScaler:      tempScaler,
		topPScaler:             topPScaler,
		frequencyPenaltyScaler: freqScaler,
		presencePenaltyScaler:  presScaler,

		jsonSchemaResponseFormat: model.JSONSchemaResponseFormat,

		registrationOrigin: origin,
		automaticAlias:     meta.automaticAlias,
		requestTimeout:     resolveRequestTimeout(model.RequestTimeout),
	}
	log.Infof("backend %s registered successfully", name)
	return nil
}

// GetBackend retrieves a backend by name
func (r *BackendRegistry) GetBackend(name string) (*Backend, error) {
	if name == "" {
		log.Error("backend name cannot be empty")
		return nil, fmt.Errorf("backend name cannot be empty")
	}

	r.mu.RLock()
	defer r.mu.RUnlock()

	backend, exists := r.backends[name]
	if !exists {
		log.Debugf("backend %s not found", name)
		return nil, fmt.Errorf("backend %s not found", name)
	}

	log.Debugf("backend %s retrieved successfully", name)
	return backend, nil
}

// GetBackendByPurpose retrieves the first registered backend for the purpose,
// falling back to the backend named "default".
func (r *BackendRegistry) GetBackendByPurpose(purpose models.ModelPurpose) (*Backend, error) {
	purpose = config.NormalizePurpose(purpose)
	r.mu.RLock()
	backend := r.backendByPurposeLocked(purpose)
	defaultBackend := r.backends["default"]
	r.mu.RUnlock()

	if backend != nil {
		log.WithString("purpose", string(purpose)).Debug("backend retrieved by purpose")
		return backend, nil
	}

	log.WithString("purpose", string(purpose)).Warn("backend with requested purpose not found")
	if defaultBackend == nil {
		return nil, fmt.Errorf("backend default not found")
	}
	return defaultBackend, nil
}

// backendByPurposeLocked looks up a normalized purpose without fallback.
// The caller holds r.mu for reading.
func (r *BackendRegistry) backendByPurposeLocked(purpose models.ModelPurpose) *Backend {
	for _, name := range r.order {
		if backend := r.backends[name]; backend != nil && backend.purpose == purpose {
			return backend
		}
	}
	return nil
}

// OrderedBackends returns a snapshot of the registered backends in
// configuration order. All mutations go through RegisterBackend and
// RemoveBackend under r.mu, which keeps r.order aligned with r.backends;
// re-registering an existing name replaces the backend without moving its
// position.
func (r *BackendRegistry) OrderedBackends() []*Backend {
	r.mu.RLock()
	defer r.mu.RUnlock()

	ordered := make([]*Backend, 0, len(r.order))
	for _, name := range r.order {
		if backend, ok := r.backends[name]; ok {
			ordered = append(ordered, backend)
		}
	}
	return ordered
}

// ListBackends returns all registered backend names
func (r *BackendRegistry) ListBackends() []string {
	r.mu.RLock()
	defer r.mu.RUnlock()

	backends := make([]string, 0, len(r.backends))
	for name := range r.backends {
		backends = append(backends, name)
	}

	log.Debugf("listed %d backends: %v", len(backends), backends)
	return backends
}

// RemoveBackend removes a backend from the registry
func (r *BackendRegistry) RemoveBackend(name string) error {
	if name == "" {
		log.Error("backend name cannot be empty")
		return fmt.Errorf("backend name cannot be empty")
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	if _, exists := r.backends[name]; !exists {
		log.Debugf("backend %s not found for removal", name)
		return fmt.Errorf("backend %s not found", name)
	}

	delete(r.backends, name)
	r.order = slices.DeleteFunc(r.order, func(existing string) bool {
		return existing == name
	})
	log.Infof("backend %s removed successfully", name)
	return nil
}

// SetBackendAvailability sets the availability status of a backend (thread-safe)
// This method uses the registry mutex to ensure thread-safe updates to the backend's availability field.
// It is intended to be called by the HealthChecker after each health check.
func (r *BackendRegistry) SetBackendAvailability(name string, available bool) error {
	if name == "" {
		log.Error("backend name cannot be empty")
		return fmt.Errorf("backend name cannot be empty")
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	backend, exists := r.backends[name]
	if !exists {
		log.Debugf("backend %s not found for availability update", name)
		return fmt.Errorf("backend %s not found", name)
	}

	// Use backend's mutex for the actual field update
	backend.mu.Lock()
	backend.available = available
	backend.mu.Unlock()

	log.Infof("backend %s availability set to %v", name, available)
	return nil
}
