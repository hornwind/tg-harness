package core

import (
	"fmt"
	"net/http"
	"slices"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

// defaultRequestTimeout bounds a single LLM HTTP call when a model does not
// override it via request_timeout. Generous on purpose: above any legitimate
// single call, but frees pool workers from genuinely hung connections.
const defaultRequestTimeout = 15 * time.Minute

// resolveRequestTimeout parses a model's request_timeout string; empty or
// invalid values fall back to defaultRequestTimeout.
func resolveRequestTimeout(s string) time.Duration {
	if s == "" {
		return defaultRequestTimeout
	}
	if d, err := time.ParseDuration(s); err == nil {
		return d
	}
	return defaultRequestTimeout
}

// env "log" already exported

func FillRegistry(cfg *config.Config) error {
	if cfg == nil {
		return fmt.Errorf("config is nil")
	}
	if len(cfg.Models) == 0 {
		return fmt.Errorf("no models configured in config")
	}
	registry := GetBackendRegistry()
	for _, model := range cfg.Models {
		backend, err := openai.New(
			openai.WithModel(model.Model),
			openai.WithBaseURL(model.URL),
			openai.WithToken(model.APIKey),
			openai.WithHTTPClient(&http.Client{Timeout: resolveRequestTimeout(model.RequestTimeout)}),
		)
		if err != nil {
			log.WithError(err).WithString("model", model.Name).Error("Failed to create OpenAI backend")
			continue // Skip registration of invalid backend
		}

		if err := registry.RegisterBackend(model.Name, model, true, model.Purpose, backend); err != nil {
			log.WithError(err).WithString("model", model.Name).Error("Failed to register OpenAI backend")
		}
	}

	backends := registry.ListBackends()
	if !slices.Contains(backends, "default") {
		backend, err := openai.New(
			openai.WithModel(cfg.Models[0].Model),
			openai.WithBaseURL(cfg.Models[0].URL),
			openai.WithToken(cfg.Models[0].APIKey),
			openai.WithHTTPClient(&http.Client{Timeout: resolveRequestTimeout(cfg.Models[0].RequestTimeout)}),
		)
		if err != nil {
			log.WithError(err).Error("Failed to create default OpenAI backend")
		} else {
			origin := cfg.Models[0].Name
			if origin == "" {
				origin = "default"
			}
			meta := registrationMetadata{origin: origin, automaticAlias: true}
			if err := registry.registerBackend("default", cfg.Models[0], true, models.ModelPurposeDefault, backend, meta); err != nil {
				log.WithError(err).Error("Failed to register default OpenAI backend")
			}
		}
	}

	// === SKILL LOADER INITIALIZATION ===
	// Initialize skill loader and scan for skills at startup
	loader := skills.GetLoader()
	if err := loader.Scan(); err != nil {
		log.WithError(err).Warn("failed to scan skills at startup")
		// Non-fatal: application can continue with empty skill registry
	} else {
		log.WithInt("skillCount", len(loader.GetMeta())).
			Info("skills scanned at startup")
	}

	// === AGENT LOADER INITIALIZATION ===
	// Initialize agent loader and scan for agents at startup
	agentLoader := agents.GetLoader()
	if err := agentLoader.Scan(); err != nil {
		log.WithError(err).Warn("failed to scan agents at startup")
		// Non-fatal: application can continue with empty agent registry
	} else {
		log.WithInt("agentCount", len(agentLoader.GetMeta())).
			Info("agents scanned at startup")
	}

	// Initialize health checker if enabled in configuration
	if cfg.HealthCheck.Enabled {
		backends = registry.ListBackends()
		if len(backends) == 0 {
			log.Warn("no backends registered, skipping health checker initialization")
			return nil
		}

		log.WithInt("backendCount", len(backends)).
			Info("health checks enabled, initializing health checker")

		hc := GetHealthChecker()
		if err := hc.StartWithConfig(); err != nil {
			// Log the error but don't prevent the application from starting
			// Health checks are a nice-to-have, not critical for basic operation
			log.WithError(err).Warn("failed to start health checker, continuing without health monitoring")
		} else {
			log.WithInt("backendCount", len(backends)).
				WithInt64("checkInterval", hc.GetCheckInterval().Milliseconds()).
				Info("health checker started successfully")
		}
	} else {
		log.Debug("health checks disabled in configuration")
	}

	return nil
}
