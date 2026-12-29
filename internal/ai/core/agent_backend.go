package core

import (
	"fmt"
	"slices"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
)

// AgentBackendOptions lists the optional backend preferences in priority order.
// ConfiguredName is an exact registry key. The final candidate is always the
// registry key "default".
type AgentBackendOptions struct {
	AgentName         string
	FilePurpose       models.ModelPurpose
	ConfiguredPurpose models.ModelPurpose
	ConfiguredName    string
	FallbackPurpose   models.ModelPurpose
}

// ResolveAgentBackend selects the first registered backend for the agent.
func (r *BackendRegistry) ResolveAgentBackend(opts AgentBackendOptions) (*Backend, error) {
	backend, misses := r.agentBackend(opts)
	if backend == nil {
		return nil, fmt.Errorf("backend default not found")
	}

	selectionLog := log.WithString("agent_name", opts.AgentName).
		WithString("selected_backend", backend.GetName()).
		WithString("selected_purpose", string(backend.GetPurpose()))
	selectionLog.Debug("selected agent backend")
	for _, purpose := range misses {
		selectionLog.WithString("requested_purpose", string(purpose)).Warn("requested agent backend purpose not found")
	}
	return backend, nil
}

func (r *BackendRegistry) agentBackend(opts AgentBackendOptions) (*Backend, []models.ModelPurpose) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	var misses []models.ModelPurpose
	for _, requested := range []models.ModelPurpose{opts.FilePurpose, opts.ConfiguredPurpose} {
		purpose := config.NormalizePurpose(requested)
		if purpose == "" || slices.Contains(misses, purpose) {
			continue
		}
		if backend := r.backendByPurposeLocked(purpose); backend != nil {
			return backend, misses
		}
		misses = append(misses, purpose)
		if purpose == models.ModelPurposeDefault {
			return r.backends["default"], misses
		}
	}
	if backend := r.backends[opts.ConfiguredName]; backend != nil {
		return backend, misses
	}
	if purpose := config.NormalizePurpose(opts.FallbackPurpose); purpose != "" && !slices.Contains(misses, purpose) {
		if backend := r.backendByPurposeLocked(purpose); backend != nil {
			return backend, misses
		}
	}
	return r.backends["default"], misses
}
