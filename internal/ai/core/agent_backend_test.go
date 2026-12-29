package core

import (
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
)

func TestBackendPurposeNormalizesRegistrationAndLookup(t *testing.T) {
	registry := &BackendRegistry{}
	require.NoError(t, registry.RegisterBackend("default", config.ModelConfig{}, true, models.ModelPurposeDefault, nil))
	require.NoError(t, registry.RegisterBackend("Coding", config.ModelConfig{}, false, " CoDing ", nil))

	got, err := registry.GetBackendByPurpose("  CODING ")
	require.NoError(t, err)
	require.Equal(t, "Coding", got.GetName())
	require.Equal(t, models.ModelPurpose("coding"), got.GetPurpose())
	require.False(t, got.IsAvailable())
	_, err = registry.GetBackend("coding")
	require.Error(t, err)
}

func TestBackendPurposeUsesRegistrationOrder(t *testing.T) {
	registry := &BackendRegistry{}
	cfg := config.ModelConfig{}
	require.NoError(t, registry.RegisterBackend("unrelated", cfg, true, models.ModelPurposeChat, nil))
	require.NoError(t, registry.RegisterBackend("first", cfg, false, " Code ", nil))
	require.NoError(t, registry.RegisterBackend("second", cfg, true, "CODE", nil))

	got, err := registry.GetBackendByPurpose("code")
	require.NoError(t, err)
	assert.Equal(t, "first", got.GetName())
	assert.False(t, got.IsAvailable())

	require.NoError(t, registry.RegisterBackend("first", cfg, true, "coDe", nil))
	replacement, err := registry.GetBackendByPurpose("code")
	require.NoError(t, err)
	assert.Equal(t, "first", replacement.GetName())
	assert.NotSame(t, got, replacement)

	require.NoError(t, registry.RegisterBackend("first", cfg, true, "review", nil))
	got, err = registry.GetBackendByPurpose("code")
	require.NoError(t, err)
	assert.Equal(t, "second", got.GetName())
	require.NoError(t, registry.RegisterBackend("first", cfg, true, "code", nil))
	require.NoError(t, registry.RemoveBackend("first"))
	require.NoError(t, registry.RegisterBackend("first", cfg, true, "code", nil))
	got, err = registry.GetBackendByPurpose("code")
	require.NoError(t, err)
	assert.Equal(t, "second", got.GetName())
}

func TestResolveAgentBackendCandidateOrder(t *testing.T) {
	registry := &BackendRegistry{}
	cfg := config.ModelConfig{}
	require.NoError(t, registry.RegisterBackend("Worker", cfg, true, models.ModelPurposeAgent, nil))
	require.NoError(t, registry.RegisterBackend("default", cfg, true, models.ModelPurposeChat, nil))
	require.NoError(t, registry.RegisterBackend("named", cfg, true, models.ModelPurposeVision, nil))
	require.NoError(t, registry.RegisterBackend("Reviewer", cfg, false, " Review ", nil))
	require.NoError(t, registry.RegisterBackend("Coder", cfg, true, "coding", nil))

	zapCore, logs := observer.New(zap.DebugLevel)
	previousLog := log
	log = &logging.Logger{SugaredLogger: zap.New(zapCore).Sugar()}
	t.Cleanup(func() { log = previousLog })

	for _, tt := range []struct {
		name        string
		options     AgentBackendOptions
		wantBackend string
		wantPurpose models.ModelPurpose
		misses      []string
	}{
		{name: "file wins over configured and fallback purposes", options: AgentBackendOptions{FilePurpose: " Coding ", ConfiguredPurpose: "review", FallbackPurpose: "agent"}, wantBackend: "Coder", wantPurpose: "coding"},
		{name: "configured purpose wins", options: AgentBackendOptions{FilePurpose: " Missing ", ConfiguredPurpose: " REVIEW ", FallbackPurpose: "agent"}, wantBackend: "Reviewer", wantPurpose: "review", misses: []string{"missing"}},
		{name: "named preference wins over fallback purpose", options: AgentBackendOptions{FilePurpose: "unknown", ConfiguredName: "named", FallbackPurpose: "agent"}, wantBackend: "named", wantPurpose: "vision", misses: []string{"unknown"}},
		{name: "absent name advances to fallback purpose", options: AgentBackendOptions{ConfiguredName: "Named", FallbackPurpose: "AGENT"}, wantBackend: "Worker", wantPurpose: "agent"},
		{name: "blank explicit values skip", options: AgentBackendOptions{FilePurpose: "  ", ConfiguredPurpose: "\t", FallbackPurpose: "agent"}, wantBackend: "Worker", wantPurpose: "agent"},
		{name: "only attempted distinct missing purposes warn", options: AgentBackendOptions{FilePurpose: "Unknown", ConfiguredPurpose: " unknown ", FallbackPurpose: "also-missing"}, wantBackend: "default", wantPurpose: "chat", misses: []string{"unknown"}},
		{name: "both explicit misses warn", options: AgentBackendOptions{FilePurpose: "one", ConfiguredPurpose: "two", FallbackPurpose: "agent"}, wantBackend: "Worker", wantPurpose: "agent", misses: []string{"one", "two"}},
		{name: "explicit file default skips configured purpose", options: AgentBackendOptions{FilePurpose: " DeFault ", ConfiguredPurpose: "review", FallbackPurpose: "agent"}, wantBackend: "default", wantPurpose: "chat", misses: []string{"default"}},
		{name: "explicit configured default skips fallback purpose", options: AgentBackendOptions{ConfiguredPurpose: " DEFAULT ", FallbackPurpose: "agent"}, wantBackend: "default", wantPurpose: "chat", misses: []string{"default"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_ = logs.TakeAll()
			opts := tt.options
			opts.AgentName = "test-agent"
			got, err := registry.ResolveAgentBackend(opts)
			require.NoError(t, err)
			assert.Equal(t, tt.wantBackend, got.GetName())
			assert.Equal(t, tt.wantPurpose, got.GetPurpose())
			require.Len(t, logs.FilterLevelExact(zap.DebugLevel).FilterMessage("selected agent backend").All(), 1)
			warnings := logs.FilterLevelExact(zap.WarnLevel).All()
			require.Len(t, warnings, len(tt.misses))
			for i, entry := range warnings {
				assert.Equal(t, map[string]any{
					"agent_name": "test-agent", "requested_purpose": tt.misses[i],
					"selected_backend": tt.wantBackend, "selected_purpose": string(tt.wantPurpose),
				}, entry.ContextMap())
			}
		})
	}

	require.NoError(t, registry.RegisterBackend("PurposeDefault", cfg, true, "DEFAULT", nil))
	got, err := registry.ResolveAgentBackend(AgentBackendOptions{FilePurpose: "Default"})
	require.NoError(t, err)
	assert.Equal(t, "PurposeDefault", got.GetName())
	got, err = registry.ResolveAgentBackend(AgentBackendOptions{})
	require.NoError(t, err)
	assert.Equal(t, "default", got.GetName())
	require.NoError(t, registry.RemoveBackend("default"))
	got, err = registry.ResolveAgentBackend(AgentBackendOptions{FilePurpose: "absent"})
	assert.Nil(t, got)
	assert.ErrorContains(t, err, "backend default not found")
}

func TestBackendPurposeConcurrentLookupAndRegistration(t *testing.T) {
	registry := &BackendRegistry{}
	cfg := config.ModelConfig{}
	require.NoError(t, registry.RegisterBackend("default", cfg, true, models.ModelPurposeDefault, nil))
	var workers sync.WaitGroup
	workers.Go(func() {
		for range 32 {
			assert.NoError(t, registry.RegisterBackend("worker", cfg, true, " CODING ", nil))
			assert.NoError(t, registry.RemoveBackend("worker"))
		}
	})
	workers.Go(func() {
		for range 32 {
			got, err := registry.GetBackendByPurpose("coding")
			if assert.NoError(t, err) {
				assert.Contains(t, []string{"worker", "default"}, got.GetName())
			}
			got, err = registry.ResolveAgentBackend(AgentBackendOptions{FallbackPurpose: "coding"})
			if assert.NoError(t, err) {
				assert.Contains(t, []string{"worker", "default"}, got.GetName())
			}
		}
	})
	workers.Wait()
}
