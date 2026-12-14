package tools

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/orchestrator"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const imageGenerationToolName = "image_generation"

// setImageExposureConfig installs a global config for one exposure test and
// restores the previous one on cleanup.
func setImageExposureConfig(t *testing.T, enabled bool, imagesDir string) {
	t.Helper()
	cfg := &config.Config{ImagesDir: imagesDir}
	if enabled {
		cfg.ImageGeneration = config.ImageGenerationConfig{
			Enabled:  true,
			Endpoint: "https://127.0.0.1:18080",
			Model:    "qwen-image-3.0",
		}
	}
	prev := config.GetConfig()
	config.SetConfig(cfg)
	t.Cleanup(func() { config.SetConfig(prev) })
}

// clearImageGenerationRegistration removes a stale registration before the
// test and restores the prior registry state on cleanup. The registry is
// process-global, so "disabled means absent" is only observable after
// clearing a registration left by another fixture.
func clearImageGenerationRegistration(t *testing.T) {
	t.Helper()
	registry := GetLangChainToolRegistry()
	prior, priorErr := registry.GetTool(imageGenerationToolName)
	if priorErr == nil {
		require.NoError(t, registry.RemoveTool(imageGenerationToolName))
	}
	t.Cleanup(func() {
		if priorErr == nil {
			assert.NoError(t, registry.RegisterTool(prior))
			return
		}
		_ = registry.RemoveTool(imageGenerationToolName)
	})
}

// TestImageGenerationExposure_Disabled pins that a disabled nested section
// registers nothing and constructs no adapter. The blocked images path would
// panic in the tool constructor, so a successful executor construction proves
// the constructor was not called.
func TestImageGenerationExposure_Disabled(t *testing.T) {
	clearImageGenerationRegistration(t)
	blocked := filepath.Join(t.TempDir(), "not-a-directory")
	require.NoError(t, os.WriteFile(blocked, []byte("x"), 0644))
	setImageExposureConfig(t, false, blocked)

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err, "disabled must not construct the image tool or touch the images path")
	t.Cleanup(func() { _ = executor.Close() })

	assert.NotContains(t, executor.ListTools(), imageGenerationToolName)
	assert.NotContains(t, schemaNames(executor.GetToolSchemas()), imageGenerationToolName)

	_, err = executor.registry.GetTool(imageGenerationToolName)
	assert.ErrorIs(t, err, ErrToolNotFound)

	aletheiaNames := make([]string, 0)
	for _, tool := range executor.aletheiaTools() {
		aletheiaNames = append(aletheiaNames, tool.Name())
	}
	assert.NotContains(t, aletheiaNames, imageGenerationToolName)
}

// TestImageGenerationExposure_Enabled pins registration, main-surface
// discoverability, and the restricted surfaces importable from this package.
// Wiki compiler and wiki query mirrors are pinned in their own packages.
func TestImageGenerationExposure_Enabled(t *testing.T) {
	clearImageGenerationRegistration(t)
	setImageExposureConfig(t, true, t.TempDir())

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	assert.Contains(t, executor.ListTools(), imageGenerationToolName, "enabled must register the tool")
	registered, err := executor.registry.GetTool(imageGenerationToolName)
	require.NoError(t, err)
	assert.Equal(t, imageGenerationToolName, registered.Name())

	assert.Contains(t, schemaNames(executor.GetToolSchemas()), imageGenerationToolName,
		"enabled must expose the tool on the main schema surface")
	assert.Contains(t, schemaNames(executor.GetFilteredToolSchemas()), imageGenerationToolName,
		"the full main tools array must include the tool")

	probe := &mockLangChainTool{name: "image_exposure_probe", description: "provider fixture"}
	require.NoError(t, executor.registry.RegisterTool(probe))
	t.Cleanup(func() {
		_ = executor.registry.RemoveTool(probe.Name())
	})
	aletheiaNames := make([]string, 0)
	for _, tool := range executor.aletheiaTools() {
		aletheiaNames = append(aletheiaNames, tool.Name())
	}
	assert.NotContains(t, aletheiaNames, imageGenerationToolName, "Aletheia must not receive the tool")
	assert.Contains(t, aletheiaNames, probe.Name(), "the provider must still serve permitted tools")

	assert.Contains(t, orchestrator.ExcludedTools(), imageGenerationToolName)
	assert.Contains(t, lightweight.SubagentExcludedTools, imageGenerationToolName)
	assert.Contains(t, toolsearch.ScopeExclusions(requeststate.ScopeCron, nil), imageGenerationToolName)
	assert.Contains(t, toolsearch.ScopeExclusions(requeststate.ScopeWiki, nil), imageGenerationToolName)
}
