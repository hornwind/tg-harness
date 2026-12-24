package sessionrewrite_test

import (
	"os"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/sessionrewrite"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

func TestNewSession_RequiresRegistryAndPool(t *testing.T) {
	compaction := config.CompactionConfig{
		Enabled:      true,
		TriggerRatio: 0.75,
		TargetRatio:  0.5,
		ArchiveDir:   t.TempDir(),
	}
	layout := sessioncompact.NewMinimalLayout(1)

	_, err := sessionrewrite.NewSession(sessionrewrite.SessionParams{
		Compaction: compaction, Pool: &agentpool.AgentPool{}, BackendName: "work",
		ContextTokens: 1000, Layout: layout, Identity: "id",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "backend registry")

	_, err = sessionrewrite.NewSession(sessionrewrite.SessionParams{
		Compaction: compaction, Registry: core.GetBackendRegistry(), BackendName: "work",
		ContextTokens: 1000, Layout: layout, Identity: "id",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "agent pool")
}

func TestNewSession_ReportsLimitFailureWithBackendAndRange(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	t.Cleanup(pool.StopAndWait)
	_, err := sessionrewrite.NewSession(sessionrewrite.SessionParams{
		Compaction: config.CompactionConfig{
			Enabled:      true,
			TriggerRatio: 0.75,
			TargetRatio:  0.5,
			ArchiveDir:   t.TempDir(),
		},
		Registry:      core.GetBackendRegistry(),
		Pool:          pool,
		BackendName:   "tiny-worker",
		ContextTokens: 2,
		Layout:        sessioncompact.NewMinimalLayout(1),
		Identity:      "tiny",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), `backend "tiny-worker"`)
	assert.Contains(t, err.Error(), "context_length=2")
	assert.Contains(t, err.Error(), "allowed range")
}

func TestNewSession_BuildsSessionWithColdState(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	t.Cleanup(pool.StopAndWait)
	archiveDir := t.TempDir()
	appSession, err := sessionrewrite.NewSession(sessionrewrite.SessionParams{
		Compaction: config.CompactionConfig{
			Enabled:      true,
			TriggerRatio: 0.75,
			TargetRatio:  0.5,
			ArchiveDir:   archiveDir,
		},
		Registry:      core.GetBackendRegistry(),
		Pool:          pool,
		BackendName:   "worker",
		ContextTokens: 20000,
		MaxTokensHint: 1000,
		Layout:        sessioncompact.NewMinimalLayout(2),
		Identity:      "archive/identity",
		ChatID:        77,
		TaskTimeout:   time.Minute,
	})
	require.NoError(t, err)
	require.NotNil(t, appSession)
	assert.NotNil(t, appSession.Session)
	assert.NotNil(t, appSession.Rewriter)

	// Constructing state must not touch the archive directory.
	entries, readErr := os.ReadDir(archiveDir)
	require.NoError(t, readErr)
	assert.Empty(t, entries)
}

func TestAgentPoolTaskTimeout(t *testing.T) {
	assert.Equal(t, 60*time.Minute, sessionrewrite.AgentPoolTaskTimeout(nil))
	assert.Equal(t, 60*time.Minute, sessionrewrite.AgentPoolTaskTimeout(&config.Config{}))
	assert.Equal(t, 45*time.Minute, sessionrewrite.AgentPoolTaskTimeout(&config.Config{
		AgentPool: config.AgentPoolConfig{TaskTimeout: "45m"},
	}))
	assert.Equal(t, 60*time.Minute, sessionrewrite.AgentPoolTaskTimeout(&config.Config{
		AgentPool: config.AgentPoolConfig{TaskTimeout: "invalid"},
	}))
	assert.Equal(t, 60*time.Minute, sessionrewrite.AgentPoolTaskTimeout(&config.Config{
		AgentPool: config.AgentPoolConfig{TaskTimeout: "-5m"},
	}))
}
