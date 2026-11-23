package dreaming

import (
	"fmt"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCoordinatorUnconfiguredChatSkipsWithoutEffects(t *testing.T) {
	for _, tc := range []struct {
		name string
		jobs []config.DreamingJobConfig
	}{
		{name: "removed job"},
		{name: "only another chat is enabled", jobs: []config.DreamingJobConfig{{ChatID: "123"}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, harnessOptions{bufferFiles: 1, poolSubmitErr: agentpool.ErrPoolFull})
			h.coord.cfg.Jobs = tc.jobs

			status := h.coord.RunDreaming(t.Context(), testChatID, testJobName)

			assert.Equal(t, models.StatusCompleted, status)
			assert.Zero(t, h.gate.callCount(), "an unconfigured chat must be skipped before run admission")
			assert.Empty(t, h.buf.recordedCalls(), "retained input must not be inspected or purged")
			assert.Equal(t, 1, h.buf.fileCount())
			assert.Zero(t, h.pool.count())
			assert.False(t, h.guardHeld())
			assert.NotEmpty(t, findMessages(h.logs, "no dreaming job is configured"))
		})
	}
}

func TestSummarizationStagesUseConfiguredThinkingMode(t *testing.T) {
	for _, stage := range []string{stageTail, stageConsolidator} {
		for _, mode := range []llms.ThinkingMode{llms.ThinkingModeLow, llms.ThinkingModeHigh} {
			t.Run(fmt.Sprintf("%s/%s", stage, mode), func(t *testing.T) {
				rig, pool, src := newFakePoolRig(t, newBaseExecutor(t))
				registry := core.GetBackendRegistry()
				base, err := registry.GetBackend(fakePoolBackend)
				require.NoError(t, err)
				const name = "dreaming-test-configured-thinking"
				require.NoError(t, registry.RegisterBackend(name,
					config.ModelConfig{Name: name, ThinkingMode: string(mode)},
					true, models.ModelPurposeSummarization, base.GetLLM()))
				t.Cleanup(func() { require.NoError(t, registry.RemoveBackend(name)) })
				backend, err := registry.GetBackend(name)
				require.NoError(t, err)
				backends := &recordingBackends{backend: backend}
				rig.coord.registry = backends
				src.Backends = backends

				done := runPassAsync(func() error {
					if stage == stageTail {
						_, err := rig.coord.summarizeTail(t.Context(), rig.run, nil, passLog(rig.coord))
						return err
					}
					_, err := rig.coord.runConsolidator(t.Context(), rig.run, passLog(rig.coord), src, nil)
					return err
				})
				task := pool.awaitSubmission(t)
				opts := callOptions(t, task.LLMOptions)
				thinking, ok := opts.Metadata["thinking_config"].(*llms.ThinkingConfig)
				assert.True(t, ok, "the submitted generation must carry the backend's thinking configuration")
				if ok {
					assert.Equal(t, mode, thinking.Mode)
				}
				assert.Empty(t, opts.Tools, "summarization remains tool-free")
				task.OnComplete(textResult(consolidatorSentinel))
				require.NoError(t, awaitPass(t, done))
				rig.coord.guard.finish(rig.run)
			})
		}
	}
}
