package aletheia

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

type integrationBackendSpec struct {
	name          string
	contextLength int
}

func integrationBackendConfig(generator, verifier, reviser string) config.AletheiaConfig {
	cfg := config.DefaultAletheiaConfig()
	cfg.GeneratorBackend = generator
	cfg.VerifierBackend = verifier
	cfg.ReviserBackend = reviser
	return cfg
}

func requestContainsMarker(req recordedRequest, marker string) bool {
	for _, msg := range req.Messages {
		if strings.Contains(msg.Content, marker) {
			return true
		}
	}
	return false
}

func TestIntegration_BackendResolutionAtConstruction(t *testing.T) {
	cases := []struct {
		name           string
		cfg            config.AletheiaConfig
		register       []integrationBackendSpec
		wantSubstrings []string
	}{
		{
			name:           "unknown generator",
			cfg:            integrationBackendConfig("missing-gen", "", ""),
			register:       []integrationBackendSpec{{name: "it-generator", contextLength: 200000}},
			wantSubstrings: []string{"generator", "missing-gen", "generator_backend"},
		},
		{
			name:           "unknown verifier",
			cfg:            integrationBackendConfig("it-generator", "missing-ver", ""),
			register:       []integrationBackendSpec{{name: "it-generator", contextLength: 200000}},
			wantSubstrings: []string{"verifier", "missing-ver", "verifier_backend"},
		},
		{
			name:           "unknown reviser",
			cfg:            integrationBackendConfig("it-generator", "", "missing-rev"),
			register:       []integrationBackendSpec{{name: "it-generator", contextLength: 200000}},
			wantSubstrings: []string{"reviser", "missing-rev", "reviser_backend"},
		},
		{
			name:           "empty generator",
			cfg:            integrationBackendConfig("", "", ""),
			wantSubstrings: []string{"generator_backend", "generator"},
		},
		{
			name:           "invalid generator capacity",
			cfg:            integrationBackendConfig("bad-cap", "", ""),
			register:       []integrationBackendSpec{{name: "bad-cap", contextLength: 0}},
			wantSubstrings: []string{"generator", "bad-cap", "capacity", "models[].context_length"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			server := newScriptedServer(t)
			registry := &core.BackendRegistry{}
			for _, spec := range tc.register {
				registerIntegrationBackend(t, registry, spec.name, server.URL(), spec.contextLength)
			}
			sink := newIntegrationRecordingSink()

			tool, err := NewTool(Dependencies{
				Config:     tc.cfg,
				Source:     newFixtureToolSource(),
				Registry:   registry,
				Pool:       newIntegrationPool(t),
				Compaction: validCompaction(t),
				Sink:       sink,
			})

			assert.Nil(t, tool)
			require.Error(t, err)
			for _, want := range tc.wantSubstrings {
				assert.Contains(t, err.Error(), want)
			}
			assert.Zero(t, server.count(), "construction validation must not call any model")
			assert.Zero(t, sink.count())
		})
	}
}

func TestIntegration_VerifierReviserInheritGeneratorBackend(t *testing.T) {
	server := newScriptedServer(t,
		roleReply(t, "propose", "DRAFT-MARKER", 100),
		roleReply(t, "revise", "REVISE-FEEDBACK", 100),
		roleReply(t, "propose", "REVISED-MARKER", 100),
		roleReply(t, "approve", "APPROVAL-MARKER", 100),
	)
	cfg := integrationBackendConfig("gen", "", "")
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: server, cfg: cfg, source: newFixtureToolSource(),
	})

	ack, err := tool.Call(
		incomingCallContext(t, 4242, "main-actor"),
		callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
	assert.Equal(t, "REVISED-MARKER", carriage.Msg.Text)

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	requests := server.requests()
	require.Len(t, requests, 4, "all role calls must route to the inherited generator backend")
	assert.True(t, requestContainsMarker(requests[0], "PROBLEM-MARKER"), "generator receives the problem")
	assert.True(t, requestContainsMarker(requests[1], "DRAFT-MARKER"), "verifier receives the first draft")
	assert.True(t, requestContainsMarker(requests[2], "DRAFT-MARKER"), "reviser receives the first draft")
	assert.True(t, requestContainsMarker(requests[2], "REVISE-FEEDBACK"), "reviser receives the verifier feedback")
	assert.True(t, requestContainsMarker(requests[3], "REVISED-MARKER"), "verifier receives the revised candidate")
}

func TestIntegration_CompactionFlagsIgnoreAndBlankArchiveDir(t *testing.T) {
	t.Run("disabled flags with an archive dir still solve", func(t *testing.T) {
		gen := newScriptedServer(t, roleReply(t, "propose", "CANDIDATE-MARKER", 100))
		ver := newScriptedServer(t, roleReply(t, "approve", "APPROVED", 100))
		compaction := config.CompactionConfig{
			Enabled: false, LeafEnabled: false,
			TargetRatio: 0.5, TriggerRatio: 0.75,
			GenerationReserve: 200, ArchiveDir: t.TempDir(),
		}
		tool, sink := newIntegrationToolForTest(t, integrationOptions{
			generator: gen, verifier: ver, compaction: compaction,
			source: newFixtureToolSource(),
		})

		ack, err := tool.Call(
			incomingCallContext(t, 4242, "main-actor"),
			callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
		)
		require.NoError(t, err)
		require.NotEmpty(t, ack)

		offer := waitForOffer(t, sink)
		carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
		assert.Equal(t, "CANDIDATE-MARKER", carriage.Msg.Text)

		waitIntegrationJobIdle(t, tool)
		assert.Equal(t, 1, sink.count())
	})

	t.Run("enabled flags with a blank archive dir fail the admitted job", func(t *testing.T) {
		logs := captureIntegrationLogs(t)
		gen := newScriptedServer(t)
		ver := newScriptedServer(t)
		compaction := config.CompactionConfig{
			Enabled: true, LeafEnabled: true,
			TargetRatio: 0.5, TriggerRatio: 0.75,
			GenerationReserve: 200, ArchiveDir: "",
		}
		tool, sink := newIntegrationToolForTest(t, integrationOptions{
			generator: gen, verifier: ver, compaction: compaction,
			source: newFixtureToolSource(),
		})

		ack, err := tool.Call(
			incomingCallContext(t, 4242, "main-actor"),
			callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
		)
		require.NoError(t, err)
		require.NotEmpty(t, ack)

		offer := waitForOffer(t, sink)
		carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeIntervalResponse)
		assert.Equal(t, genericFailureText, carriage.Msg.Text)
		assertIntegrationOutcomeText(t, carriage.Msg.Text, "archive", "directory", "required")

		waitIntegrationJobIdle(t, tool)
		assert.Equal(t, 1, sink.count())
		assert.Zero(t, gen.count())
		assert.Zero(t, ver.count())

		technical := requireLogEntry(t, logs, zapcore.ErrorLevel, solverFailureLog)
		assertLogFields(t, technical, map[string]any{
			"component": logComponent,
			"stage":     stageConstruct,
			"mode":      "solve",
		})
		assert.NotEmpty(t, technical.ContextMap()["error_category"])

		outcome := integrationOutcomeEntry(t, logs)
		assertLogFields(t, outcome, map[string]any{
			"component": logComponent,
			"mode":      "solve",
			"status":    "",
		})
		assert.NotEmpty(t, outcome.ContextMap()["error_category"])
		assertLogRecordsExclude(t, logs, "archive", "directory is required")
	})
}
