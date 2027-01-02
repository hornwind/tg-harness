package aletheia

import (
	"context"
	"fmt"
	"net/http"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	solver "github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

var (
	integrationFooterSentinels     = []string{"_[Aletheia:", "attempts", "max reached", "verified]_"}
	integrationSessionIdentityExpr = regexp.MustCompile(`(?:generator|verifier|reviser)_[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-`)
)

func assertIntegrationOutcomeText(t *testing.T, text string, forbidden ...string) {
	t.Helper()
	for _, marker := range integrationFooterSentinels {
		assert.NotContains(t, text, marker)
	}
	assert.NotRegexp(t, integrationSessionIdentityExpr, text)
	for _, marker := range forbidden {
		assert.NotContains(t, text, marker)
	}
}

func assertIntegrationEnvelope(t *testing.T, offer integrationOffer, chatID int64, msgType models.MsgType) *models.Carriage {
	t.Helper()
	assert.Equal(t, chatID, offer.chatID)
	require.NotNil(t, offer.carriage)
	assert.Equal(t, chatID, offer.carriage.ChatID)
	assert.Equal(t, msgType, offer.carriage.MsgType)
	require.NotNil(t, offer.carriage.Msg)
	assert.Equal(t, deliveryUsername, offer.carriage.Msg.Username)
	assert.Equal(t, deliveryRole, offer.carriage.Msg.Role)
	_, err := time.Parse(time.RFC1123Z, offer.carriage.Msg.Timestamp)
	assert.NoError(t, err)
	return offer.carriage
}

func integrationSystemText(req recordedRequest) string {
	var parts []string
	for _, msg := range req.Messages {
		if msg.Role == "system" {
			parts = append(parts, msg.Content)
		}
	}
	return strings.Join(parts, "\n")
}

func TestIntegration_SolveApprovedDelivery(t *testing.T) {
	logs := captureIntegrationLogs(t)
	gen := newScriptedServer(t,
		&scriptedReply{
			content:   roleContent(t, "propose", "CANDIDATE-MARKER"),
			reasoning: "REASONING-MARKER", usage: 100,
		},
	)
	ver := newScriptedServer(t, roleReply(t, "approve", "FEEDBACK-MARKER", 100))
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, verifier: ver,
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
	assertIntegrationOutcomeText(t, carriage.Msg.Text, "REASONING-MARKER", "FEEDBACK-MARKER")

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	assert.Equal(t, 1, gen.count())
	assert.Equal(t, 1, ver.count())

	outcome := integrationOutcomeEntry(t, logs)
	assertLogFields(t, outcome, map[string]any{
		"component": logComponent,
		"chat_id":   int64(4242),
		"mode":      "solve",
		"status":    string(solver.Approved),
		"steps":     int64(2),
	})
	duration, ok := outcome.ContextMap()["duration_ms"].(int64)
	require.True(t, ok)
	assert.GreaterOrEqual(t, duration, int64(0))
	assert.NotEmpty(t, outcome.ContextMap()["request_id"])
	assertLogRecordsExclude(t, logs, "PROBLEM-MARKER", "CANDIDATE-MARKER", "FEEDBACK-MARKER", "REASONING-MARKER")
}

func TestIntegration_SolveUnsolvedDelivery(t *testing.T) {
	logs := captureIntegrationLogs(t)
	gen := newScriptedServer(t, roleReply(t, "unsolved", "EXPLANATION-MARKER", 100))
	ver := newScriptedServer(t)
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, verifier: ver, source: newFixtureToolSource(),
	})

	ack, err := tool.Call(
		incomingCallContext(t, 5151, "solve-actor"),
		callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 5151, models.MsgTypeReply)
	assert.Equal(t, "EXPLANATION-MARKER", carriage.Msg.Text)
	assertIntegrationOutcomeText(t, carriage.Msg.Text, "CANDIDATE-MARKER")

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	assert.Equal(t, 1, gen.count())
	assert.Zero(t, ver.count(), "unsolved solve must not call the verifier")
	outcome := integrationOutcomeEntry(t, logs)
	assertLogFields(t, outcome, map[string]any{
		"component": logComponent,
		"chat_id":   int64(5151),
		"mode":      "solve",
		"status":    string(solver.Unsolved),
		"steps":     int64(1),
	})
	assertLogRecordsExclude(t, logs, "PROBLEM-MARKER", "EXPLANATION-MARKER")
}

func TestIntegration_SolveInconclusiveFallbackDelivery(t *testing.T) {
	logs := captureIntegrationLogs(t)
	gen := newScriptedServer(t, roleReply(t, "propose", "CANDIDATE-MARKER", 100))
	ver := newScriptedServer(t, roleReply(t, "inconclusive", "FEEDBACK-MARKER", 100))
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, verifier: ver, source: newFixtureToolSource(),
	})

	ack, err := tool.Call(
		incomingCallContext(t, 4242, "main-actor"),
		callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
	assert.NotEmpty(t, carriage.Msg.Text)
	assert.Equal(t, fallbackExplanationText, carriage.Msg.Text)
	assertIntegrationOutcomeText(t, carriage.Msg.Text, "CANDIDATE-MARKER", "FEEDBACK-MARKER")

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	outcome := integrationOutcomeEntry(t, logs)
	assertLogFields(t, outcome, map[string]any{
		"component": logComponent,
		"mode":      "solve",
		"status":    string(solver.Inconclusive),
		"steps":     int64(2),
	})
	assertLogRecordsExclude(t, logs, "PROBLEM-MARKER", "CANDIDATE-MARKER", "FEEDBACK-MARKER")
}

func TestIntegration_SolveExhaustedDelivery(t *testing.T) {
	logs := captureIntegrationLogs(t)
	gen := newScriptedServer(t, roleReply(t, "propose", "CANDIDATE-MARKER", 100))
	ver := newScriptedServer(t)
	cfg := config.DefaultAletheiaConfig()
	cfg.MaxSteps = 1
	cfg.GeneratorBackend = "it-generator"
	cfg.VerifierBackend = "it-verifier"
	cfg.ReviserBackend = ""
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, verifier: ver, cfg: cfg, source: newFixtureToolSource(),
	})

	ack, err := tool.Call(
		incomingCallContext(t, 4242, "main-actor"),
		callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
	assert.Equal(t, "step limit reached before the next role could start", carriage.Msg.Text)
	assertIntegrationOutcomeText(t, carriage.Msg.Text, "CANDIDATE-MARKER")

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	assert.Equal(t, 1, gen.count())
	assert.Zero(t, ver.count(), "an exhausted generator run must not call the verifier")
	outcome := integrationOutcomeEntry(t, logs)
	assertLogFields(t, outcome, map[string]any{
		"component": logComponent,
		"mode":      "solve",
		"status":    string(solver.Exhausted),
		"steps":     int64(1),
	})
}

func TestIntegration_SolveWithCandidateStartsAtVerifier(t *testing.T) {
	logs := captureIntegrationLogs(t)
	gen := newScriptedServer(t)
	ver := newScriptedServer(t, roleReply(t, "approve", "FEEDBACK-MARKER", 100))
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, verifier: ver, source: newFixtureToolSource(),
	})

	ack, err := tool.Call(
		incomingCallContext(t, 4242, "main-actor"),
		callArgs(t, map[string]any{
			"problem": "PROBLEM-MARKER", "candidate": "CANDIDATE-MARKER", "mode": "solve",
		}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
	assert.Equal(t, "CANDIDATE-MARKER", carriage.Msg.Text)
	assertIntegrationOutcomeText(t, carriage.Msg.Text, "FEEDBACK-MARKER")

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	assert.Zero(t, gen.count(), "a supplied solve candidate must start at the verifier")
	assert.Equal(t, 1, ver.count())
	outcome := integrationOutcomeEntry(t, logs)
	assertLogFields(t, outcome, map[string]any{
		"component": logComponent,
		"mode":      "solve",
		"status":    string(solver.Approved),
		"steps":     int64(1),
	})
}

func TestIntegration_SolveReviseLoopUsesRoleBackendsAndPrompts(t *testing.T) {
	gen := newScriptedServer(t, roleReply(t, "propose", "DRAFT-MARKER", 100))
	ver := newScriptedServer(t,
		roleReply(t, "revise", "REVISE-FEEDBACK-MARKER", 100),
		roleReply(t, "approve", "APPROVAL-MARKER", 100),
	)
	rev := newScriptedServer(t, roleReply(t, "propose", "REVISED-MARKER", 100))
	cfg := config.DefaultAletheiaConfig()
	cfg.GeneratorBackend = "it-generator"
	cfg.VerifierBackend = "it-verifier"
	cfg.ReviserBackend = "it-reviser"
	cfg.Instructions = "SHARED-INSTRUCTIONS-MARKER"
	cfg.GeneratorPrompt = config.AletheiaPromptConfig{
		Base: "GENERATOR-BASE-MARKER", Instructions: "GENERATOR-INSTRUCTIONS-MARKER",
	}
	cfg.VerifierPrompt = config.AletheiaPromptConfig{
		Base: "VERIFIER-BASE-MARKER", Instructions: "VERIFIER-INSTRUCTIONS-MARKER",
	}
	cfg.ReviserPrompt = config.AletheiaPromptConfig{
		Base: "REVISER-BASE-MARKER", Instructions: "REVISER-INSTRUCTIONS-MARKER",
	}
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, verifier: ver, reviser: rev, cfg: cfg,
		source: newFixtureToolSource(),
	})

	ack, err := tool.Call(
		incomingCallContext(t, 4242, "main-actor"),
		callArgs(t, map[string]any{
			"problem": "PROBLEM-MARKER", "context": "CONTEXT-MARKER", "criteria": "CRITERIA-MARKER",
		}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
	assert.Equal(t, "REVISED-MARKER", carriage.Msg.Text)
	assertIntegrationOutcomeText(t, carriage.Msg.Text, "DRAFT-MARKER", "REVISE-FEEDBACK-MARKER", "APPROVAL-MARKER")

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	assert.Equal(t, 1, gen.count())
	assert.Equal(t, 2, ver.count())
	assert.Equal(t, 1, rev.count())

	genSystem := integrationSystemText(gen.requests()[0])
	assert.Contains(t, genSystem, "SHARED-INSTRUCTIONS-MARKER")
	assert.Contains(t, genSystem, "GENERATOR-BASE-MARKER")
	assert.Contains(t, genSystem, "GENERATOR-INSTRUCTIONS-MARKER")
	assert.NotContains(t, genSystem, "VERIFIER-BASE-MARKER")
	assert.NotContains(t, genSystem, "VERIFIER-INSTRUCTIONS-MARKER")
	assert.NotContains(t, genSystem, "REVISER-BASE-MARKER")
	assert.NotContains(t, genSystem, "REVISER-INSTRUCTIONS-MARKER")

	for _, req := range ver.requests() {
		system := integrationSystemText(req)
		assert.Contains(t, system, "SHARED-INSTRUCTIONS-MARKER")
		assert.Contains(t, system, "VERIFIER-BASE-MARKER")
		assert.Contains(t, system, "VERIFIER-INSTRUCTIONS-MARKER")
		assert.NotContains(t, system, "GENERATOR-BASE-MARKER")
		assert.NotContains(t, system, "GENERATOR-INSTRUCTIONS-MARKER")
		assert.NotContains(t, system, "REVISER-BASE-MARKER")
		assert.NotContains(t, system, "REVISER-INSTRUCTIONS-MARKER")
	}

	revSystem := integrationSystemText(rev.requests()[0])
	assert.Contains(t, revSystem, "SHARED-INSTRUCTIONS-MARKER")
	assert.Contains(t, revSystem, "REVISER-BASE-MARKER")
	assert.Contains(t, revSystem, "REVISER-INSTRUCTIONS-MARKER")
	assert.NotContains(t, revSystem, "GENERATOR-BASE-MARKER")
	assert.NotContains(t, revSystem, "GENERATOR-INSTRUCTIONS-MARKER")
	assert.NotContains(t, revSystem, "VERIFIER-BASE-MARKER")
	assert.NotContains(t, revSystem, "VERIFIER-INSTRUCTIONS-MARKER")
}

func TestIntegration_VerifyVerdicts(t *testing.T) {
	verdicts := []string{"approve", "revise", "restart", "inconclusive"}
	for _, verdict := range verdicts {
		t.Run(verdict, func(t *testing.T) {
			logs := captureIntegrationLogs(t)
			gen := newScriptedServer(t)
			ver := newScriptedServer(t, roleReply(t, verdict, "VERDICT-FEEDBACK", 100))
			tool, sink := newIntegrationToolForTest(t, integrationOptions{
				generator: gen, verifier: ver, source: newFixtureToolSource(),
			})

			ack, err := tool.Call(
				incomingCallContext(t, 4242, "main-actor"),
				callArgs(t, map[string]any{
					"problem": "PROBLEM-MARKER", "candidate": "CANDIDATE-MARKER", "mode": "verify",
				}),
			)
			require.NoError(t, err)
			require.NotEmpty(t, ack)

			offer := waitForOffer(t, sink)
			carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
			assert.Equal(t, fmt.Sprintf(verificationFormat, verdict, "VERDICT-FEEDBACK"), carriage.Msg.Text)
			assertIntegrationOutcomeText(t,
				carriage.Msg.Text,
				"CANDIDATE-MARKER",
				string(solver.Approved),
				string(solver.Rejected),
			)

			waitIntegrationJobIdle(t, tool)
			assert.Equal(t, 1, sink.count())
			assert.Zero(t, gen.count(), "verify-only scenario must not call the generator")
			assert.Equal(t, 1, ver.count())

			wantStatus := solver.Rejected
			switch verdict {
			case "approve":
				wantStatus = solver.Approved
			case "inconclusive":
				wantStatus = solver.Inconclusive
			}
			outcome := integrationOutcomeEntry(t, logs)
			assertLogFields(t, outcome, map[string]any{
				"component": logComponent,
				"mode":      "verify",
				"status":    string(wantStatus),
				"steps":     int64(1),
			})
		})
	}
}

func TestIntegration_TechnicalErrorDeliverySanitized(t *testing.T) {
	logs := captureIntegrationLogs(t)
	gen := newScriptedServer(t, &scriptedReply{status: http.StatusInternalServerError})
	cfg := config.DefaultAletheiaConfig()
	cfg.GeneratorBackend = "it-generator"
	cfg.VerifierBackend = ""
	cfg.ReviserBackend = ""
	cfg.Instructions = "PROMPT-MARKER"
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, cfg: cfg, source: newFixtureToolSource(),
	})

	ack, err := tool.Call(
		incomingCallContext(t, 4242, "main-actor"),
		callArgs(t, map[string]any{
			"problem": "PROBLEM-MARKER", "context": "CONTEXT-MARKER", "criteria": "CRITERIA-MARKER",
		}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeIntervalResponse)
	assert.Equal(t, genericFailureText, carriage.Msg.Text)
	assert.NotEqual(t, timeoutFailureText, carriage.Msg.Text)
	assertIntegrationOutcomeText(t, carriage.Msg.Text,
		"PROVIDER-SECRET-BODY-MARKER", "PROMPT-MARKER", "PROBLEM-MARKER",
		"CONTEXT-MARKER", "CRITERIA-MARKER", "aletheia:", "500", "REASONING-MARKER",
	)

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	assert.Equal(t, 1, gen.count())

	outcome := integrationOutcomeEntry(t, logs)
	assertLogFields(t, outcome, map[string]any{
		"component": logComponent,
		"mode":      "solve",
		"status":    "",
	})
	assert.NotEmpty(t, outcome.ContextMap()["error_category"])
	assert.NotEqual(t, "timeout", outcome.ContextMap()["error_category"])

	technical := requireLogEntry(t, logs, zapcore.ErrorLevel, solverFailureLog)
	assertLogFields(t, technical, map[string]any{
		"component": logComponent,
		"stage":     stageSolve,
		"mode":      "solve",
	})
	assert.NotEmpty(t, technical.ContextMap()["error_category"])
	assertLogRecordsExclude(t, logs,
		"PROVIDER-SECRET-BODY-MARKER", "PROMPT-MARKER", "PROBLEM-MARKER",
		"CONTEXT-MARKER", "CRITERIA-MARKER", "aletheia:",
	)
}

func TestIntegration_TimeoutDeliverySanitized(t *testing.T) {
	logs := captureIntegrationLogs(t)
	gen := newScriptedServer(t, &scriptedReply{waitCancel: true})
	cfg := config.DefaultAletheiaConfig()
	cfg.Timeout = "200ms"
	cfg.GeneratorBackend = "it-generator"
	cfg.VerifierBackend = ""
	cfg.ReviserBackend = ""
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, cfg: cfg, source: newFixtureToolSource(),
	})

	ack, err := tool.Call(
		incomingCallContext(t, 4242, "main-actor"),
		callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeIntervalResponse)
	assert.Equal(t, timeoutFailureText, carriage.Msg.Text)
	assert.NotEqual(t, genericFailureText, carriage.Msg.Text)
	assertIntegrationOutcomeText(t, carriage.Msg.Text,
		"context deadline exceeded", "PROVIDER-SECRET-BODY-MARKER", "PROBLEM-MARKER", "aletheia:",
	)

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	assert.Equal(t, 1, gen.count())

	outcome := integrationOutcomeEntry(t, logs)
	assertLogFields(t, outcome, map[string]any{
		"component":      logComponent,
		"mode":           "solve",
		"status":         "",
		"error_category": "timeout",
	})
	technical := requireLogEntry(t, logs, zapcore.ErrorLevel, solverFailureLog)
	assertLogFields(t, technical, map[string]any{
		"component": logComponent,
		"stage":     stageSolve,
		"mode":      "solve",
	})
	assert.NotEmpty(t, technical.ContextMap()["error_category"])
	assertLogRecordsExclude(t, logs, "context deadline exceeded", "PROBLEM-MARKER")
}

func TestIntegration_OutcomeLoggingAndRedaction(t *testing.T) {
	logs := captureIntegrationLogs(t)
	cfg := config.DefaultAletheiaConfig()
	cfg.GeneratorBackend = "it-generator"
	cfg.VerifierBackend = "it-verifier"
	cfg.ReviserBackend = ""
	cfg.Instructions = "SHARED-PROMPT-MARKER"
	cfg.GeneratorPrompt = config.AletheiaPromptConfig{
		Base: "GENERATOR-BASE-MARKER", Instructions: "GENERATOR-INSTRUCTIONS-MARKER",
	}
	cfg.VerifierPrompt = config.AletheiaPromptConfig{
		Base: "VERIFIER-BASE-MARKER", Instructions: "VERIFIER-INSTRUCTIONS-MARKER",
	}
	probe := &fixtureTool{
		name: "probe_tool",
		call: func(context.Context, string) (string, error) { return "TOOL-RESULT-MARKER", nil },
	}
	gen := newScriptedServer(t,
		toolCallReply(100, fixtureToolCall{ID: "call-1", Name: "probe_tool", Args: `{"q":"TOOL-PAYLOAD-MARKER"}`}),
		&scriptedReply{
			content:   roleContent(t, "propose", "CANDIDATE-MARKER"),
			reasoning: "REASONING-MARKER", usage: 100,
		},
	)
	ver := newScriptedServer(t, roleReply(t, "approve", "FEEDBACK-MARKER", 100))
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, verifier: ver, cfg: cfg, source: newFixtureToolSource(probe),
	})

	ack, err := tool.Call(
		incomingCallContext(t, 4242, "main-actor"),
		callArgs(t, map[string]any{
			"problem": "PROBLEM-MARKER", "context": "CONTEXT-MARKER", "criteria": "CRITERIA-MARKER",
		}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
	assert.Equal(t, "CANDIDATE-MARKER", carriage.Msg.Text)
	assertIntegrationOutcomeText(t, carriage.Msg.Text,
		"REASONING-MARKER", "FEEDBACK-MARKER", "PROBLEM-MARKER", "CONTEXT-MARKER",
		"CRITERIA-MARKER", "TOOL-PAYLOAD-MARKER", "TOOL-RESULT-MARKER",
		"SHARED-PROMPT-MARKER", "GENERATOR-BASE-MARKER", "VERIFIER-BASE-MARKER",
	)

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	assert.Equal(t, int64(1), probe.calls.Load())

	outcome := integrationOutcomeEntry(t, logs)
	assertLogFields(t, outcome, map[string]any{
		"component": logComponent,
		"chat_id":   int64(4242),
		"mode":      "solve",
		"status":    string(solver.Approved),
		"steps":     int64(2),
	})
	duration, ok := outcome.ContextMap()["duration_ms"].(int64)
	require.True(t, ok)
	assert.GreaterOrEqual(t, duration, int64(0))
	assertLogRecordsExclude(t, logs,
		"PROBLEM-MARKER", "CONTEXT-MARKER", "CRITERIA-MARKER", "CANDIDATE-MARKER",
		"FEEDBACK-MARKER", "REASONING-MARKER", "TOOL-PAYLOAD-MARKER", "TOOL-RESULT-MARKER",
		"SHARED-PROMPT-MARKER", "GENERATOR-BASE-MARKER", "VERIFIER-BASE-MARKER",
		"GENERATOR-INSTRUCTIONS-MARKER", "VERIFIER-INSTRUCTIONS-MARKER",
	)
}
