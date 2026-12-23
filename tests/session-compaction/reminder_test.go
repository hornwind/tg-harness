package sessioncompaction

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

func TestLifecycle_ReminderOnlyRecovery(t *testing.T) {
	for _, tc := range []struct {
		name     string
		withTail bool
	}{
		{name: "reminder before retained tail", withTail: true},
		{name: "reminder with empty tail", withTail: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const (
				cleanupPrompt = "REMINDER CLEANUP SYSTEM PROMPT"
				staticMarker  = "REMINDER-STATIC"
				taskMarker    = "REMINDER-TASK"
				removedMarker = "REMINDER-REMOVED-BODY"
				tailMarker    = "REMINDER-RETAINED-TAIL"
				finalMarker   = "REMINDER-FINAL"
			)
			archiveDir := t.TempDir()
			registry := &core.BackendRegistry{}
			pool := newPool(t, 1)
			logger, logs := observedLogger()
			summary := &summaryDoer{steps: []summaryStep{{status: 500}}}
			registerOfflineBackend(t, registry, "failing-summary", models.ModelPurposeSummarization, 50000, 500, true, summary)
			runningDoer := &summaryDoer{}
			workingBackend := registerOfflineBackend(t, registry, "reminder-working", models.ModelPurposeAgent, 2000, 0, false, runningDoer)
			layout := sessioncompact.NewMinimalLayout(2)
			appSession := newApplicationSession(t, sessionFixtureParams{
				t:              t,
				registry:       registry,
				pool:           pool,
				working:        workingBackend,
				workingName:    "reminder-working",
				contextTokens:  2000,
				generationResv: 200,
				targetRatio:    0.45,
				triggerRatio:   0.5,
				archiveDir:     archiveDir,
				identity:       "reminder",
				chatID:         9004,
				layout:         layout,
				cleanupPrompt:  cleanupPrompt,
				logger:         logger,
			})
			initial := []llms.MessageContent{
				systemMessage(fixedWidth(staticMarker, 100)),
				humanMessage(fixedWidth(taskMarker, 100)),
				humanMessage(fixedWidth(removedMarker, 3500)),
			}
			if tc.withTail {
				initial = append(initial, humanMessage(fixedWidth(tailMarker, 80)))
			}
			model := &scriptedModel{steps: []scriptedStep{{
				content: finalMarker,
				usage:   map[string]any{"PromptTokens": 180, "CompletionTokens": 3, "TotalTokens": 183},
			}}}
			agent := newWorkingAgent(t, model, &recordingExecutor{}, appSession, logger)
			history := cloneMessages(initial)

			response, err := agent.Execute(t.Context(), &history)
			require.NoError(t, err)
			require.NotNil(t, response)
			require.NotEmpty(t, response.Choices)
			assert.Equal(t, finalMarker, response.Choices[0].Content)
			assert.Equal(t, 1, model.callsMade())
			requests := model.requestSnapshot()
			require.Len(t, requests, 1)
			request := requests[0].messages
			require.GreaterOrEqual(t, len(request), 3)
			assert.True(t, messagesEqual(initial[0], request[0]))
			assert.True(t, messagesEqual(initial[1], request[1]))

			archives := archiveTranscriptFiles(t, archiveDir)
			require.Len(t, archives, 1)
			assert.Contains(t, fileText(t, archives[0]), removedMarker)
			assert.NotContains(t, fileText(t, archives[0]), staticMarker)
			assert.NotContains(t, fileText(t, archives[0]), taskMarker)
			var reminderIndex int
			if tc.withTail {
				assert.NotContains(t, fileText(t, archives[0]), tailMarker)
				reminderIndex = requireSummaryBeforeTail(t, request, archives[0], "", tailMarker)
				assert.Equal(t, 2, reminderIndex)
				assert.Contains(t, historyText(request), tailMarker)
			} else {
				reminderIndex = requireSummaryBeforeTail(t, request, archives[0], "", "")
				require.Equal(t, len(request)-1, reminderIndex, "with an empty tail the reminder ends the region")
			}
			reminderText := messageText(request[reminderIndex])
			assert.NotContains(t, reminderText, removedMarker, "the reminder must not inline the archived body")
			assert.Contains(t, reminderText, "Earlier session history was compacted.")
			assert.Equal(t, 1, strings.Count(historyText(request), archives[0]))

			summaryRequests := summary.requestSnapshot()
			require.Len(t, summaryRequests, 1)
			assert.Empty(t, summaryRequests[0].Tools)
			require.Len(t, summaryRequests[0].Messages, 2)
			assert.Equal(t, cleanupPrompt, summaryRequests[0].messageTexts()[0])
			assert.Contains(t, summaryRequests[0].messageTexts()[1], removedMarker)
			assert.NotContains(t, summaryRequests[0].allText(), staticMarker)
			assert.NotContains(t, summaryRequests[0].allText(), taskMarker)
			assert.Empty(t, runningDoer.requestSnapshot(), "non-summarizer session fallback is unavailable in this case")

			warnedReminder := false
			for _, entry := range logs.FilterMessage("session region summary unavailable; using archive reminder without generated summary").All() {
				assert.Equal(t, "working", entry.ContextMap()["region"])
				assert.Equal(t, archives[0], entry.ContextMap()["archive_path"])
				warnedReminder = true
			}
			assert.True(t, warnedReminder)
			totals := totalsEntries(logs)
			require.Len(t, totals, 1)
			fields := totals[0].ContextMap()
			assert.Equal(t, int64(1), fields["attempts"])
			assert.Equal(t, int64(1), fields["effective_attempts"])
			assert.Equal(t, int64(0), fields["ineffective_attempts"])
			assert.Equal(t, int64(1), fields["summary_calls"])
			assert.Equal(t, int64(0), fields["fallback_attempts"])
			assert.Equal(t, "committed", fields["last_outcome"])
			assert.Empty(t, fields["terminal_reason"])
			assert.False(t, logsContainCanaries(logs, staticMarker, taskMarker, removedMarker, tailMarker, finalMarker))
			requireNoTempFiles(t, archiveDir)
		})
	}
}
