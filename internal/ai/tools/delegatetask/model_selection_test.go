package delegatetask

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDelegateTask_AgentModelSelection(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{"present-skill": "PRESENT-BODY"})
	dir := t.TempDir()
	for name, purpose := range map[string]string{
		"review":     "  SPECIAL-ROUTING-PURPOSE  ",
		"unknown":    "missing-routing-purpose",
		"standard":   "  DEFAULT ",
		"clientless": "clientless-purpose",
	} {
		file := fmt.Sprintf("---\nname: %s\ndescription: Review changes\nmodel: %q\nskills: [missing-skill, present-skill]\n---\n\nAGENT-INSTRUCTIONS\n", name, purpose)
		require.NoError(t, os.WriteFile(filepath.Join(dir, fmt.Sprintf("%s.md", name)), []byte(file), 0o600))
	}
	loader := agents.NewAgentLoader(dir)
	require.NoError(t, loader.Scan())

	const (
		parentName = "delegation-parent"
		agentName  = "delegation-generic"
		reviewName = "delegation-review"
	)
	reply := func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, leafAgentFinalResponse)
	}
	parentCalls := registerLeafCompactionBackend(t, parentName, 200000, 0, models.ModelPurposeChat, reply)
	agentCalls := registerLeafCompactionBackend(t, agentName, 100000, 0, models.ModelPurposeAgent, reply)
	reviewCalls := registerLeafCompactionBackend(t, reviewName, 300000, 0, "special-routing-purpose", reply)
	defaultCalls := registerLeafCompactionBackend(t, "default", 100000, 0, models.ModelPurposeChat, reply)
	captures := map[string]*leafCompactionCapture{
		parentName: parentCalls, agentName: agentCalls, reviewName: reviewCalls, "default": defaultCalls,
	}
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend("clientless-backend", config.ModelConfig{}, true, "clientless-purpose", nil))
	t.Cleanup(func() { _ = registry.RemoveBackend("clientless-backend") })
	parent, err := registry.GetBackend(parentName)
	require.NoError(t, err)

	const historyMarker = "INHERITED-CHAT-HISTORY"
	history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, historyMarker)}
	obs := captureLogs(t)
	for _, tt := range []struct {
		name        string
		definition  string
		fork        bool
		wantBackend string
		wantMiss    string
		wantHistory bool
	}{
		{name: "isolated uses file purpose", definition: "review", wantBackend: reviewName},
		{name: "fork fallback uses file purpose", definition: "review", fork: true, wantBackend: reviewName},
		{name: "missing file purpose uses agent purpose", definition: "unknown", wantBackend: agentName, wantMiss: "missing-routing-purpose"},
		{name: "missing definition uses standard instructions and agent purpose", definition: "absent", wantBackend: agentName},
		{name: "explicit default uses named default ahead of agent purpose", definition: "standard", wantBackend: "default", wantMiss: "default"},
		{name: "true fork ignores conflicting file purpose", definition: "review", fork: true, wantBackend: parentName, wantHistory: true},
		{name: "true fork ignores missing file purpose without warning", definition: "unknown", fork: true, wantBackend: parentName, wantHistory: true},
		{name: "selected backend without client does not fall back", definition: "clientless"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_ = obs.TakeAll()
			previous := make(map[string]int, len(captures))
			for name, capture := range captures {
				previous[name] = len(capture.all())
			}
			exec := &mockSchemaProvider{tools: seededSortedTools()}
			parent := Parent{Backend: parent, Tools: exec.tools, ReplayReasoning: true}
			executor := NewExecutionExecutor(parent, exec).(lightweight.ToolRoundBinder)
			round := lightweight.ToolRound{}
			if tt.wantHistory {
				round.History = history
			}
			bound := executor.BindToolRound(round).(*boundExecutor)
			tool := &delegateTaskTool{bound: bound, getLoader: func() *agents.AgentLoader { return loader }}
			input := fmt.Sprintf(`{"prompt":"delegate task instructions","subagent_type":%q,"fork_context":%t}`, tt.definition, tt.fork)

			_, err := tool.Call(t.Context(), input)

			if tt.wantBackend == "" {
				require.ErrorContains(t, err, "could not prepare")
			} else {
				require.NoError(t, err)
			}
			for name, capture := range captures {
				bodies := capture.all()[previous[name]:]
				if name != tt.wantBackend {
					assert.Empty(t, bodies, name)
					continue
				}
				require.Len(t, bodies, 1)
				var body struct{ Model string }
				require.NoError(t, json.Unmarshal([]byte(bodies[0]), &body))
				assert.Equal(t, tt.wantBackend, body.Model)
				assert.Contains(t, bodies[0], "delegate task instructions")
				assert.NotContains(t, bodies[0], "SPECIAL-ROUTING-PURPOSE")
				assert.NotContains(t, bodies[0], "missing-routing-purpose")
				if tt.definition == "absent" {
					assert.Contains(t, bodies[0], "specialized autonomous AI sub-agent")
				} else {
					assert.Contains(t, bodies[0], "AGENT-INSTRUCTIONS")
				}
				if tt.wantHistory {
					messages := decodeModelSelectionMessages(t, bodies[0])
					require.Len(t, messages, 4)
					assert.Equal(t, historyMarker, messages[0].Content)
					assert.Equal(t, "system", messages[1].Role)
					assert.Contains(t, messages[1].Content, "AGENT-INSTRUCTIONS")
					assert.Equal(t, "system", messages[2].Role)
					assert.Contains(t, messages[2].Content, "<loaded_skill name=\"present-skill\">")
					assert.Contains(t, messages[2].Content, "PRESENT-BODY")
					assert.Equal(t, "delegate task instructions", messages[3].Content)
					assert.NotContains(t, bodies[0], "missing-skill")
					assert.True(t, warnField(obs, "skill", "missing-skill"))
				} else {
					assert.NotContains(t, bodies[0], historyMarker)
				}
			}
			warnings := obs.FilterMessage("requested agent backend purpose not found").All()
			if tt.wantMiss == "" {
				assert.Empty(t, warnings)
				return
			}
			require.Len(t, warnings, 1)
			assert.Equal(t, tt.wantMiss, warnings[0].ContextMap()["requested_purpose"])
		})
	}
}

func decodeModelSelectionMessages(t *testing.T, body string) []leafWireMessage {
	t.Helper()
	var request struct {
		Messages []leafWireMessage
	}
	require.NoError(t, json.Unmarshal([]byte(body), &request))
	return request.Messages
}
