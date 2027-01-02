package orchestrator

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/spf13/cobra"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
)

var testAgentDir string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "orchestrator-test-agents-")
	if err != nil {
		panic(err)
	}
	testAgentDir = dir
	previousConfig := config.GetConfig()
	config.SetConfig(&config.Config{AgentsDir: dir})
	agents.GetLoader()
	config.SetConfig(previousConfig)
	code := m.Run()
	if err := os.RemoveAll(dir); err != nil {
		panic(err)
	}
	os.Exit(code)
}

func writeOrchestratorDefinition(t *testing.T, model, body string) {
	t.Helper()
	path := filepath.Join(testAgentDir, "orchestrator.md")
	source := fmt.Sprintf("---\nname: orchestrator\ndescription: Plans test work\n%s\n---\n%s\n", model, body)
	require.NoError(t, os.WriteFile(path, []byte(source), 0o600))
	loader := agents.GetLoader()
	t.Cleanup(func() {
		assert.NoError(t, os.Remove(path))
		assert.NoError(t, loader.Scan())
	})
	require.NoError(t, loader.Scan())
}

func TestRunSession_AgentIdentityAndBackendRouting(t *testing.T) {
	backends := make(map[string]*recordedBackendRequests)
	for _, cfg := range []config.ModelConfig{
		{Name: "default", Model: "terminal-model", Purpose: models.ModelPurposeChat, ContextLength: 90000},
		{Name: "orch-agent", Model: "agent-model", Purpose: models.ModelPurposeAgent, ContextLength: 80000},
		{Name: "orch-config", Model: "config-model", Purpose: "planning", ContextLength: 70000},
		{Name: "orch-file", Model: "file-model", Purpose: "coding", ContextLength: 60000},
	} {
		backends[cfg.Model] = newRecordingBackend(t, cfg, cfg.Model)
	}

	rulesDir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(rulesDir, "b.md"), []byte("RULE B"), 0o600))
	require.NoError(t, os.WriteFile(filepath.Join(rulesDir, "a.md"), []byte("RULE A"), 0o600))
	skillsDir := t.TempDir()
	skillDir := filepath.Join(skillsDir, "orchestrate")
	const skillText = "---\nname: orchestrate\ndescription: A test skill\n---\nSKILL BODY\n"
	require.NoError(t, os.Mkdir(skillDir, 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(skillDir, "SKILL.md"), []byte(skillText), 0o600))
	skillLoader := skills.GetLoader()
	previousDir := skillLoader.SkillsDir
	skillLoader.SkillsDir = skillsDir
	t.Cleanup(func() {
		skillLoader.SkillsDir = previousDir
		assert.NoError(t, skillLoader.Scan())
	})
	require.NoError(t, skillLoader.Scan())

	const definition = "model: ' CoDiNg '\nskills: [missing-skill, orchestrate]"
	foldedSkill := fmt.Sprintf("\n\n<loaded_skill name=\"orchestrate\">\n%s\n</loaded_skill>", skillText)
	for _, tc := range []struct {
		name        string
		frontmatter string
		body        string
		configured  models.ModelPurpose
		wantModel   string
	}{
		{"file over config", definition, "FILE BODY", "  PLANNING ", "file-model"},
		{"missing file purpose", "model: unavailable", "FILE BODY", " PLANNING ", "config-model"},
		{"missing definition", "", "", "planning", "config-model"},
		{"missing configured purpose", "", "", "unavailable", "agent-model"},
		{"blank settings", "model: '   '", "FILE BODY", "  ", "agent-model"},
		{"empty body", definition, "", "planning", "file-model"},
		{"explicit default", "model: default", "FILE BODY", "planning", "terminal-model"},
		{"named default fallback", "", "", "unavailable", "terminal-model"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.frontmatter != "" {
				writeOrchestratorDefinition(t, tc.frontmatter, tc.body)
			}
			if tc.name == "file over config" {
				discovery := agents.FormatAgentsMetadata(agents.GetLoader().GetMeta())
				assert.Contains(t, discovery, "orchestrator")
				assert.Contains(t, discovery, "Plans test work")
				assert.NotContains(t, discovery, "CoDiNg")
			}
			if tc.name == "named default fallback" {
				require.NoError(t, core.GetBackendRegistry().RemoveBackend("orch-agent"))
			}

			counts := make(map[string]int, len(backends))
			for model, backend := range backends {
				counts[model] = len(backend.captured())
			}
			h := newRunHarness(t, 291, nil)
			h.tool.resolveBackend = defaultResolveBackend
			cfg := config.GetConfig()
			cfg.Orchestrator.Model = tc.configured
			cfg.Orchestrator.RulesDir = rulesDir
			if tc.name == "missing definition" {
				path := filepath.Join(t.TempDir(), "legacy-prompt.txt")
				require.NoError(t, os.WriteFile(path, []byte("LEGACY PROMPT"), 0o600))
				source := fmt.Sprintf("tg_token: test-token\norchestrator:\n  model: planning\n  system_prompt_file: %q\n  rules_dir: %q\n  compaction:\n    enabled: false\n", path, rulesDir)
				configPath := filepath.Join(t.TempDir(), "config.yaml")
				require.NoError(t, os.WriteFile(configPath, []byte(source), 0o600))
				cmd := &cobra.Command{}
				config.SetFlags(cmd)
				require.NoError(t, cmd.PersistentFlags().Set("config", configPath))
				_, err := config.InitConfig(cmd)
				require.NoError(t, err)
			}
			if tc.name == "file over config" {
				cfg.AgentPool = config.DefaultAgentPoolConfig()
				leaf := delegatetask.NewExecutionExecutor(delegatetask.Parent{Tools: h.bridge.schemas}, h.bridge)
				ctx, cancel := context.WithTimeout(controlCtx(t, h.chatID), 5*time.Second)
				defer cancel()
				result, err := leaf.ProcessToolCall(ctx, delegateCall("identity-leaf", `{"prompt":"leaf task","subagent_type":"orchestrator"}`))
				require.NoError(t, err)
				assert.Equal(t, "file-model", result)
				requests := backends["file-model"].captured()
				require.Len(t, requests, counts["file-model"]+1)
				leafRequest := parseIdentityRequest(t, requests[counts["file-model"]])
				assert.Equal(t, fmt.Sprintf("FILE BODY%s", foldedSkill), leafRequest.Messages[0].Content)
				counts["file-model"]++
			}
			_, err := h.tool.Call(controlCtx(t, h.chatID), `{"prompt":"session task"}`)
			require.NoError(t, err)
			assert.Contains(t, waitEnvelopes(t, h.rec)[0].carriage.Msg.Text, tc.wantModel)
			for model, backend := range backends {
				requests := backend.captured()
				if model != tc.wantModel {
					assert.Len(t, requests, counts[model], model)
					continue
				}
				require.Len(t, requests, counts[model]+1)
				wire := parseIdentityRequest(t, requests[counts[model]])
				assert.Equal(t, model, wire.Model)
				prompt := tc.body
				if prompt == "" {
					prompt = ctxwiring.DefaultOrchestratorPrompt
				}
				suffix := ""
				if tc.frontmatter == definition {
					suffix = foldedSkill
				}
				assert.Equal(t, "system", wire.Messages[0].Role)
				assert.Equal(t, fmt.Sprintf("%s\n\nRULE A\n\nRULE B%s", prompt, suffix), wire.Messages[0].Content)
				assert.Equal(t, "session task", wire.Messages[len(wire.Messages)-1].Content)
			}
		})
	}
}

type identityRequest struct {
	Model    string `json:"model"`
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
}

func parseIdentityRequest(t *testing.T, body string) identityRequest {
	t.Helper()
	var wire identityRequest
	require.NoError(t, json.Unmarshal([]byte(body), &wire))
	require.GreaterOrEqual(t, len(wire.Messages), 2)
	return wire
}
