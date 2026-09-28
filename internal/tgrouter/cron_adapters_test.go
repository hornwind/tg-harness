package tgrouter

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/tools/tasktool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestCronAgentResolverAdapter_GetAgentSkills verifies that the adapter returns
// frontmatter skill names in declaration order for a resolvable agent, and an
// error for an unknown agent name.
//
// The adapter gets a dedicated AgentLoader bound to the test's temp directory,
// so no config or singleton state is touched and the test is repeat-safe
// under -count>1 (the process-global loader captures its directory once and
// cannot be re-pointed by later config changes).
func TestCronAgentResolverAdapter_GetAgentSkills(t *testing.T) {
	dir := t.TempDir()
	agentBody := `---
name: skill-agent
description: agent with skills
skills:
  - skill-one
  - skill-two
---

Agent body content.
`
	if err := os.WriteFile(filepath.Join(dir, "skill-agent.md"), []byte(agentBody), 0644); err != nil {
		t.Fatalf("write agent: %v", err)
	}

	loader := agents.NewAgentLoader(dir)
	if err := loader.Scan(); err != nil {
		t.Fatalf("agent scan: %v", err)
	}

	adapter := newCronAgentResolverAdapter(loader)

	names, err := adapter.GetAgentSkills("skill-agent")
	require.NoError(t, err)
	assert.Equal(t, []string{"skill-one", "skill-two"}, names)

	_, err = adapter.GetAgentSkills("no-such-agent")
	assert.Error(t, err)
}

// TestCronAdapter_ExcludesTaskTools pins the cron schema filter: cron agent
// prompts must not see the shared chat task list, so all four task tool
// names are in the adapter's exclusion input.
func TestCronAdapter_ExcludesTaskTools(t *testing.T) {
	for _, name := range tasktool.ToolNames {
		assert.Contains(t, cronSchemaExcludedTools, name)
	}
	assert.ElementsMatch(t, cronSchemaExcludedTools, tasktool.ToolNames)
}
