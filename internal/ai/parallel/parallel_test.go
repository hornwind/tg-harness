package parallel

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestMatches(t *testing.T) {
	testCases := []struct {
		label string
		input string
		want  bool
	}{
		{label: "DelegateTask", input: "delegate_task", want: true},
		{label: "DelegateTaskCaseInsensitive", input: "Delegate_Task", want: true},
		{label: "DelegateTaskSubstringFootgun", input: "my_delegate_task_v2", want: true},
		{label: "vision_analyze", input: "vision_analyze", want: true},
		{label: "websearch", input: "websearch", want: true},
		{label: "WebSearchCaseInsensitive", input: "WebSearch", want: true},
		{label: "MCPWebsearch", input: "mcp_myserver_websearch", want: true},
		{label: "AgentToolNotListed", input: "agent", want: false},
		{label: "AgentSubstringNoLongerMatches", input: "my_agent_tool", want: false},
		{label: "OrchestratorStatusNotListed", input: "orchestrator_status", want: false},
		{label: "OrchestratorStopNotListed", input: "orchestrator_stop", want: false},
		{label: "SequentialThinking", input: "sequentialthinking", want: false},
		{label: "ScheduleReminder", input: "schedule_reminder", want: false},
		{label: "LoadSkill", input: "load_skill", want: false},
		{label: "EmptyName", input: "", want: false},
	}

	for _, tc := range testCases {
		t.Run(tc.label, func(t *testing.T) {
			assert.Equal(t, tc.want, Matches(tc.input))
		})
	}
}

// TestDeliberatelyAbsentTools pins the spec decision that the ack-only/fast
// orchestrator tools must never match: no listed substring is contained in
// their names.
func TestDeliberatelyAbsentTools(t *testing.T) {
	for _, name := range []string{"agent", "orchestrator_status", "orchestrator_stop"} {
		assert.False(t, Matches(name), "tool %q must stay sequential", name)
	}
}

// TestSubstringsEntryCount guards against accidental list shrinkage during
// edits; the count is 29 (delegate_task plus 28 others).
func TestSubstringsEntryCount(t *testing.T) {
	assert.Len(t, Substrings, 29)
}
