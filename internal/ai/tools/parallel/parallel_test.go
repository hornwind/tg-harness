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
		{label: "ExecuteCommandSequential", input: "execute_command", want: false},
		{label: "ShellInfoSequential", input: "shell_info", want: false},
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

// TestShellToolsStaySequential pins that neither native shell tool matches
// the parallel dispatch list, directly or through a listed substring.
func TestShellToolsStaySequential(t *testing.T) {
	for _, name := range []string{"execute_command", "shell_info"} {
		assert.False(t, Matches(name), "tool %q must stay sequential", name)
		assert.NotContains(t, Substrings, name)
	}
}

// TestSubstringsEntryCount guards against accidental list shrinkage during
// edits; the count is 31 (delegate_task plus 30 others).
func TestSubstringsEntryCount(t *testing.T) {
	assert.Len(t, Substrings, 31)
}

// TestFilesystemReadOnlySubstrings pins the filesystem read-only entries,
// their substring side effects, and the deliberate exclusion of write tools.
func TestFilesystemReadOnlySubstrings(t *testing.T) {
	for _, name := range []string{
		"directory_size",
		"read_file",
		"read_multiple_files",
		"search_files",
		"search_files_content",
		"read_file_lines",
	} {
		assert.Contains(t, Substrings, name)
	}

	for _, name := range []string{
		"directory_size",
		"read_file",
		"read_multiple_files",
		"search_files",
		"search_files_content",
		"read_file_lines",
		"calculate_directory_size",
		"mcp_rust-mcp-filesystem_search_files",
	} {
		assert.True(t, Matches(name), "tool %q must match a read-only filesystem substring", name)
	}

	for _, name := range []string{
		"create_directory",
		"write_file",
		"move_file",
		"edit_file",
		"read_text_file",
		"read_multiple_text_files",
		"mcp_filesystem_read_text_file",
		"get_weather",
		"unrelated_tool",
	} {
		assert.False(t, Matches(name), "tool %q must stay sequential", name)
	}
}
