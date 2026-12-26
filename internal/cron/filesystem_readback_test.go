package cron

import (
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
)

func filesystemReadbackTestTools(names ...string) []llms.Tool {
	tools := make([]llms.Tool, 0, len(names))
	for _, name := range names {
		tools = append(tools, llms.Tool{
			Type:     "function",
			Function: &llms.FunctionDefinition{Name: name},
		})
	}
	return tools
}

func TestFilesystemReadbackListMembership(t *testing.T) {
	expected := []string{
		"read_text_file",
		"read_multiple_text_files",
		"head_file",
		"tail_file",
		"read_file_lines",
		"read_file",
		"read_multiple_files",
	}
	assert.ElementsMatch(t, expected, scheduledFileReadTools)
}

func TestFilesystemReadbackPredicate(t *testing.T) {
	for _, name := range []string{
		"read_text_file",
		"read_multiple_text_files",
		"head_file",
		"tail_file",
		"read_file_lines",
	} {
		assert.True(t, scheduledToolsetCanReadFiles(filesystemReadbackTestTools(name)),
			"existing read tool %q must match", name)
	}

	for _, name := range []string{
		"read_file",
		"read_multiple_files",
		"mcp_filesystem_read_file",
		"mcp_filesystem_read_multiple_files",
	} {
		assert.True(t, scheduledToolsetCanReadFiles(filesystemReadbackTestTools(name)),
			"filesystem read tool %q must match", name)
	}

	for _, name := range []string{
		"write_file",
		"edit_file",
		"create_directory",
		"move_file",
		"get_weather",
		"websearch",
	} {
		assert.False(t, scheduledToolsetCanReadFiles(filesystemReadbackTestTools(name)),
			"non-read tool %q must not match", name)
	}

	assert.False(t, scheduledToolsetCanReadFiles(nil))
}
