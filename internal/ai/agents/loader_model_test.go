package agents

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAgentLoaderCachesModelPurposeUntilRescan(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "reviewer.md")
	write := func(t *testing.T, modelField, body string) {
		t.Helper()
		file := fmt.Sprintf("---\nname: reviewer\ndescription: Reviews code\nskills: [review]\n%s---\n\n%s\n", modelField, body)
		require.NoError(t, os.WriteFile(path, []byte(file), 0o600))
	}
	loader := NewAgentLoader(dir)

	for _, tt := range []struct {
		name  string
		field string
		want  models.ModelPurpose
	}{
		{name: "absent"},
		{name: "empty", field: "model: ''\n"},
		{name: "whitespace", field: "model: '  '\n", want: "  "},
		{name: "mixed-case custom purpose", field: "model: '  ReView  '\n", want: "  ReView  "},
		{name: "purpose contains delimiter text", field: "model: qa---coding\n", want: "qa---coding"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			write(t, tt.field, "Review changes.")
			require.NoError(t, loader.Scan())
			agent, err := loader.GetAgent("reviewer")
			require.NoError(t, err)
			assert.Equal(t, tt.want, agent.Model)
			assert.Equal(t, []string{"review"}, agent.Skills)
			assert.Equal(t, "Review changes.", agent.Content)
			assert.Equal(t, "- reviewer: Reviews code\n", FormatAgentsMetadata(loader.GetMeta()))
		})
	}

	t.Run("rescan", func(t *testing.T) {
		write(t, "model: review\n", "Review changes.")
		require.NoError(t, loader.Scan())
		write(t, "model: operations\n", "Report risks.")
		agent, err := loader.GetAgent("reviewer")
		require.NoError(t, err)
		assert.Equal(t, models.ModelPurpose("review"), agent.Model)
		assert.Equal(t, "Report risks.", agent.Content)
		require.NoError(t, loader.Scan())
		agent, err = loader.GetAgent("reviewer")
		require.NoError(t, err)
		assert.Equal(t, models.ModelPurpose("operations"), agent.Model)
	})
}

func TestAgentLoaderHandlesFrontmatterEditedAfterScan(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "reviewer.md")
	require.NoError(t, os.WriteFile(path, []byte("---\nname: reviewer\ndescription: Reviews code\nmodel: review\n---\nReview changes.\n"), 0o600))
	loader := NewAgentLoader(dir)
	require.NoError(t, loader.Scan())

	for _, tt := range []struct {
		name        string
		file        string
		wantContent string
	}{
		{name: "missing close LF", file: "---\nname: reviewer\nmodel: private-purpose\n"},
		{name: "missing close CRLF", file: "---\r\nname: reviewer\r\nmodel: private-purpose\r\n"},
		{name: "missing close with opening whitespace", file: "--- \t\nname: reviewer\nmodel: private-purpose\n"},
		{name: "delimiter prefix is not a close", file: "---\nname: reviewer\n---unfinished\nmodel: private-purpose\n"},
		{name: "valid CRLF", file: "---\r\nname: reviewer\r\nmodel: private-purpose\r\n---\r\nReview risks.\r\n", wantContent: "Review risks."},
		{name: "opening delimiter whitespace", file: "--- \t\nname: reviewer\nmodel: private-purpose\n---\nReview risks.\n", wantContent: "Review risks."},
		{name: "trailing delimiter whitespace", file: "---\nname: reviewer\n--- \t\nReview risks.\n", wantContent: "Review risks."},
		{name: "plain body", file: "Review risks.\n\n---\n\nReport findings.\n", wantContent: "Review risks.\n\n---\n\nReport findings."},
	} {
		t.Run(tt.name, func(t *testing.T) {
			require.NoError(t, os.WriteFile(path, []byte(tt.file), 0o600))
			agent, err := loader.GetAgent("reviewer")
			if tt.wantContent == "" {
				require.ErrorContains(t, err, "closing YAML frontmatter delimiter")
				assert.Nil(t, agent)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, models.ModelPurpose("review"), agent.Model)
			assert.Equal(t, tt.wantContent, agent.Content)
		})
	}
}
