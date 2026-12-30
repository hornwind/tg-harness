package tools_test

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"unicode"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func shellDocsModuleRoot(t *testing.T) string {
	t.Helper()
	_, file, _, ok := runtime.Caller(0)
	require.True(t, ok, "test source location must be available")
	dir := filepath.Dir(file)
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		require.NotEqual(t, dir, parent, "go.mod must exist above the test file")
		dir = parent
	}
}

func shellDocsReadFile(t *testing.T, root, relativePath string) string {
	t.Helper()
	fullPath := filepath.Join(root, filepath.FromSlash(relativePath))
	data, err := os.ReadFile(fullPath)
	require.NoError(t, err, "repository file %s must be readable", relativePath)
	return string(data)
}

func shellDocsHeadingAnchors(content string) []string {
	anchors := make([]string, 0)
	for line := range strings.SplitSeq(content, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "#") {
			continue
		}
		heading := strings.TrimSpace(strings.TrimLeft(trimmed, "#"))
		slug := strings.Map(func(r rune) rune {
			if unicode.IsLetter(r) || unicode.IsDigit(r) || r == ' ' || r == '-' || r == '_' {
				return unicode.ToLower(r)
			}
			return -1
		}, heading)
		slug = strings.ReplaceAll(slug, " ", "-")
		anchors = append(anchors, slug)
	}
	return anchors
}

func shellDocsAssertRelativeLink(t *testing.T, root, documentPath, link string) {
	t.Helper()
	require.Contains(t, shellDocsReadFile(t, root, documentPath), "]("+link+")")
	targetPath, anchor, hasAnchor := strings.Cut(link, "#")
	relativeTarget := documentPath
	if targetPath != "" {
		relativeTarget = filepath.ToSlash(filepath.Clean(filepath.Join(filepath.Dir(documentPath), targetPath)))
	}
	require.False(t, strings.HasPrefix(relativeTarget, ".."), "link must stay inside the repository: %s", link)
	targetContent := shellDocsReadFile(t, root, relativeTarget)
	if hasAnchor {
		require.NotEmpty(t, anchor, "link anchor must be non-empty: %s", link)
		assert.Contains(t, shellDocsHeadingAnchors(targetContent), anchor, "anchor must resolve in %s", relativeTarget)
	}
}

func TestShellDocsLinks(t *testing.T) {
	root := shellDocsModuleRoot(t)
	for document, links := range map[string][]string{
		"docs/configuration.md": {
			"#combined-configuration-example",
			"../config-template.yaml",
			"../internal/ai/tools/shell/filter.go",
			"#startup-pruning-and-degradation",
			"#emptydir-storage-and-cleanup",
			"#migration-and-rollback",
		},
		"docs/tools-and-agents.md": {
			"configuration.md#shell",
			"configuration.md#combined-configuration-example",
			"../config-template.yaml",
			"../internal/ai/tools/shell/filter.go",
			"configuration.md#startup-pruning-and-degradation",
			"configuration.md#migration-and-rollback",
			"cri-dockerd.md",
		},
		"docs/usage.md": {
			"configuration.md#shell",
			"tools-and-agents.md#shell-tools",
			"cri-dockerd.md",
		},
		"internal/ai/tools/README.md": {
			"../../../docs/configuration.md#combined-configuration-example",
			"../../../docs/configuration.md#shell",
			"../../../config-template.yaml",
			"shell/filter.go",
			"../../../docs/configuration.md#startup-pruning-and-degradation",
		},
		"docs/cri-dockerd.md": {
			"configuration.md#shell-per-environment-cri-keys",
			"configuration.md#startup-pruning-and-degradation",
			"configuration.md#migration-and-rollback",
			"configuration.md#emptydir-storage-and-cleanup",
		},
		"README.md": {
			"docs/tools-and-agents.md#shell-tools",
			"docs/cri-dockerd.md",
		},
	} {
		for _, link := range links {
			shellDocsAssertRelativeLink(t, root, document, link)
		}
	}
}
