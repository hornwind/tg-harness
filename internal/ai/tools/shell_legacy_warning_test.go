package tools

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

const (
	legacyShellWarningTestPrefix = "mcp_shell_"
	legacyShellWarningMessage    = "legacy MCP shell tools still registered; retire the external MCP shell server and stale tool-search overrides"

	legacyScanAllowedDetectorPath = "internal/ai/tools/langchain_integration.go"
	legacyScanAllowedTestPath     = "internal/ai/tools/shell_legacy_warning_test.go"
	legacyScanSnippetLimit        = 120
)

type legacyScanViolation struct {
	Path    string
	Line    int
	Snippet string
}

func normalizeLegacyScanPath(path string) string {
	return strings.TrimPrefix(filepath.ToSlash(path), "./")
}

func legacyScanPathIgnored(path string) bool {
	normalized := normalizeLegacyScanPath(path)
	return normalized == "docs" || strings.HasPrefix(normalized, "docs/")
}

func legacyScanPathAllowlisted(path string) bool {
	normalized := normalizeLegacyScanPath(path)
	return normalized == legacyScanAllowedDetectorPath ||
		normalized == legacyScanAllowedTestPath
}

// scanLegacyShellPrefixPaths scans the given repository-relative paths under
// root for the legacy external shell prefix. Only Go files are inspected,
// docs are skipped, and the two allowlisted exact paths are ignored.
// Violations report path, line, and a bounded content snippet.
func scanLegacyShellPrefixPaths(root string, paths []string) ([]legacyScanViolation, error) {
	violations := make([]legacyScanViolation, 0)
	for _, rawPath := range paths {
		normalized := normalizeLegacyScanPath(rawPath)
		if !strings.HasSuffix(normalized, ".go") {
			continue
		}
		if legacyScanPathIgnored(normalized) || legacyScanPathAllowlisted(normalized) {
			continue
		}
		fullPath := filepath.Join(root, filepath.FromSlash(normalized))
		data, err := os.ReadFile(fullPath)
		if err != nil {
			return nil, fmt.Errorf("could not read candidate Go file %s: %w", normalized, err)
		}
		for index, line := range strings.Split(string(data), "\n") {
			if !strings.Contains(line, legacyShellWarningTestPrefix) {
				continue
			}
			snippet := strings.TrimSpace(line)
			if len(snippet) > legacyScanSnippetLimit {
				snippet = fmt.Sprintf("%s...", snippet[:legacyScanSnippetLimit])
			}
			violations = append(violations, legacyScanViolation{
				Path:    normalized,
				Line:    index + 1,
				Snippet: snippet,
			})
		}
	}
	return violations, nil
}

func legacyScanModuleRoot(t *testing.T) string {
	t.Helper()
	_, sourceFile, _, ok := runtime.Caller(0)
	require.True(t, ok, "the test source location must be available")
	dir := filepath.Dir(sourceFile)
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		require.NotEqual(t, dir, parent, "go.mod must exist above the test file")
		dir = parent
	}
}

func legacyScanTrackedGoFiles(t *testing.T, root string) []string {
	t.Helper()
	output, err := exec.Command("git", "-C", root, "ls-files", "-z", "--", "*.go").Output()
	require.NoError(t, err, "git ls-files must enumerate tracked Go files")
	rawPaths := strings.Split(string(output), "\x00")
	paths := make([]string, 0, len(rawPaths))
	for _, path := range rawPaths {
		if path == "" {
			continue
		}
		paths = append(paths, path)
	}
	require.NotEmpty(t, paths)
	return paths
}

func writeLegacyScanFixture(t *testing.T, root, relativePath, content string) {
	t.Helper()
	fullPath := filepath.Join(root, filepath.FromSlash(relativePath))
	require.NoError(t, os.MkdirAll(filepath.Dir(fullPath), 0o755))
	require.NoError(t, os.WriteFile(fullPath, []byte(content), 0o600))
}

// TestNoLegacyShellPrefixInTrackedGoFiles is the repository regression scan:
// every tracked Go production and test file except the two allowlisted exact
// paths must be free of the legacy external shell prefix.
func TestNoLegacyShellPrefixInTrackedGoFiles(t *testing.T) {
	root := legacyScanModuleRoot(t)
	paths := legacyScanTrackedGoFiles(t, root)

	violations, err := scanLegacyShellPrefixPaths(root, paths)
	require.NoError(t, err)
	if len(violations) > 0 {
		details := make([]string, 0, len(violations))
		for _, violation := range violations {
			details = append(details, fmt.Sprintf("%s:%d: %s", violation.Path, violation.Line, violation.Snippet))
		}
		t.Fatalf("legacy shell prefix found in tracked Go files:\n%s", strings.Join(details, "\n"))
	}
}

// TestNoLegacyShellPrefixScannerDetectsTempFixtureAndSkipsAllowlist is the
// deliberate-failure self-check: a runtime temporary fixture outside tracked
// files triggers a violation, while clean fixtures, the allowlisted paths,
// docs, and non-Go files are skipped.
func TestNoLegacyShellPrefixScannerDetectsTempFixtureAndSkipsAllowlist(t *testing.T) {
	tempRoot := t.TempDir()
	prefix := legacyShellWarningTestPrefix
	fixtureContent := fmt.Sprintf("package fixture\n\n// %s token\nvar clean = true\n", prefix)

	writeLegacyScanFixture(t, tempRoot, "legacy_fixture.go", fixtureContent)
	writeLegacyScanFixture(t, tempRoot, "clean_fixture.go", "package fixture\n\nvar clean = true\n")
	writeLegacyScanFixture(t, tempRoot, legacyScanAllowedDetectorPath, fixtureContent)
	writeLegacyScanFixture(t, tempRoot, legacyScanAllowedTestPath, fixtureContent)
	writeLegacyScanFixture(t, tempRoot, "docs/ignored.go", fixtureContent)
	writeLegacyScanFixture(t, tempRoot, "notes.txt", fixtureContent)

	violations, err := scanLegacyShellPrefixPaths(tempRoot, []string{
		"legacy_fixture.go",
		"clean_fixture.go",
		legacyScanAllowedDetectorPath,
		legacyScanAllowedTestPath,
		"docs/ignored.go",
		"notes.txt",
	})
	require.NoError(t, err)
	require.Len(t, violations, 1, "only the temporary legacy fixture may be reported")
	assert.Equal(t, "legacy_fixture.go", violations[0].Path)
	assert.Equal(t, 3, violations[0].Line)
	assert.Contains(t, violations[0].Snippet, prefix)

	cleanViolations, err := scanLegacyShellPrefixPaths(tempRoot, []string{
		"clean_fixture.go",
		legacyScanAllowedDetectorPath,
		legacyScanAllowedTestPath,
		"docs/ignored.go",
		"notes.txt",
	})
	require.NoError(t, err)
	assert.Empty(t, cleanViolations,
		"clean fixtures, allowlisted paths, docs, and non-Go files must not report violations")
}

type legacyWarningFixtureTool struct {
	name string
}

func (f *legacyWarningFixtureTool) Name() string { return f.name }
func (f *legacyWarningFixtureTool) Description() string {
	return "Fixture tool for the legacy shell warning regression."
}
func (f *legacyWarningFixtureTool) Call(_ context.Context, _ string) (string, error) {
	return "{}", nil
}
func (f *legacyWarningFixtureTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        f.name,
			Description: f.Description(),
			Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		},
	}
}
func (f *legacyWarningFixtureTool) ValidateParameters(_ map[string]any) error { return nil }
func (f *legacyWarningFixtureTool) HasRequestScopedState() bool               { return false }

// isolateLegacyWarningRegistry snapshots and removes any registered legacy
// prefix tools plus the named entries, restoring the prior registry state on
// cleanup so the warning count stays deterministic.
func isolateLegacyWarningRegistry(t *testing.T, names ...string) {
	t.Helper()
	registry := GetLangChainToolRegistry()
	snapshot := make(map[string]LangChainTool)
	for _, name := range registry.ListTools() {
		if strings.HasPrefix(name, legacyShellWarningTestPrefix) || slices.Contains(names, name) {
			tool, err := registry.GetTool(name)
			require.NoError(t, err)
			snapshot[name] = tool
			require.NoError(t, registry.RemoveTool(name))
		}
	}
	t.Cleanup(func() {
		for _, tool := range snapshot {
			assert.NoError(t, registry.RegisterTool(tool))
		}
		for _, name := range names {
			if _, existed := snapshot[name]; existed {
				continue
			}
			_ = registry.RemoveTool(name)
		}
	})
}

func observedStringSliceField(t *testing.T, value any) []string {
	t.Helper()
	switch typed := value.(type) {
	case []string:
		return append([]string(nil), typed...)
	case []any:
		out := make([]string, 0, len(typed))
		for _, item := range typed {
			text, ok := item.(string)
			require.True(t, ok, "tools field entries must be strings")
			out = append(out, text)
		}
		return out
	default:
		t.Fatalf("tools field has unexpected type %T", value)
		return nil
	}
}

// TestLegacyShellWarningStartup exercises the real executor startup path with
// shell disabled and enabled: a fake legacy-named registration triggers one
// structured warning with sorted names, initialization succeeds, and the
// legacy and unrelated MCP fixtures stay registered and callable. Unrelated
// MCP fixtures alone never trigger the warning.
func TestLegacyShellWarningStartup(t *testing.T) {
	const unrelatedName = "mcp_generic_fixture"
	legacyAlpha := fmt.Sprintf("%salpha_run", legacyShellWarningTestPrefix)
	legacyZeta := fmt.Sprintf("%szeta_run", legacyShellWarningTestPrefix)

	cases := []struct {
		name         string
		shellEnabled bool
		withLegacy   bool
	}{
		{name: "shell disabled without legacy tools", shellEnabled: false, withLegacy: false},
		{name: "shell disabled with legacy tools", shellEnabled: false, withLegacy: true},
		{name: "shell enabled host without legacy tools", shellEnabled: true, withLegacy: false},
		{name: "shell enabled host with legacy tools", shellEnabled: true, withLegacy: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			isolateLegacyWarningRegistry(t,
				legacyAlpha,
				legacyZeta,
				unrelatedName,
				"execute_command",
				"shell_info",
			)
			isolateBotIDProvider(t)

			raw := config.DefaultShellConfig()
			raw.Enabled = tc.shellEnabled
			raw.Shell = "sh"
			raw.Environments = map[string]config.ShellEnvironmentConfig{
				"host": {
					Runtime: "host",
					Host:    config.ShellHostConfig{WorkingDir: t.TempDir()},
				},
			}
			setShellRegistrationConfig(t, &config.Config{Shell: raw})

			registry := GetLangChainToolRegistry()
			require.NoError(t, registry.RegisterTool(&legacyWarningFixtureTool{name: unrelatedName}))
			if tc.withLegacy {
				require.NoError(t, registry.RegisterTool(&legacyWarningFixtureTool{name: legacyZeta}))
				require.NoError(t, registry.RegisterTool(&legacyWarningFixtureTool{name: legacyAlpha}))
			}
			logs := shellRegistrationCaptureLogs(t)

			executor, err := NewToolExecutor(newMockRepository())
			require.NoError(t, err, "legacy registrations must not fail executor initialization")
			t.Cleanup(func() { _ = executor.Close() })

			entries := logs.FilterMessage(legacyShellWarningMessage).
				FilterLevelExact(zapcore.WarnLevel).
				All()
			if tc.withLegacy {
				require.Len(t, entries, 1)
				fields := entries[0].ContextMap()
				assert.Equal(t, "shell", fields["component"])
				assert.EqualValues(t, 2, fields["count"])
				assert.Equal(t, []string{legacyAlpha, legacyZeta},
					observedStringSliceField(t, fields["tools"]))
			} else {
				assert.Empty(t, entries, "an unrelated MCP fixture must not trigger the legacy warning")
				for _, entry := range logs.All() {
					assert.NotContains(t, entry.Message, "retire the external MCP shell server")
				}
			}

			names := executor.ListTools()
			assert.Contains(t, names, unrelatedName)
			if tc.withLegacy {
				assert.Contains(t, names, legacyAlpha)
				assert.Contains(t, names, legacyZeta)
			}
			if tc.shellEnabled {
				assert.Contains(t, names, "execute_command")
				assert.Contains(t, names, "shell_info")
			} else {
				assert.NotContains(t, names, "execute_command")
				assert.NotContains(t, names, "shell_info")
			}

			unrelatedTool, getErr := registry.GetTool(unrelatedName)
			require.NoError(t, getErr)
			unrelatedOut, callErr := unrelatedTool.Call(t.Context(), "{}")
			require.NoError(t, callErr)
			assert.Equal(t, "{}", unrelatedOut)

			if tc.withLegacy {
				legacyTool, legacyErr := registry.GetTool(legacyAlpha)
				require.NoError(t, legacyErr)
				legacyOut, legacyCallErr := legacyTool.Call(t.Context(), "{}")
				require.NoError(t, legacyCallErr)
				assert.Equal(t, "{}", legacyOut)
			}
		})
	}
}
