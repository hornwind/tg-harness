package tools_test

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

const (
	shellDocsConfigurationExampleLink = "#combined-configuration-example"
	shellDocsConfigTemplateLink       = "../config-template.yaml"
	shellDocsFilterSourceLink         = "../internal/ai/tools/shell/filter.go"
	shellDocsToolsConfigShellLink     = "configuration.md#shell"
	shellDocsToolsExampleLink         = "configuration.md#combined-configuration-example"
	shellDocsToolsTemplateLink        = "../config-template.yaml"
	shellDocsToolsFilterSourceLink    = "../internal/ai/tools/shell/filter.go"
	shellDocsREADMEConfigExampleLink  = "../../../docs/configuration.md#combined-configuration-example"
	shellDocsREADMEConfigShellLink    = "../../../docs/configuration.md#shell"
	shellDocsREADMETemplateLink       = "../../../config-template.yaml"
	shellDocsREADMEFilterLink         = "shell/filter.go"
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
		slug := strings.ReplaceAll(strings.ToLower(heading), " ", "-")
		anchors = append(anchors, slug)
	}
	return anchors
}

func shellDocsAssertRelativeLink(t *testing.T, root, documentPath, link string) {
	t.Helper()
	require.Contains(t, shellDocsReadFile(t, root, documentPath), link)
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

func shellDocsAssertEachPresent(t *testing.T, content string, fragments []string) {
	t.Helper()
	for _, fragment := range fragments {
		assert.Contains(t, content, fragment)
	}
}

func shellDocsAssertNoStaleClaims(t *testing.T, content string) {
	t.Helper()
	lowered := strings.ToLower(content)
	for _, claim := range []string{
		"environment aliases are supported",
		"supported environment aliases",
		"env aliases are supported",
		"per-chat shells are isolated",
		"per-chat isolation is implemented",
		"isolated per chat",
		"each chat gets its own shell container",
	} {
		assert.NotContains(t, lowered, claim)
	}
}

func TestShellDocsTemplate(t *testing.T) {
	root := shellDocsModuleRoot(t)
	content := shellDocsReadFile(t, root, "config-template.yaml")

	shellDocsAssertEachPresent(t, content, []string{
		"# shell:",
		"#   enabled: false",
		"#   runtime: \"cri\"",
		"#   shell: \"bash\"",
		"#   timeout: \"60s\"",
		"#   max_output_bytes: 32768",
		"#   host:",
		"inheritEnv: [PATH, HOME, LANG, USER, TZ]",
		"#     env: []",
		"#     workingDir: \"\"",
		"#   cri:",
		"runtimeEndpoint: \"unix:///run/cri-dockerd.sock\"",
		"instanceName: \"\"",
		"lifetime: \"0\"",
		"conflictPolicy: \"Error\"",
		"image: \"\"",
		"imagePullPolicy: \"IfNotPresent\"",
		"#     command: []",
		"#     args: []",
		"#     resources:",
		"#       limits:",
		"cpu: \"1000m\"",
		"memory: \"1Gi\"",
		"#     securityContext:",
		"runAsUser: 1000",
		"runAsGroup: 1000",
		"allowPrivilegeEscalation: false",
		"readOnlyRootFilesystem: false",
		"capabilities:",
		"drop: [\"ALL\"]",
		"#     volumes:",
		"hostPath:",
		"type: Directory",
		"type: DirectoryOrCreate",
		"#     volumeMounts:",
		"mountPath: /workspace",
		"mountPath: /scratch",
		"readOnly: true",
		"YAML-only",
		"no supported environment-variable",
		"TG_BOT_SHELL_*",
		"TG_BOT_SHELL.*",
		"AutomaticEnv",
		"unsupported and unstable",
		"--streaming-bind-addr=127.0.0.1",
		"retire the external MCP shell server",
		"shares the kernel",
		"run as root under image defaults",
		"all admitted chats",
		"management socket outside all workload mounts",
	})

	for line := range strings.SplitSeq(content, "\n") {
		assert.False(t, strings.HasPrefix(strings.TrimSpace(line), "shell:"),
			"template must keep the shell section commented")
	}

	var parsed map[string]any
	require.NoError(t, yaml.Unmarshal([]byte(content), &parsed), "template must remain valid YAML")
	_, hasShell := parsed["shell"]
	assert.False(t, hasShell, "loading the template must leave shell disabled")
}

func TestShellDocsConfiguration(t *testing.T) {
	root := shellDocsModuleRoot(t)
	documentPath := "docs/configuration.md"
	content := shellDocsReadFile(t, root, documentPath)

	shellDocsAssertEachPresent(t, content, []string{
		"## Shell",
		"disabled by default (`shell.enabled: false`)",
		"validation is a no-op",
		"only the selected `runtime` block",
		"Changing `shell.enabled` or `shell.runtime` requires a restart",
		"no automatic fallback from `cri` to `host`",
		"grants commands the bot process's OS access",
		"YAML-only",
		"no explicit bindings are added",
		"underscore spellings such as `TG_BOT_SHELL_*` never resolve",
		"dotted `TG_BOT_SHELL.*`",
		"AutomaticEnv",
		"unsupported and unstable",
		"omitted `shell.host.inheritEnv` uses the five-name default",
		"`inheritEnv: []` inherits nothing",
		"omitted `capabilities.drop` uses `[\"ALL\"]`",
		"`capabilities.drop: []` drops none",
		"`\"0\"` disables",
		"`runAsUser: 0` is explicit root",
		"`runAsGroup` without `runAsUser` is rejected",
		"Duplicate mount paths are rejected",
		"nested or overlapping mount paths are accepted syntactically",
		"runtime-dependent",
		"unreferenced volumes are validated syntactically but never provisioned",
		"Disabled malformed sections are ignored",
		"`Config.String()` is unchanged",
		"shares the kernel",
		"may run as root",
		"management socket outside all workload mounts",
		"`filesystemAccessible`",
		"resolution boundary",
		"cannot prove OS access, namespace identity",
		"`ScopeSummarization`",
		"Unknown/future scope values",
		"execution only, fail-closed",
		"retire the external MCP shell server and review stale `tool_search` overrides",
		"without compatibility aliases",
		"no per-chat isolation",
		"--streaming-bind-addr=127.0.0.1",
		"status-less clean EOF",
		"nil streaming result",
		"`WaitDelay`",
		"observed non-101/non-3xx HTTP upgrade rejection",
		"transport failure without an observed HTTP response",
		"guarded noclobber subshell",
		"experimental",
		"`Recreate` removes all conflicting sandboxes",
		"config-hash",
		"imagePullPolicy",
		"30 seconds per CRI unary management/status/Exec-negotiation RPC",
		"5 minutes for image pull",
		"15 seconds for stream establishment",
		"60 seconds per probe attempt",
		"60 seconds for the startup attempt",
		"30 seconds for background launcher control",
		"without cgroup or Docker inspection",
		"No compatibility is claimed for containerd or CRI-O",
		"ExecSync",
		"16 MiB",
		"session URL is never logged",
		"contextual klog",
		"backgroundOperatorFilter",
		"allowAll",
		"trailing top-level shell background operator `&`",
		"no job manager",
		"invalid UTF-8",
		"bytes omitted by output limit",
		"recreation_pending",
		"documents the same keys with disabled defaults",
	})

	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsConfigurationExampleLink)
	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsConfigTemplateLink)
	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsFilterSourceLink)
	shellDocsAssertNoStaleClaims(t, content)
}

func TestShellDocsToolsAndAgents(t *testing.T) {
	root := shellDocsModuleRoot(t)
	documentPath := "docs/tools-and-agents.md"
	content := shellDocsReadFile(t, root, documentPath)

	shellDocsAssertEachPresent(t, content, []string{
		"## Shell tools",
		"`execute_command`",
		"`shell_info`",
		"required non-empty `command`",
		"`directory`",
		"`timeout`",
		"`background`",
		`status: "completed"`,
		`status: "timeout"`,
		`status: "started"`,
		"`pid`",
		"`log_file`",
		"ScopeMain",
		"ScopeSubagentLeaf",
		"ScopeOrchestrator",
		"ScopeCron",
		"ScopeWiki",
		"ScopeDreaming",
		"ScopeSummarization",
		"Unknown/future scopes",
		"fail-closed",
		"backgroundOperatorFilter",
		"allowAll",
		"trailing top-level shell `&`",
		"`background: true`",
		"bytes omitted by output limit",
		"shared across all admitted chats and groups",
		"fresh shell",
		"mountPath",
		"DirectoryOrCreate",
		"filesystemAccessible",
		"cri-dockerd v0.4.11",
		"--streaming-bind-addr=127.0.0.1",
		"conflictPolicy: Recreate",
		"config-hash",
		"lifetime",
		"external MCP shell server",
		"tool_search.extra_deferred",
		"retire the external MCP shell server",
		"strictly read-only",
		"no per-chat isolation",
		"operator-only",
		"Combined configuration example](configuration.md#combined-configuration-example)",
		"template](../config-template.yaml)",
		"Command filter interface](../internal/ai/tools/shell/filter.go)",
	})

	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsToolsConfigShellLink)
	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsToolsExampleLink)
	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsToolsTemplateLink)
	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsToolsFilterSourceLink)
	shellDocsAssertNoStaleClaims(t, content)
}

func TestShellDocsUsage(t *testing.T) {
	root := shellDocsModuleRoot(t)
	content := shellDocsReadFile(t, root, "docs/usage.md")

	shellDocsAssertEachPresent(t, content, []string{
		"## Shell commands",
		"`execute_command`",
		"`shell_info`",
		"Ask for outcomes in plain language",
		"operator chooses the runtime",
		"model cannot change them",
		"shared across all admitted chats and groups",
		"fresh shell",
		"per-chat isolation is not provided",
		"host timeout",
		"process may still be running and writing files",
		"background: true",
		"trailing top-level `&`",
		"returns only a runtime-local PID and a combined log path",
		"no job manager",
		"can grow without bound",
		"the `truncated` field is true only for budget omission",
		"Redirect output to a file",
		"read-only",
		"omits environment names and values",
		"filesystemAccessible",
		"Wiki agents, Dreaming runs, and internal summarization cannot use",
		"cri-dockerd v0.4.11",
		"--streaming-bind-addr=127.0.0.1",
		"YAML-only",
		"no supported environment-variable aliases",
		"retire it and review stale `tool_search` overrides",
		"legacy shell tool names",
		"generic MCP",
		"host mode is never an automatic fallback from CRI",
	})

	shellDocsAssertNoStaleClaims(t, content)
}

func TestShellDocsREADME(t *testing.T) {
	root := shellDocsModuleRoot(t)
	documentPath := "internal/ai/tools/README.md"
	content := shellDocsReadFile(t, root, documentPath)

	shellDocsAssertEachPresent(t, content, []string{
		"## Embedded Shell Tools",
		"`execute_command`",
		"`shell_info`",
		"`shell.enabled`",
		"no shell service is constructed",
		"no gRPC connection, image call, discovery, probe, or tool registration occurs",
		"startup synchronously runs bounded ensure/recovery",
		"60-second startup attempt deadline",
		"startup continues with both tools registered",
		"next authorized valid `execute_command` retries recovery",
		"`shell_info` never recovers",
		"no automatic host fallback",
		"strictly read-only",
		"`HasRequestScopedState() == false`",
		"`parallel.Substrings`",
		"metrics.RecordToolCall",
		"JSON object string",
		`status: "completed"`,
		`status: "timeout"`,
		`status: "started"`,
		"status-less clean EOF",
		"WaitDelay",
		"trailing top-level `&`",
		"backgroundOperatorFilter",
		"allowAll",
		"guarded noclobber subshell",
		"30-second control deadline",
		"unknown-outcome error without replay",
		"bytes omitted by output limit",
		"ScopeSummarization",
		"execution-scope allowlist",
		"ScopeWiki",
		"ScopeDreaming",
		"ScopeCron",
		"ScopeOrchestrator",
		"ScopeSubagentLeaf",
		"ScopeMain",
		"unknown/future scopes are denied",
		"toolsearch.ScopeExclusions",
		"WithoutTools",
		"no per-chat filtering",
		"has a JSON object schema",
		"accepts only an empty object",
		"host mode",
		"CRI mode",
		"shares the kernel",
		"filesystemAccessible",
		"management socket outside all workload mounts",
		"cri-dockerd v0.4.11",
		"--streaming-bind-addr=127.0.0.1",
		"NewFallbackExecutor",
		"observed non-101/non-3xx HTTP upgrade rejection",
		"without fallback or replay",
		"ExecSync",
		"16 MiB",
		"session URLs",
		"discard klog logger",
		"config-hash",
		"lifetime",
		"conflictPolicy",
		"image pull policy",
		"recreation_pending",
		"unavailable",
		"without cgroup or Docker inspection",
		"ToolExecutor.Close",
		"errors.Join",
		"without stopping containers/sandboxes",
		"legacy external shell prefix",
		"retire the external MCP shell server and stale tool-search overrides",
		"generic MCP support unchanged",
		"no compatibility aliases",
		"documents the same keys and defaults",
		"manual live CRI gate against Docker Engine and cri-dockerd v0.4.11 has not been executed in this environment",
		"no live interoperability is claimed until it is observed",
	})

	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsREADMEConfigExampleLink)
	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsREADMEConfigShellLink)
	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsREADMETemplateLink)
	shellDocsAssertRelativeLink(t, root, documentPath, shellDocsREADMEFilterLink)
	shellDocsAssertNoStaleClaims(t, content)
}
