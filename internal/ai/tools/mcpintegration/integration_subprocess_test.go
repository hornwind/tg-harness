package mcpintegration

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/mark3labs/mcp-go/mcp"
	"github.com/mark3labs/mcp-go/server"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mcpHelperToolEchoName is the tool name the helper exposes for normal
// successful calls. It echoes the "text" argument verbatim.
const mcpHelperToolEchoName = "echo"

const mcpHelperToolHangName = "hang"

// TestMCPHelperProcess is the helper-binary entry point. It is NEVER run as
// a normal test; the integration tests below re-invoke the test binary with
// MCP_HELPER_PROCESS=1, which makes this function run a real stdio MCP
// server and exit when the server finishes.
//
// The helper exposes one tool ("echo") and writes its OS PID to the path in
// MCP_HELPER_PID_FILE so the controlling test can kill it directly (this is
// more reliable than asking the helper to self-terminate, which races with
// pipe flushing and JSON-RPC response delivery).
func TestMCPHelperProcess(t *testing.T) {
	if os.Getenv("MCP_HELPER_PROCESS") != "1" {
		t.Skip("only runs as a helper subprocess")
	}

	// Write our PID so the parent test can send us a signal to simulate
	// mid-session death.
	if pidFile := os.Getenv("MCP_HELPER_PID_FILE"); pidFile != "" {
		_ = os.WriteFile(pidFile, []byte(formatPID(os.Getpid())), 0o600)
	}

	srv := server.NewMCPServer("test-helper", "1.0.0")

	srv.AddTool(mcp.NewTool(mcpHelperToolEchoName,
		mcp.WithDescription("echoes the text argument"),
		mcp.WithString("text", mcp.Description("text to echo")),
	), func(ctx context.Context, req mcp.CallToolRequest) (*mcp.CallToolResult, error) {
		text := ""
		if args, ok := req.Params.Arguments.(map[string]any); ok {
			if v, ok := args["text"].(string); ok {
				text = v
			}
		}
		return &mcp.CallToolResult{
			Content: []mcp.Content{mcp.NewTextContent(text)},
			IsError: false,
		}, nil
	})

	if os.Getenv("MCP_HELPER_HANG_TOOL") == "1" {
		srv.AddTool(mcp.NewTool(mcpHelperToolHangName,
			mcp.WithDescription("blocks forever; simulates a wedged server"),
		), func(ctx context.Context, req mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			<-make(chan struct{})
			return nil, errors.New("hang tool unexpectedly resumed")
		})
	}

	// ServeStdio blocks until stdin closes or the process is killed. When
	// the controlling test sends SIGKILL, the process disappears and the
	// client's in-flight CallTool observes a down-signal.
	if err := server.ServeStdio(srv); err != nil {
		// ServeStdio returns an error on pipe close; normal shutdown.
		os.Exit(0)
	}
	os.Exit(0)
}

// formatPID formats a PID as a decimal string. Kept as a helper to avoid
// strconv overhead and keep the import list minimal in the helper path.
func formatPID(pid int) string {
	if pid == 0 {
		return "0"
	}
	digits := []byte{}
	if pid < 0 {
		pid = -pid
	}
	for pid > 0 {
		digits = append([]byte{byte('0' + pid%10)}, digits...)
		pid /= 10
	}
	return string(digits)
}

// helperCommand returns *exec.Cmd that runs the test binary in helper-process
// mode (an MCP stdio server). The same test binary is re-invoked; the
// MCP_HELPER_PROCESS env var makes TestMCPHelperProcess take over.
func helperCommand(t *testing.T) (string, []string) {
	t.Helper()
	// Resolve the test binary path. `go test -c` would be cleaner but the
	// in-place re-exec via os.Args[0] is the standard Go pattern and works
	// under -race (the race detector is enabled in the helper too).
	testBin, err := os.Executable()
	require.NoError(t, err, "could not resolve test binary path")
	return testBin, []string{"-test.run", "^TestMCPHelperProcess$", "-test.v"}
}

// =============================================================================
// Integration scenario 1: kill mid-session -> reconnect + succeed.
// =============================================================================

func TestIntegration_KillMidSession_ReconnectAndSucceed(t *testing.T) {
	if testing.Short() {
		t.Skip("integration subprocess test; skipped in -short mode")
	}

	cmd, args := helperCommand(t)

	cfg := &MCPServerConfig{
		Command:     cmd,
		Args:        args,
		Timeout:     10 * time.Second,
		MaxFailures: 3,
	}
	// Set the helper-mode env vars on the subprocess. MCP_HELPER_PROCESS=1
	// makes the child run the MCP helper; MCP_HELPER_PID_FILE tells it
	// where to write its OS PID so this test can kill it directly.
	pidFile := filepath.Join(t.TempDir(), "helper.pid")
	cfg.Env = map[string]string{
		"MCP_HELPER_PROCESS":  "1",
		"MCP_HELPER_PID_FILE": pidFile,
	}

	client, err := NewMCPClient("kill-mid-session", cfg)
	require.NoError(t, err)

	// Bound the whole test so a logic bug cannot hang the suite.
	watchdogCtx, watchdogCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer watchdogCancel()

	// Initial connect spawns the helper subprocess.
	require.NoError(t, client.Connect(watchdogCtx),
		"initial Connect must succeed against the real helper subprocess")
	require.True(t, client.Connected.Load(), "client must be connected")

	// First CallTool: happy path. Use "echo" so the helper stays alive.
	firstRes, firstErr := client.CallTool(watchdogCtx, mcpHelperToolEchoName,
		map[string]any{"text": "first"})
	require.NoError(t, firstErr, "first CallTool must succeed")
	require.Len(t, firstRes.Content, 1, "first CallTool must return one content block")
	require.Equal(t, "first", firstRes.Content[0].(mcp.TextContent).Text,
		"first CallTool must echo the input")

	// Read the helper's PID and SIGKILL it to simulate a mid-session
	// subprocess crash. This is more reliable than asking the helper to
	// self-terminate (which races with JSON-RPC response flushing).
	helperPID := readHelperPID(t, pidFile)
	proc, err := os.FindProcess(helperPID)
	require.NoError(t, err, "could not find helper process")
	// Start a SEPARATE CallTool in the background that will be in-flight
	// when the kill lands. This guarantees the client's transport read is
	// pending against the dying process, matching the real-world scenario
	// (subprocess dies while the client is waiting for a response). We
	// use a long-block helper by calling echo with no concurrent writes
	// pending yet — actually simpler: kill first, then call.
	require.NoError(t, proc.Signal(syscall.SIGKILL),
		"could not kill helper subprocess to simulate mid-session death")

	// Wait briefly so the kernel reaps the process and closes the pipes
	// before the next client write.
	time.Sleep(100 * time.Millisecond)

	// The failed invocation is never replayed. A later invocation reconnects.
	_, lostErr := client.CallTool(watchdogCtx, mcpHelperToolEchoName, map[string]any{"text": "lost"})
	require.Error(t, lostErr)
	assert.Contains(t, lostErr.Error(), "outcome is unknown")
	assert.False(t, client.Connected.Load())
	healedRes, healedErr := client.CallTool(watchdogCtx, mcpHelperToolEchoName, map[string]any{"text": "healed"})
	require.NoError(t, healedErr)
	require.Len(t, healedRes.Content, 1)
	assert.Equal(t, "healed", healedRes.Content[0].(mcp.TextContent).Text)
	assert.NotEqual(t, helperPID, readHelperPID(t, pidFile))
	assert.True(t, client.Connected.Load())
	require.NoError(t, client.Disconnect())

}

// readHelperPID reads the helper's OS PID from the file it wrote at startup.
// Retries briefly because the helper writes the file asynchronously after
// ServeStdio starts.
func readHelperPID(t *testing.T, pidFile string) int {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		data, err := os.ReadFile(pidFile)
		if err == nil && len(data) > 0 {
			pid, convErr := strconv.Atoi(strings.TrimSpace(string(data)))
			if convErr == nil && pid > 0 {
				return pid
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("helper did not write its PID file %q within 3s", pidFile)
	return 0
}

func TestIntegration_TimeoutPreservesProcess(t *testing.T) {
	if testing.Short() {
		t.Skip("integration subprocess test")
	}
	cmd, args := helperCommand(t)
	pidFile := filepath.Join(t.TempDir(), "helper.pid")
	cfg := &MCPServerConfig{Command: cmd, Args: args, Timeout: 5 * time.Second, Env: map[string]string{
		"MCP_HELPER_PROCESS": "1", "MCP_HELPER_PID_FILE": pidFile, "MCP_HELPER_HANG_TOOL": "1",
	}}
	client, err := NewMCPClient("timeout-preserved", cfg)
	require.NoError(t, err)
	require.NoError(t, client.Connect(t.Context()))
	t.Cleanup(func() { _ = client.Disconnect() })
	pid := readHelperPID(t, pidFile)
	gen := client.generation.Load()
	// Keep initialization generous for race builds, then cap the individual request.
	client.Config.Timeout = 100 * time.Millisecond
	_, err = client.CallTool(t.Context(), mcpHelperToolHangName, nil)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Contains(t, err.Error(), "outcome is unknown")
	assert.True(t, client.Connected.Load())
	assert.Equal(t, gen, client.generation.Load())
	assert.Equal(t, pid, readHelperPID(t, pidFile))
	result, err := client.CallTool(t.Context(), mcpHelperToolEchoName, map[string]any{"text": "after"})
	require.NoError(t, err)
	require.Len(t, result.Content, 1)
	assert.Equal(t, "after", result.Content[0].(mcp.TextContent).Text)
	assert.Equal(t, pid, readHelperPID(t, pidFile))
}

// =============================================================================
// Integration scenario 2: missing command -> graceful failure to LLM.
// =============================================================================

func TestIntegration_MissingCommand_GracefulLLMError_FR8(t *testing.T) {
	if testing.Short() {
		t.Skip("integration subprocess test; skipped in -short mode")
	}

	cfg := &MCPServerConfig{
		// A command name guaranteed not to exist on PATH. The factory's
		// NewStdioMCPClient -> exec.LookPath / Start will fail with an
		// "exec:" shaped error.
		Command:     "/nonexistent-mcp-server-xyz-12345",
		Args:        []string{},
		Timeout:     1 * time.Second,
		MaxFailures: 2,
	}
	client, err := NewMCPClient("missing-command", cfg)
	require.NoError(t, err)

	// Pre-flight: the command really does not exist. If somehow it does,
	// skip rather than produce a misleading pass.
	if _, lookupErr := exec.LookPath(cfg.Command); lookupErr == nil {
		t.Skipf("preflight: %q unexpectedly exists on PATH; cannot test missing-command path", cfg.Command)
	}

	watchdogCtx, watchdogCancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer watchdogCancel()

	var callErr error
	var res *mcp.CallToolResult
	runWithWatchdog(t, 15*time.Second, func() {
		res, callErr = client.CallTool(watchdogCtx, "any_tool", nil)
	})

	// Graceful failure, NOT a panic.
	require.NotNil(t, callErr, "missing command MUST surface an error")
	require.Nil(t, res, "no result on failure")

	// Connected stays false (the spawn never succeeded).
	assert.False(t, client.Connected.Load(),
		"Connected must remain false when the command does not exist")

	// NO raw Go-internal / exec error text leaks. The actionable
	// message must be plain-language. These substrings are exactly what
	// would leak if the spawn error were formatted via %v/%s.
	errStr := callErr.Error()
	for _, forbidden := range []string{
		"exec:", "fork/exec", "no such file or directory",
		"executable file not found", "PATH",
		"failed to create MCP client", "failed to start",
	} {
		assert.NotContains(t, errStr, forbidden,
			"raw %q MUST NOT leak into the LLM-facing message; got: %s",
			forbidden, errStr)
	}

	// The message must be plain-language and self-contained: name the
	// server, state what happened, give recovery guidance.
	assert.Contains(t, errStr, "missing-command",
		"error must name the server; got: %s", errStr)
	assert.Contains(t, errStr, "could not be started",
		"error must state what happened in plain language; got: %s", errStr)
	assert.Contains(t, errStr, "retry",
		"error must give recovery guidance; got: %s", errStr)

	// The raw spawn error stays reachable via errors.Is/As on the chain
	// for tests/internal code (the LLM-facing message omits raw text but
	// keeps it in the chain).
	var tce *translatedConnectError
	assert.True(t, errors.As(callErr, &tce),
		"connect-time failure must be a *translatedConnectError; got %T", callErr)
	assert.NotNil(t, tce.Unwrap(),
		"raw cause must be preserved via Unwrap for tests / internal code")
}
