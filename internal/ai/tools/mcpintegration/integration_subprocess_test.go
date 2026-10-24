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

// =============================================================================
// Integration subprocess tests.
//
// These tests spawn a REAL MCP stdio server (a small Go helper compiled into
// the test binary and re-invoked via os.Args[0]) to exercise the full
// spawn -> Initialize -> CallTool -> death -> reconnect -> success path that
// the unit tests cover only via the fake ClientConn.
//
// Three scenarios:
//  1. Kill mid-session: a successful CallTool, then the subprocess dies, then
//     the next CallTool reconnects (within MaxFailures) and succeeds.
//  2. Missing command: a server whose Command does not exist fails GRACEFULLY
//     with a plain-language LLM-facing error (no panic, no raw exec: leak).
//  3. Timeout hard-restart: a tool call whose handler never responds times
//     out per-attempt; each timeout synchronously kills + respawns the wedged
//     subprocess, and the follow-up call recovers on the fresh process.
//
// Helper-binary pattern: the test process is re-executed with
// MCP_HELPER_PROCESS=1, which makes TestMCPHelperProcess take over and run
// the stdio MCP server (calling os.Exit(0) when done). The controlling test
// spawns `go test -run TestMCPHelperProcess` as the MCP subprocess command.
// =============================================================================

// mcpHelperToolEchoName is the tool name the helper exposes for normal
// successful calls. It echoes the "text" argument verbatim.
const mcpHelperToolEchoName = "echo"

// mcpHelperToolHangName is the tool name the helper exposes ONLY when the
// controlling test sets MCP_HELPER_HANG_TOOL=1 (the timeout-restart
// scenario). Its handler never responds, simulating a wedged server
// process that must be hard-restarted by the client.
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

	// The "hang" tool is registered only when the controlling test opts in
	// via MCP_HELPER_HANG_TOOL=1, leaving the KillMidSession surface
	// unchanged. The handler blocks forever on a channel nobody closes:
	// the client's per-attempt deadline fires, and the hard restart kills
	// this process mid-block.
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

// TestIntegration_KillMidSession_ReconnectAndSucceed spawns a real MCP server,
// makes a successful CallTool, triggers a subprocess death, then makes another
// CallTool which MUST reconnect (within MaxFailures) and succeed. The result
// is returned to the caller with no error.
//
// This proves the end-to-end resilience path:
//   - real spawn + Initialize + CallTool (happy path unchanged)
//   - subprocess death observed as a down-signal (the down-signal
//     classifier on a REAL pipe-close signal, not just the fake)
//   - Reconnect spawns a FRESH subprocess and the retry loop heals
//     (caller-cancel-safe)
//   - the LLM-facing result is the healed call's output (no error surfaced)
//
// Skipped on short runs because it compiles + spawns a subprocess.
func TestIntegration_KillMidSession_ReconnectAndSucceed(t *testing.T) {
	if testing.Short() {
		t.Skip("integration subprocess test; skipped in -short mode")
	}

	cmd, args := helperCommand(t)

	// MaxFailures=3: the reconnect attempt budget. The helper respawns
	// cleanly, so the first reconnect heals (1 attempt). Timeout is
	// generous because the race detector slows subprocess spawn +
	// Initialize significantly.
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

	// At this point the next transport call will hit a dead pipe. The retry
	// loop MUST observe the down-signal, Reconnect (spawn a fresh helper),
	// and the retried CallTool MUST succeed. The LLM sees the healed
	// call's result with no error.
	var healedRes *mcp.CallToolResult
	var healedErr error
	runWithWatchdog(t, 25*time.Second, func() {
		healedRes, healedErr = client.CallTool(watchdogCtx, mcpHelperToolEchoName,
			map[string]any{"text": "healed"})
	})

	// End-to-end healing: the call healed within the budget. The LLM-facing
	// result is the healed call's output, NOT an error.
	require.NoError(t, healedErr,
		"CallTool after subprocess death MUST heal within MaxFailures and succeed; got: %v", healedErr)
	require.NotNil(t, healedRes, "healed result must be non-nil")
	require.Len(t, healedRes.Content, 1, "healed CallTool must return one content block")
	require.Equal(t, "healed", healedRes.Content[0].(mcp.TextContent).Text,
		"healed CallTool must echo the input from the FRESH subprocess")

	// Connected is true after the heal (the fresh subprocess is live).
	assert.True(t, client.Connected.Load(),
		"Connected must be true after a successful reconnect")
	// The generation advanced by at least 1 (one successful Reconnect).
	assert.Greater(t, client.generation.Load(), int64(0),
		"generation must have advanced past 0 after the heal")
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

// =============================================================================
// Integration scenario 3: wedged tool call -> timeout hard-restart + recovery.
// =============================================================================

// TestIntegration_TimeoutHardRestart_KillAndRespawnThenRecover spawns the
// real helper with the "hang" tool enabled, calls it (the handler never
// responds), and proves the client treats a per-attempt timeout with a live
// caller as a hard-restart trigger: each timed-out attempt synchronously
// kills and respawns the wedged subprocess, the budget error is the
// plain-language timeout message (naming the restarts, keeping
// DeadlineExceeded reachable via Unwrap), and the follow-up call succeeds
// on the FRESH process with no further restarts.
//
// Skipped on short runs because it spawns subprocesses.
func TestIntegration_TimeoutHardRestart_KillAndRespawnThenRecover(t *testing.T) {
	if testing.Short() {
		t.Skip("integration subprocess test; skipped in -short mode")
	}

	cmd, args := helperCommand(t)

	// Timeout 5s bounds both each attempt and the respawn (Reconnect bounds
	// the connect by GetTimeout internally); generous because -race slows
	// subprocess spawn + Initialize. MaxFailures=2: two hang attempts, each
	// followed by a synchronous hard restart.
	cfg := &MCPServerConfig{
		Command:     cmd,
		Args:        args,
		Timeout:     5 * time.Second,
		MaxFailures: 2,
	}
	pidFile := filepath.Join(t.TempDir(), "helper.pid")
	cfg.Env = map[string]string{
		"MCP_HELPER_PROCESS":   "1",
		"MCP_HELPER_PID_FILE":  pidFile,
		"MCP_HELPER_HANG_TOOL": "1",
	}

	client, err := NewMCPClient("timeout-restart", cfg)
	require.NoError(t, err)

	// 60s caller deadline: far beyond the 2x5s attempts, so the caller
	// stays live (ctx.Err() == nil) and each attempt timeout fires the
	// hard-restart branch instead of the caller-deadline early return.
	callerCtx, callerCancel := context.WithTimeout(t.Context(), 60*time.Second)
	defer callerCancel()

	require.NoError(t, client.Connect(callerCtx),
		"initial Connect must succeed against the real helper subprocess")

	// Happy path first: the helper answers echo.
	echoRes, echoErr := client.CallTool(callerCtx, mcpHelperToolEchoName,
		map[string]any{"text": "before"})
	require.NoError(t, echoErr, "pre-hang echo must succeed")
	require.Equal(t, "before", echoRes.Content[0].(mcp.TextContent).Text,
		"pre-hang echo must return the input")

	// The wedged helper's PID, for the post-restart comparison.
	pidBefore := readHelperPID(t, pidFile)

	// The hang call: both attempts time out, each triggering a synchronous
	// kill + respawn, then the budget surfaces the plain-language timeout
	// error.
	var hangErr error
	runWithWatchdog(t, 30*time.Second, func() {
		_, hangErr = client.CallTool(callerCtx, mcpHelperToolHangName, nil)
	})

	require.Error(t, hangErr, "the hang call must surface the timeout budget error")
	assert.True(t, errors.Is(hangErr, context.DeadlineExceeded),
		"the budget error must keep DeadlineExceeded reachable via Unwrap; got: %v", hangErr)
	hangStr := hangErr.Error()
	assert.Contains(t, hangStr, "timed out",
		"error must state what happened; got: %s", hangStr)
	assert.Contains(t, hangStr, "hard-restarted",
		"error must state that restarts were attempted; got: %s", hangStr)
	for _, forbidden := range []string{"context.DeadlineExceeded", "context.deadline"} {
		assert.NotContains(t, hangStr, forbidden,
			"raw %q MUST NOT leak into the LLM-facing message; got: %s", forbidden, hangStr)
	}

	// Both hard restarts succeeded (the respawn spawn worked), so the
	// client is connected on the FRESH subprocess and generation advanced
	// by exactly 2.
	assert.True(t, client.Connected.Load(),
		"Connected must be true after the restarts (the fresh subprocess is live)")
	assert.Equal(t, int64(2), client.generation.Load(),
		"generation must advance by exactly 2 (one per successful hard restart)")

	// The last respawn overwrote the PID file with a NEW process: the
	// wedged subprocess was really killed and replaced.
	pidAfter := readHelperPID(t, pidFile)
	assert.NotEqual(t, pidBefore, pidAfter,
		"the helper subprocess must have been respawned (PID changed)")

	// Recovery: the follow-up call succeeds on the fresh process with no
	// further restarts (generation still 2).
	var afterRes *mcp.CallToolResult
	var afterErr error
	runWithWatchdog(t, 15*time.Second, func() {
		afterRes, afterErr = client.CallTool(callerCtx, mcpHelperToolEchoName,
			map[string]any{"text": "after"})
	})
	require.NoError(t, afterErr,
		"post-restart echo must succeed on the fresh subprocess; got: %v", afterErr)
	require.Len(t, afterRes.Content, 1, "post-restart echo must return one content block")
	require.Equal(t, "after", afterRes.Content[0].(mcp.TextContent).Text,
		"post-restart echo must return the input from the fresh subprocess")
	assert.Equal(t, int64(2), client.generation.Load(),
		"no further restarts on the recovered connection")
}

// =============================================================================
// Integration scenario 2: missing command -> graceful failure to LLM.
// =============================================================================

// TestIntegration_MissingCommand_GracefulLLMError_FR8 configures a server
// whose Command does not exist and calls CallTool. The MCPClient MUST fail
// gracefully: no panic, the LLM-facing error is plain-language and actionable
// (no raw "exec:" text leak), and Connected ends false.
//
// The retry loop runs to budget (every Reconnect spawn fails), then
// budgetExhaustedError surfaces the plain-language message. The raw spawn
// error stays in the Unwrap chain only.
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

	// CallTool against the missing command. ensureConnected calls the
	// factory, which fails to spawn -> ensureConnected returns an error
	// directly (no retry loop, because the lazy-connect failure does not
	// go through the down-signal classifier).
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
