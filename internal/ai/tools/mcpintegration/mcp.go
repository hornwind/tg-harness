package mcpintegration

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/pkg/logging"
	langchaingomcpadapter "github.com/i2y/langchaingo-mcp-adapter"
	"github.com/mark3labs/mcp-go/mcp"
	"github.com/tmc/langchaingo/tools"
)

// Package logger
var log = logging.GetLogger()

// MCPClient wraps a ClientConn produced by a ConnFactory with lazy
// initialization. This struct provides a simplified interface for connecting
// to MCP servers, listing available tools, and calling tools with proper
// error handling.
//
// The client uses sync.Once for lazy initialization, ensuring that the
// underlying connection is only created when first needed. The ConnFactory
// (defaulted to NewStdioConnFactory in the constructor) owns the transport
// lifecycle (spawn + Start + Initialize); tests inject a fake factory.
type MCPClient struct {
	// Connected indicates whether the client is currently connected (thread-safe)
	// Use .Load() to read, .Store() to write.
	//
	// Invariant: Connected is true ONLY when a live ClientConn is held.
	// Disconnect resets it to false; Connect sets it to true on success. It
	// never stays true after a reconnect-attempted death.
	Connected atomic.Bool

	// Config is the server configuration for this MCP client
	Config *MCPServerConfig

	// factory produces a ready-to-use ClientConn (spawn + Initialize).
	// Defaults to NewStdioConnFactory in NewMCPClient.
	factory ConnFactory

	// client is the live MCP connection (lazy initialized via factory).
	// Typed as the ClientConn interface; the concrete *stdioConn is
	// recovered via type assertion only where the langchaingo adapter
	// needs the raw mark3labs client (see GetTools).
	client ClientConn

	// adapter is the LangChain-compatible MCP adapter (lazy initialized)
	// Created on-demand when GetTools() is called
	adapter *langchaingomcpadapter.MCPAdapter

	// clientOnce ensures the connection is initialized only once per
	// Connect cycle (reset by Disconnect to allow reconnection).
	clientOnce sync.Once

	// adapterOnce ensures the adapter is initialized only once per
	// Connect cycle (reset by Disconnect to allow reconnection).
	adapterOnce sync.Once

	// Name is the unique identifier for this MCP server
	Name string

	// initError stores any error that occurred during the CURRENT connect
	// cycle (the most recent run of connectLocked's clientOnce.Do body).
	// It is cleared by Disconnect, which is the unconditional reset seam
	// for cycle state. Without that clear, a failed Reconnect (which sets
	// initError but leaves Connected false) would poison every subsequent
	// Reconnect: Disconnect short-circuits on Connected==false and would
	// skip the reset, leaving the stale initError to block healing.
	initError error

	// mu guards the held-ClientConn swap and serializes Reconnect.
	// It is held for the WHOLE Disconnect+Connect sequence inside
	// Reconnect. It does NOT guard individual transport calls
	// (CallTool/ListTools) — the retry loop fetches the ClientConn pointer
	// once under mu and then releases it before calling the transport.
	//
	// Locking contract: Connect and Disconnect MUST NOT acquire mu. They
	// rely on clientOnce/adapterOnce for their own safety. Reconnect
	// acquires mu and calls the shared connectLocked helper (which also
	// does not acquire mu). This avoids a self-deadlock where Reconnect
	// (holding mu) calls Connect/Disconnect (which would block on mu).
	mu sync.Mutex

	// generation counts successful reconnects. Callers that observe a
	// death at generation G later call Reconnect(ctx, G); if generation
	// has already advanced past G, the respawn is skipped (another caller
	// already healed it). Incremented ONLY on a successful connect inside
	// Reconnect.
	generation atomic.Int64

	// shutdown gates respawn after teardown. When true, Reconnect aborts
	// without respawning, so a teardown cannot observe a leaked child.
	// Set by registry.Shutdown/CloseAll/Remove BEFORE calling Disconnect.
	shutdown atomic.Bool
}

// NewMCPClient creates a new MCP client with the given name and configuration.
// The client is not connected until Connect() is called or the first
// operation that requires a connection is performed. The real
// NewStdioConnFactory is used by default so production behavior is
// unchanged; tests inject a fake factory by setting the field directly.
func NewMCPClient(name string, config *MCPServerConfig) (*MCPClient, error) {
	if name == "" {
		return nil, fmt.Errorf("name cannot be empty")
	}
	if config == nil {
		return nil, fmt.Errorf("config cannot be nil")
	}

	if err := config.Validate(); err != nil {
		return nil, fmt.Errorf("invalid config: %w", err)
	}

	return &MCPClient{
		Name:    name,
		Config:  config,
		factory: NewStdioConnFactory(),
		// Connected is zero-value (false) by default for atomic.Bool
	}, nil
}

// Connect establishes a connection to the MCP server by invoking the
// ConnFactory, which performs spawn + Start + Initialize and returns a
// ready-to-use ClientConn. The connection is established lazily on first
// use if Connect() is not called explicitly.
//
// This method uses sync.Once to ensure initialization happens only once per
// Connect cycle (the Once is reset by Disconnect); the cached initError is
// returned on subsequent calls within the same cycle.
//
// Connect does NOT acquire c.mu. See the mu field doc for the locking
// contract. Reconnect (which holds mu) calls connectLocked directly to avoid
// a self-deadlock.
func (c *MCPClient) Connect(ctx context.Context) error {
	return c.connectLocked(ctx)
}

// connectLocked is the shared connect body used by Connect (standalone) and
// Reconnect (already holding c.mu). The caller MUST NOT rely on this method
// acquiring c.mu; it does not. It only touches clientOnce / adapterOnce /
// Connected, which are safe regardless of whether mu is held.
//
// Behavior is identical to the legacy Connect body: clientOnce.Do
// performs the factory call exactly once per cycle, caches any error in
// initError, and stores the live ClientConn. Connected is set to true only
// on a successful (nil initError) path.
//
// initError is cleared by Disconnect (the unconditional cycle reset seam),
// not here; see the initError field doc and Disconnect for the rationale.
func (c *MCPClient) connectLocked(ctx context.Context) error {
	c.clientOnce.Do(func() {
		log.WithString("server", c.Name).
			WithString("command", c.Config.Command).
			Info("initializing MCP client via conn factory")

		conn, err := c.factory(ctx, c.Name, c.Config)
		if err != nil {
			c.initError = err
			return
		}
		c.client = conn
	})

	if c.initError != nil {
		// The lazy-connect / Reconnect failure path reaches the LLM via
		// CallTool / ListTools (which do not go through the retry loop's
		// down-signal classifier on a first-connect failure). Translate the
		// raw factory error to a plain-language, actionable message naming
		// the server, WITHOUT embedding raw "exec:" / "fork/exec" / "no such
		// file or directory" text. The raw cause stays in the chain via
		// Unwrap for tests / internal inspection. This mirrors
		// translateNonDownCallError but for the connect-time seam.
		return c.translateConnectError(c.initError)
	}

	if c.Connected.Load() {
		log.WithString("server", c.Name).Debug("already connected to MCP server")
		return nil
	}

	c.Connected.Store(true)
	log.WithString("server", c.Name).Info("connected to MCP server successfully")

	return nil
}

// Disconnect closes the connection to the MCP server and resets the
// per-cycle connect state so the client can be reconnected. The cycle
// reset (clientOnce / adapterOnce / initError) runs UNCONDITIONALLY, even
// when Connected is already false: a failed Reconnect leaves Connected
// false but the Once consumed and initError set, and without an
// unconditional reset here the next Reconnect would observe the stale
// initError and never heal. Only the transport Close
// and the Connected toggle are skipped when there is nothing to close.
func (c *MCPClient) Disconnect() error {
	if c.Connected.Load() {
		log.WithString("server", c.Name).Info("disconnecting from MCP server")

		// Close the ClientConn. The context is unused by the stdio transport
		// today; context.TODO() matches the pre-refactor signature which took
		// no context.
		if c.client != nil {
			if err := c.client.Close(context.TODO()); err != nil {
				log.WithError(err).WithString("server", c.Name).Warn("failed to close MCP client")
			}
		}

		c.Connected.Store(false)
		c.adapter = nil
		log.WithString("server", c.Name).Info("disconnected from MCP server")
	} else {
		log.WithString("server", c.Name).Debug("not connected to MCP server, skipping transport close")
	}

	// Unconditional cycle reset. This is what enables reconnection after
	// Disconnect, including after a failed Reconnect (where Connected is
	// already false but the Once was consumed and initError is set).
	c.adapterOnce = sync.Once{} // Reset for potential reconnection
	c.clientOnce = sync.Once{}  // Reset for potential reconnection
	c.initError = nil           // Clear so a failed cycle does not poison the next Reconnect

	return nil
}

// Reconnect revives a dead MCP client by tearing it down and re-establishing
// a fresh connection via the factory. It implements an 8-step algorithm:
// mu-serialized, deduped by the generation guard, and aborted if shutdown is
// in progress.
//
// callerGen is the generation the caller observed when it decided to
// reconnect (e.g. the generation at which a down-signal was classified). If
// the current generation has already advanced past callerGen, another caller
// healed the client and this call is a no-op (returns nil).
//
// The Disconnect + Connect sequence runs under c.mu. The factory call uses
// a FRESH context bounded by Config.GetTimeout() — NOT the caller's ctx — so
// a caller cancelling its own request cannot abort healing. This satisfies
// the requirement that a per-request cancellation does not stop background
// healing of the shared connection.
//
// On a failed respawn, Connected stays false; on success, generation
// increments and Connected becomes true.
//
// Locking contract: Reconnect acquires c.mu and calls connectLocked (which
// does NOT acquire mu). Disconnect is called while mu is held; Disconnect
// does not acquire mu either. This is deadlock-free.
//
// Disconnect errors are swallowed (Close errors are already logged inside
// Disconnect). They do NOT abort the reconnect, avoiding orphaned children
// and leaked file descriptors.
func (c *MCPClient) Reconnect(ctx context.Context, callerGen int64) error {
	// ctx is intentionally not used for connect; connect uses a fresh
	// context.Background() bounded by GetTimeout() so a caller cancelling
	// its own request cannot abort healing. The ctx parameter is
	// accepted for API symmetry with Connect and for future use (e.g. a
	// caller-bound heal deadline if the design ever changes).
	// Step 1: acquire mu for the whole Disconnect+Connect sequence.
	c.mu.Lock()
	defer c.mu.Unlock()

	// Step 2: shutdown guard. If teardown set the flag, do NOT respawn —
	// return an error so the caller surfaces the abort. No child leak.
	if c.shutdown.Load() {
		return fmt.Errorf(
			"reconnect aborted for MCP server %q: client is shutting down; no respawn performed",
			c.Name,
		)
	}

	// Step 3: dedup guard. If another caller already healed the client
	// past callerGen, skip the respawn entirely. The caller will retry its
	// operation against the now-healed client.
	if c.generation.Load() > callerGen {
		return nil
	}

	// Step 4: Disconnect. Errors are non-fatal: a Close failure must not
	// orphan a child or leak file descriptors. Today Disconnect swallows
	// Close errors internally; the explicit ignore documents intent and
	// keeps the contract stable if Disconnect ever starts propagating them
	// (any Close failure is already surfaced at Warn level inside Disconnect).
	if err := c.Disconnect(); err != nil {
		// Surfaced at Warn level inside Disconnect; nothing more to do here.
		_ = err
	}

	// Step 5: Connect via the factory with a FRESH GetTimeout()-bounded
	// context. Using context.Background() (not the caller's ctx) ensures a
	// caller cancelling its own request does not abort healing of the
	// shared connection.
	connCtx, cancel := context.WithTimeout(context.Background(), c.Config.GetTimeout())
	defer cancel()

	if err := c.connectLocked(connCtx); err != nil {
		// Step 7: failure. Connected stays false (Disconnect already reset
		// it); do NOT advance generation. Surface the error so the retry
		// loop can decide what to do.
		return fmt.Errorf("reconnect failed for MCP server %q: %w", c.Name, err)
	}

	// Step 6: success. Connected is now true (set by connectLocked). Bump
	// generation so any in-flight or stale callers dedup against this heal.
	c.generation.Add(1)
	return nil
}

// clientConnSnapshot returns the current ClientConn and its reconnect
// generation, read under c.mu. Callers release the lock before invoking
// the transport (concurrent calls do not serialize on the transport) and
// pass the returned generation to Reconnect for dedup.
//
// This is the ONLY place the call path reads c.client. Reading the pointer
// without mu closes the TOCTOU window where a concurrent Reconnect swaps
// c.client mid-call (closing the latent reconnect-swap race).
func (c *MCPClient) clientConnSnapshot() (ClientConn, int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.client, c.generation.Load()
}

// translateConnectError builds a plain-language, actionable error for a
// connect-time (lazy-connect or Reconnect) factory failure. It names the
// server, states what happened, and gives recovery guidance WITHOUT embedding
// the raw factory error text ("exec:", "fork/exec", "no such file or
// directory", spawn-handshake noise, etc.). The raw cause is preserved
// solely via Unwrap for tests / internal inspection.
//
// This closes the connect-seam integration gap: the lazy-connect path (which
// returns directly from CallTool/ListTools without entering the retry loop's
// down-signal classifier) must not leak raw Go-internal spawn text to the
// LLM. The retry-loop branches already translate via translateTransportError
// and budgetExhaustedError; this helper covers the connect seam.
//
// A context.DeadlineExceeded cause (connect timeout) is surfaced with the
// timeout phrasing; context.Canceled with the cancellation phrasing;
// everything else falls back to the generic "could not start" message. The
// raw error never appears in the string; it is logged at the connect seam
// and preserved via Unwrap for tests / internal inspection.
func (c *MCPClient) translateConnectError(cause error) error {
	var msg string
	switch {
	case isTimeoutError(cause):
		msg = fmt.Sprintf(
			"failed to connect to MCP server '%s': the connection attempt timed out. "+
				"Check that the server command exists and responds, then retry the request.",
			c.Name,
		)
	case isCancelError(cause):
		msg = fmt.Sprintf(
			"failed to connect to MCP server '%s': the connection attempt was cancelled. "+
				"Retry the request if still needed.",
			c.Name,
		)
	default:
		msg = fmt.Sprintf(
			"failed to connect to MCP server '%s': the server process could not be started. "+
				"Check that the command exists and is executable, then retry the request.",
			c.Name,
		)
	}
	log.WithString("server", c.Name).
		WithError(cause).
		Warn("MCP server connection failed")
	return &translatedConnectError{message: msg, cause: cause}
}

// budgetExhaustedError builds the plain-language error returned when a
// CallTool / ListTools invocation has spent all MaxFailures reconnect
// attempts and the server is still down. The error MUST NOT leak raw
// io.EOF / *os.PathError / "file already closed" / "exec:" / spawn-error
// text: it is built from the classifier's Cause and the server name ONLY.
//
// The timeout branch fires when the budget was spent on per-attempt
// timeouts (each already followed by a synchronous hard restart): its
// message must say the restarts happened but the server stayed
// unresponsive — NOT "could not be restarted" (the fallback wording would
// be wrong: the restarts succeeded, the calls kept timing out).
// FAILED RECONNECTS are excluded even when their chain embeds
// DeadlineExceeded (a respawn whose Initialize timed out): there the
// restarts themselves failed, so the accurate message is the fallback's.
//
// The fallback branch is hit when the budget was exhausted because
// Reconnect KEPT FAILING (lastErr is a reconnect failure, not a
// classified down-signal). Its message is plain-language and
// self-contained (what/why/what-to-do) WITHOUT embedding the raw
// lastErr: the LLM-facing string must not contain Go-internal error text.
// lastErr is still wrapped via ErrConnectionFailed.Err so tests and
// internal code can inspect it via Unwrap.
func (c *MCPClient) budgetExhaustedError(maxFailures int, lastErr error, tool string, includeTool bool) error {
	_, isReconnectFailure := errors.AsType[*translatedConnectError](lastErr)
	if isTimeoutError(lastErr) && !isReconnectFailure {
		var cause string
		if includeTool {
			cause = fmt.Sprintf(
				"call to MCP tool '%s' repeatedly timed out across %d attempt(s); the MCP server process was hard-restarted after each timeout but stayed unresponsive. The server is too slow or wedged for this request; retry later or use a different approach.",
				tool, maxFailures,
			)
		} else {
			cause = fmt.Sprintf(
				"tool listing repeatedly timed out across %d attempt(s); the MCP server process was hard-restarted after each timeout but stayed unresponsive. The server is too slow or wedged for this request; retry later or use a different approach.",
				maxFailures,
			)
		}
		return &ErrConnectionFailed{
			Server: c.Name,
			Cause:  cause,
			Err:    lastErr,
		}
	}
	if classified, ok := classifyDownSignal(lastErr); ok && classified != nil {
		return &ErrConnectionFailed{
			Server: c.Name,
			Cause: fmt.Sprintf(
				"%s; reconnection failed after %d attempt(s) - MCP server appears to be down",
				classified.Cause, maxFailures,
			),
			Err: lastErr,
		}
	}
	return &ErrConnectionFailed{
		Server: c.Name,
		Cause: fmt.Sprintf(
			"MCP server is unavailable: reconnection failed after %d attempt(s); "+
				"the server process could not be restarted. It will be retried on the next call.",
			maxFailures,
		),
		Err: lastErr,
	}
}

// ListTools retrieves the list of available tools from the MCP server.
// This method ensures the client is connected before listing tools.
//
// When the transport returns a down-signal (the stdio child died), or a
// per-attempt timeout fires while the caller is still live, ListTools
// performs up to MaxFailures reconnect attempts WITHIN this single call,
// re-fetching the ClientConn pointer under mu before each retry (closing
// the reconnect-swap TOCTOU race). The timeout-triggered restart is a
// remedy, not a diagnosis: a wedged (not dead) child is killed and
// respawned synchronously so the retried call lands on a fresh process.
// A timeout whose deadline came from the CALLER (its own deadline or
// cancellation fired mid-call), like any other non-down error, returns
// immediately with no reconnect. Exhausting the budget returns a
// plain-language error naming the failure mode: the timeout variant when
// the attempts kept timing out despite the restarts, the classifier's
// Cause when they kept returning down-signals, or the restart-failure
// fallback when the respawns themselves kept failing.
func (c *MCPClient) ListTools(ctx context.Context) ([]mcp.Tool, error) {
	if err := c.ensureConnected(ctx); err != nil {
		return nil, err
	}

	log.WithString("server", c.Name).Debug("listing tools from MCP server")

	// Per-call logger with server + component tags for observability.
	// c.Config.Env (may contain secrets) is NEVER referenced on this
	// logger or any of its derivatives in this method.
	mcpLog := logging.GetLogger().
		WithString("component", "mcp").
		WithString("server", c.Name)

	maxFailures := c.Config.GetMaxFailures()
	var lastErr error
	for attempt := 1; attempt <= maxFailures; attempt++ {
		// Defensive: if the caller gave up, bail BEFORE reconnecting so a
		// cancelled caller does not trigger a reconnect storm.
		if err := ctx.Err(); err != nil {
			// Translate caller cancellation to a plain-language,
			// actionable message. Raw context.Canceled text never leaks.
			return nil, translateTransportError(c.Name, "", false, err)
		}

		// Close the reconnect-swap race: fetch the pointer + generation UNDER mu.
		// mu is released here; all logging below happens OUTSIDE any
		// mu-held section (logging under mu can deadlock / slow the hot
		// path). The snapshot helper acquires+releases mu itself.
		conn, gen := c.clientConnSnapshot()

		// FRESH per-attempt deadline; no lock held during transport.
		callCtx, cancel := c.withCallDeadline(ctx)
		tools, err := conn.ListTools(callCtx)
		cancel()
		if err == nil {
			log.WithString("server", c.Name).
				WithInt("tool_count", len(tools)).
				Info("retrieved tools from MCP server")
			return tools, nil
		}
		lastErr = err

		// Per-attempt timeout with a LIVE caller: the child may be wedged,
		// not dead (the classifier correctly reports no down-signal). Treat
		// the timeout like a down-signal anyway: hard-restart the server
		// process synchronously and retry in-band. ctx.Err() == nil
		// distinguishes the per-attempt deadline from a caller whose own
		// deadline/cancellation fired mid-call — that case falls through to
		// the immediate return below (no restart churn for a caller that is
		// already gone).
		if isTimeoutError(err) && ctx.Err() == nil {
			mcpLog.WithError(err).Warn(
				"MCP ListTools call timed out; hard-restarting MCP server and retrying")
			if rcErr := c.Reconnect(context.Background(), gen); rcErr != nil {
				mcpLog.WithInt("attempt", attempt).WithError(rcErr).Error(
					"MCP hard restart after timeout failed")
				lastErr = rcErr
				continue
			}
			mcpLog.WithInt("attempt", attempt).Warn(
				"MCP hard restart after timeout succeeded; retrying")
			continue
		}

		classified, isDown := classifyDownSignal(err)
		if !isDown {
			// Non-down error (timeout, cancellation, etc.) -> no reconnect.
			// Translate to a plain-language, actionable message. Raw
			// context.DeadlineExceeded / transport error text never leaks.
			return nil, translateTransportError(c.Name, "", false, err)
		}
		if classified != nil {
			classified.Server = c.Name
		}

		// Down-signal detected. classifyDownSignal is pure (no side effects);
		// the Warn happens here in the retry loop where mu is NOT held.
		mcpLog.WithError(err).Warn("MCP transport down-signal detected; initiating reconnect")

		// Down-signal: reconnect with a FRESH context (Reconnect bounds the
		// connect internally by GetTimeout; passing the caller's ctx would
		// let a caller cancelling its own request abort healing of the
		// shared connection).
		if rcErr := c.Reconnect(context.Background(), gen); rcErr != nil {
			// Reconnect failed (shutdown, spawn failure, etc.). Loop and
			// retry up to MaxFailures.
			mcpLog.WithInt("attempt", attempt).WithError(rcErr).Error("MCP reconnect attempt failed")
			lastErr = rcErr
			continue
		}
		// Reconnect succeeded OR was deduped-skipped (another caller healed).
		// A respawn is an unexpected event worth flagging even on success;
		// loop top re-fetches the fresh pointer + generation and retries.
		mcpLog.WithInt("attempt", attempt).Warn("MCP reconnect succeeded")
	}

	// Budget exhausted: translate to plain-language; never leak raw err.
	// The returned message is the actionable *ErrConnectionFailed string;
	// no bare %w wrap that could surface raw text.
	mcpLog.WithInt("attempts", maxFailures).Error("MCP reconnect budget exhausted; propagating error to caller")
	return nil, c.budgetExhaustedError(maxFailures, lastErr, "", false)
}

// CallTool invokes a tool on the MCP server with the given arguments.
// This method ensures the client is connected before calling the tool.
//
// The arguments map should contain the tool parameters as specified by the
// tool's input schema. The response contains the tool's output.
//
// When the transport returns a down-signal (the stdio child died), or a
// per-attempt timeout fires while the caller is still live, CallTool
// performs up to MaxFailures reconnect attempts WITHIN this single call,
// re-fetching the ClientConn pointer under mu before each retry (closing
// the reconnect-swap TOCTOU race). The timeout-triggered restart is a
// remedy, not a diagnosis: a wedged (not dead) child is killed and
// respawned synchronously so the retried call lands on a fresh process.
// That retry is not exactly-once: MCP carries no idempotency signal, so a
// tool that already performed its side effect and hung on the response
// may perform it again on the fresh process. Self-healing is deliberately
// preferred over exactly-once semantics here, matching the pre-existing
// down-signal retry path.
//
// **Important**: Non-idempotent tools (filesystem writes, git commits, API
// calls with side effects) are silently retried without any exactly-once
// guarantee. If a tool performs a side effect and then times out or the
// child dies, the retry may perform that side effect again. This is a
// deliberate trade-off: self-healing of the shared MCP connection takes
// priority over exact-once semantics. Tool authors and callers should be
// aware of this behavior and design idempotent tools where possible, or
// accept the risk of duplicate side effects on retries.
//
// A timeout whose deadline came from the CALLER (its own deadline or
// cancellation fired mid-call), like any other non-down error, returns
// immediately with no reconnect. Exhausting the budget returns a
// plain-language error naming the failure mode: the timeout variant when
// the attempts kept timing out despite the restarts, the classifier's
// Cause when they kept returning down-signals, or the restart-failure
// fallback when the respawns themselves kept failing.
func (c *MCPClient) CallTool(ctx context.Context, toolName string, arguments map[string]any) (*mcp.CallToolResult, error) {
	if err := c.ensureConnected(ctx); err != nil {
		return nil, err
	}

	if toolName == "" {
		return nil, fmt.Errorf("tool name cannot be empty")
	}

	log.WithString("server", c.Name).
		WithString("tool", toolName).
		Debug("calling tool on MCP server")

	// Basic validation: ensure arguments is not nil
	if arguments == nil {
		arguments = make(map[string]any)
	}

	// Per-call logger with server + component tags for observability.
	// c.Config.Env (may contain secrets) is NEVER referenced on this
	// logger or any of its derivatives in this method.
	mcpLog := logging.GetLogger().
		WithString("component", "mcp").
		WithString("server", c.Name)

	maxFailures := c.Config.GetMaxFailures()
	var lastErr error
	for attempt := 1; attempt <= maxFailures; attempt++ {
		// Defensive: if the caller gave up, bail BEFORE reconnecting so a
		// cancelled caller does not trigger a reconnect storm.
		if err := ctx.Err(); err != nil {
			// Translate caller cancellation to a plain-language,
			// actionable message. Raw context.Canceled text never leaks.
			return nil, translateTransportError(c.Name, toolName, true, err)
		}

		// Close the reconnect-swap race: fetch the pointer + generation UNDER mu.
		// mu is released here; all logging below happens OUTSIDE any
		// mu-held section (logging under mu can deadlock / slow the hot
		// path). The snapshot helper acquires+releases mu itself.
		conn, gen := c.clientConnSnapshot()

		// FRESH per-attempt deadline; no lock held during transport.
		callCtx, cancel := c.withCallDeadline(ctx)
		result, err := conn.CallTool(callCtx, toolName, arguments)
		cancel()
		if err == nil {
			log.WithString("server", c.Name).
				WithString("tool", toolName).
				Debug("tool call completed successfully")
			return result, nil
		}
		lastErr = err

		// Per-attempt timeout with a LIVE caller: the child may be wedged,
		// not dead (the classifier correctly reports no down-signal). Treat
		// the timeout like a down-signal anyway: hard-restart the server
		// process synchronously and retry in-band. ctx.Err() == nil
		// distinguishes the per-attempt deadline from a caller whose own
		// deadline/cancellation fired mid-call — that case falls through to
		// the immediate return below (no restart churn for a caller that is
		// already gone).
		if isTimeoutError(err) && ctx.Err() == nil {
			mcpLog.WithError(err).WithString("tool", toolName).Warn(
				"MCP tool call timed out; hard-restarting MCP server and retrying")
			if rcErr := c.Reconnect(context.Background(), gen); rcErr != nil {
				mcpLog.WithInt("attempt", attempt).WithError(rcErr).Error(
					"MCP hard restart after timeout failed")
				lastErr = rcErr
				continue
			}
			mcpLog.WithInt("attempt", attempt).Warn(
				"MCP hard restart after timeout succeeded; retrying")
			continue
		}

		classified, isDown := classifyDownSignal(err)
		if !isDown {
			// Non-down error (timeout, cancellation, etc.) -> no reconnect.
			// Translate to a plain-language, actionable message. Raw
			// context.DeadlineExceeded / transport error text never leaks.
			return nil, translateTransportError(c.Name, toolName, true, err)
		}
		if classified != nil {
			classified.Server = c.Name
		}

		// Down-signal detected. classifyDownSignal is pure (no side effects);
		// the Warn happens here in the retry loop where mu is NOT held.
		mcpLog.WithError(err).Warn("MCP transport down-signal detected; initiating reconnect")

		// Down-signal: reconnect with a FRESH context (Reconnect bounds the
		// connect internally by GetTimeout; passing the caller's ctx would
		// let a caller cancelling its own request abort healing of the
		// shared connection).
		if rcErr := c.Reconnect(context.Background(), gen); rcErr != nil {
			// Reconnect failed (shutdown, spawn failure, etc.). Loop and
			// retry up to MaxFailures.
			mcpLog.WithInt("attempt", attempt).WithError(rcErr).Error("MCP reconnect attempt failed")
			lastErr = rcErr
			continue
		}
		// Reconnect succeeded OR was deduped-skipped (another caller healed).
		// A respawn is an unexpected event worth flagging even on success;
		// loop top re-fetches the fresh pointer + generation and retries.
		mcpLog.WithInt("attempt", attempt).Warn("MCP reconnect succeeded")
	}

	// Budget exhausted: translate to plain-language; never leak raw err.
	// The returned message is the actionable *ErrConnectionFailed string;
	// no bare %w wrap that could surface raw text.
	mcpLog.WithInt("attempts", maxFailures).Error("MCP reconnect budget exhausted; propagating error to caller")
	return nil, c.budgetExhaustedError(maxFailures, lastErr, toolName, true)
}

// ensureConnected ensures the client is connected before performing operations.
// This method uses lazy initialization to connect on first use.
//
// The lazy connect is serialized against Reconnect via c.mu. Without this,
// a concurrent Reconnect's Disconnect (which resets clientOnce / initError)
// races with connectLocked's read of those fields. Connect / connectLocked
// themselves do NOT acquire mu (Reconnect calls them while holding mu);
// ensureConnected is the call-path seam that acquires mu so the lazy
// first-connect is mutually exclusive with any reconnect.
//
// mu is held for the duration of the factory call (spawn + Initialize),
// which can block up to GetTimeout(). This is acceptable: a first connect
// is a one-time event, and you cannot call tools before you are connected.
// Concurrent transport calls (CallTool/ListTools on the live ClientConn)
// are NOT serialized — mu is released before the retry loop invokes the
// transport.
func (c *MCPClient) ensureConnected(ctx context.Context) error {
	if c.Connected.Load() {
		return nil
	}

	// Lazy initialization - connect on first use. Acquire mu to serialize
	// against any concurrent Reconnect (which resets cycle state under mu).
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.connectLocked(ctx)
}

// withCallDeadline returns a child context whose deadline is the configured
// per-call timeout (Config.GetTimeout), capped by the caller's existing
// deadline if that is sooner. The returned cancel MUST be deferred by the
// caller. A timeout surfaced through this context is returned as-is by the
// transport; the timeout-triggered hard restart and the classifier handling
// live in the retry loop (which distinguishes the two deadline sources via
// ctx.Err(): nil means the per-attempt deadline fired, non-nil means the
// caller's own deadline did).
//
// A zero-value or negative configured timeout yields no deadline (the caller's
// context is returned unchanged), preserving historical behavior for callers
// that have not opted into a per-call timeout.
func (c *MCPClient) withCallDeadline(ctx context.Context) (context.Context, context.CancelFunc) {
	cfgTimeout := c.Config.GetTimeout()
	if cfgTimeout <= 0 {
		return context.WithCancel(ctx)
	}

	// If the caller already has a tighter deadline, keep it (do not extend).
	if parentDL, ok := ctx.Deadline(); ok {
		remaining := time.Until(parentDL)
		if remaining <= cfgTimeout {
			return context.WithCancel(ctx)
		}
	}

	return context.WithTimeout(ctx, cfgTimeout)
}

// GetTools returns the list of available tools from the MCP server with timeout.
// This method lazily initializes the LangChain-compatible adapter on first call
// and caches it for subsequent calls.
//
// The adapter is created on-demand when GetTools() is called and is transparent
// to callers. Each call to GetTools() uses a fresh timeout based on the provided
// context and the configured server timeout.
//
// c.client is read ONLY via clientConnSnapshot() (under c.mu) so a concurrent
// Reconnect cannot swap the pointer mid-call (same TOCTOU class
// CallTool/ListTools already closed; this method was the last unguarded
// read site).
func (c *MCPClient) GetTools(ctx context.Context) ([]tools.Tool, error) {
	// Step 1: Ensure client is connected first
	if err := c.ensureConnected(ctx); err != nil {
		return nil, fmt.Errorf("failed to connect to MCP server: %w", err)
	}

	// Step 2: Verify client is not nil after connection. Read the pointer
	// via the snapshot accessor (under mu) so a concurrent Reconnect's
	// connectLocked WRITE of c.client cannot race this read.
	conn, _ := c.clientConnSnapshot()
	if conn == nil {
		return nil, fmt.Errorf("MCP client is nil after connection")
	}

	// Step 3: Lazy-initialize the adapter using sync.Once.
	//
	// The langchaingo MCP adapter (langchaingomcpadapter.New) requires the
	// raw mark3labs *client.Client because it calls Initialize / ListTools
	// / CallTool with mark3labs-specific request types internally. Our
	// ClientConn interface intentionally exposes a simpler signature
	// (toolName + arguments map), so we recover the underlying *stdioConn
	// (which holds the raw client) via a type assertion. The real factory
	// always returns *stdioConn; this assertion only fails if a future
	// fake factory is injected that does not wrap a real subprocess client.
	// The snapshot was taken under mu above; a nil interface asserts to
	// (*stdioConn)(nil) with ok=false, which is covered by the same error
	// path as a non-*stdioConn concrete type.
	var adapterError error
	c.adapterOnce.Do(func() {
		log.WithString("server", c.Name).Debug("creating MCP LangChain adapter")
		stdio, ok := conn.(*stdioConn)
		if !ok {
			adapterError = fmt.Errorf("failed to create MCP adapter: underlying ClientConn is not a *stdioConn")
			log.WithString("server", c.Name).Error("MCP adapter requires a *stdioConn ClientConn")
			return
		}
		c.adapter, adapterError = langchaingomcpadapter.New(stdio.client)
		if adapterError != nil {
			log.WithError(adapterError).WithString("server", c.Name).Error("failed to create MCP adapter")
			adapterError = fmt.Errorf("failed to create MCP adapter: %w", adapterError)
		}
	})

	if adapterError != nil {
		return nil, adapterError
	}

	if c.adapter == nil {
		return nil, fmt.Errorf("MCP adapter is nil after initialization")
	}

	// Step 3: Call adapter.Tools() directly
	toolList, err := c.adapter.Tools()
	if err != nil {
		return nil, fmt.Errorf("failed to retrieve tools from MCP adapter: %w", err)
	}

	log.WithString("server", c.Name).
		WithInt("tool_count", len(toolList)).
		Debug("retrieved tools from MCP server")

	return toolList, nil
}
