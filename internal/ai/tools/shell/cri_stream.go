package shell

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptrace"
	"net/url"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/go-logr/logr"
	remotecommandapi "k8s.io/apimachinery/pkg/util/remotecommand"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/remotecommand"
	transportspdy "k8s.io/client-go/transport/spdy"
	"k8s.io/klog/v2"
	streamhttp "k8s.io/streaming/pkg/httpstream"
	streamspdy "k8s.io/streaming/pkg/httpstream/spdy"
)

const (
	criRoundTripCancellationWait = 250 * time.Millisecond

	criUnsupportedProtocolMessage = "CRI exec launch failed: the streaming listener returned a 101 upgrade with an unsupported stream protocol version; supported versions are V5-V1; the command was not confirmed started and was not replayed; check CRI adapter streaming protocol support, then retry"
	criUnsupportedProtocolReason  = "the streaming listener returned a 101 upgrade with an unsupported stream protocol version"
	criUnknownOutcomeWarning      = "the command may have run or may still be running in the shared container and the outcome is unknown; the command was not replayed; inspect the shared workload before deciding whether to retry because retrying may run the command again"
)

var (
	errCRIStreamEstablishTimeout          = errors.New("CRI stream establishment timed out")
	errCRIExecNegotiationEstablishTimeout = errors.New("CRI exec negotiation establishment deadline exceeded")
	errCRIUnsupportedStreamProtocol       = errors.New(criUnsupportedProtocolMessage)
)

type criTransportReason string

const (
	criTransportReasonUnknown             criTransportReason = ""
	criTransportReasonConnectionRefused   criTransportReason = "connection-refused"
	criTransportReasonRedirectRejected    criTransportReason = "redirect-rejected"
	criTransportReasonUpgradeRejected     criTransportReason = "upgrade-rejected"
	criTransportReasonFallbackFailed      criTransportReason = "fallback-failed"
	criTransportReasonTimeout             criTransportReason = "timeout"
	criTransportReasonConnectionReset     criTransportReason = "connection-reset"
	criTransportReasonEOF                 criTransportReason = "eof"
	criTransportReasonProtocolOrDecode    criTransportReason = "protocol-or-decode"
	criTransportReasonUnsupportedProtocol criTransportReason = "unsupported-protocol"
	criTransportReasonExecutableNotFound  criTransportReason = "executable-not-found"
)

func newCRIUnsupportedStreamProtocolError() error {
	return &criSanitizedError{
		message: criUnsupportedProtocolMessage,
		cause:   errCRIUnsupportedStreamProtocol,
		reason:  criTransportReasonUnsupportedProtocol,
	}
}

func criIsUnsupportedStreamProtocolError(err error) bool {
	return errors.Is(err, errCRIUnsupportedStreamProtocol)
}

type execSession struct {
	target   *url.URL
	rawURL   string
	redactor *sensitiveRedactor
	openedAt time.Time
}

// StreamOutcome reports whether the stream upgraded and produced output, along
// with a sanitized failure. Err is nil for runtime-reported normal completion.
type StreamOutcome struct {
	Err         error
	Established bool
	Observed101 bool
	AnyOutput   bool
}

// CommandStarted reports whether the command may have started: a switched-
// protocol upgrade response or any output is enough even if establishment
// timed out before the stream was marked established.
func (o StreamOutcome) CommandStarted() bool {
	return criCommandStarted(o.Established, o.Observed101, o.AnyOutput)
}

func criCommandStarted(established, observed101, anyOutput bool) bool {
	return established || observed101 || anyOutput
}

func openExecSession(ctx context.Context, client criClient, containerID string, argv []string) (*execSession, error) {
	if ctxErr := ctx.Err(); ctxErr != nil {
		return nil, newCRIExecNegotiationError(ctxErr, true)
	}
	if client == nil {
		return nil, errors.New(
			"CRI exec launch negotiation failed: the CRI client is not available; initialize the shell CRI runtime connection and retry",
		)
	}

	openedAt := time.Now()
	execCtx, cancelExec := context.WithDeadline(ctx, openedAt.Add(criStreamEstablishTimeout))
	rawURL, err := client.Exec(execCtx, containerID, argv)
	execErr := execCtx.Err()
	cancelExec()
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, newCRIExecNegotiationError(ctxErr, true)
		}
		if errors.Is(execErr, context.DeadlineExceeded) || errors.Is(err, context.DeadlineExceeded) {
			return nil, newCRIExecNegotiationDeadlineError(err)
		}
		return nil, newCRIExecNegotiationError(err, false)
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return nil, newCRIExecNegotiationError(ctxErr, true)
	}

	parsed, err := parseExecURL(rawURL)
	if err != nil {
		return nil, err
	}
	return &execSession{
		target:   parsed,
		rawURL:   rawURL,
		redactor: newExecURLRedactor(rawURL, parsed),
		openedAt: openedAt,
	}, nil
}

func newCRIExecNegotiationError(err error, canceled bool) error {
	if canceled {
		message := fmt.Sprintf(
			"CRI exec launch was canceled before the command stream was negotiated: %s; the command was not confirmed started and was not replayed",
			err.Error(),
		)
		return sanitizedCauseErrorWithReason(message, err, nil, err, criTransportReasonUnknown)
	}
	cause := unwrapURLErrors(err)
	redactor := newSensitiveRedactor()
	detail := redactor.Redact(cause.Error())
	if detail == "" {
		detail = "the runtime returned an unknown error"
	}
	reason := criClassifyTransportReason(cause)
	if errors.Is(cause, context.Canceled) || errors.Is(cause, context.DeadlineExceeded) {
		if errors.Is(cause, context.DeadlineExceeded) {
			reason = criTransportReasonTimeout
		}
		message := fmt.Sprintf(
			"CRI exec launch negotiation was canceled or exceeded its deadline: %s; the command was not confirmed started and was not replayed; retry when the caller context is active",
			detail,
		)
		return sanitizedCauseErrorWithReason(message, cause, redactor, err, reason)
	}
	message := fmt.Sprintf(
		"CRI exec launch negotiation failed: %s; the command was not confirmed started and was not replayed; verify the container is running, the CRI runtime is reachable through shell.cri.runtimeEndpoint, and the runtime streaming endpoint is available, then retry",
		detail,
	)
	return sanitizedCauseErrorWithReason(message, cause, redactor, err, reason)
}

func newCRIExecNegotiationDeadlineError(err error) error {
	cause := unwrapURLErrors(err)
	redactor := newSensitiveRedactor()
	detail := redactor.Redact(cause.Error())
	if detail == "" {
		detail = "the runtime returned an unknown error"
	}
	message := fmt.Sprintf(
		"CRI exec launch negotiation exceeded the 15-second establishment deadline: %s; the command was not confirmed started and was not replayed; verify the CRI runtime is responsive, the workload container is running, and the streaming listener is reachable, then retry",
		detail,
	)
	original := errors.Join(err, errCRIExecNegotiationEstablishTimeout)
	return sanitizedCauseErrorWithReason(
		message,
		context.DeadlineExceeded,
		redactor,
		original,
		criTransportReasonTimeout,
	)
}

func parseExecURL(rawURL string) (*url.URL, error) {
	if rawURL == "" {
		return nil, execURLPolicyError("the destination URL is empty")
	}
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return nil, execURLPolicyError("the destination URL is malformed or has an invalid port")
	}
	if parsed.Scheme != "http" {
		return nil, execURLPolicyError("the destination URL scheme must be http")
	}
	if parsed.User != nil {
		return nil, execURLPolicyError("the destination URL must not contain userinfo or credentials")
	}
	host := parsed.Hostname()
	if host == "" {
		return nil, execURLPolicyError("the destination URL must include a loopback host and an explicit port")
	}
	if !strings.EqualFold(host, "localhost") {
		ip := net.ParseIP(host)
		if ip == nil || !ip.IsLoopback() {
			return nil, execURLPolicyError(
				"the destination host must be a loopback IP literal (127.0.0.0/8 or ::1) or localhost",
			)
		}
	}
	port := parsed.Port()
	if !isValidExecURLPort(port) {
		return nil, execURLPolicyError("the destination URL must include an explicit numeric port between 1 and 65535")
	}
	if parsed.Path == "" || !strings.HasPrefix(parsed.Path, "/") {
		return nil, execURLPolicyError("the destination URL must include a non-empty path")
	}
	return parsed, nil
}

func isValidExecURLPort(port string) bool {
	if port == "" {
		return false
	}
	for i := range len(port) {
		if port[i] < '0' || port[i] > '9' {
			return false
		}
	}
	value, err := strconv.Atoi(port)
	return err == nil && value >= 1 && value <= 65535
}

func execURLPolicyError(reason string) error {
	return fmt.Errorf(
		"CRI exec session URL rejected before dialing: %s; configure the CRI adapter streaming listener to bind a loopback address reachable from the bot (for cri-dockerd use --streaming-bind-addr=127.0.0.1), then retry",
		reason,
	)
}

func (s *execSession) prepareStreamContext(ctx context.Context) (context.Context, context.CancelFunc, *criStreamState) {
	return s.prepareStreamContextWithDelay(ctx, criStreamEstablishDelay(s.openedAt, time.Now()))
}

func (s *execSession) prepareStreamContextWithDelay(ctx context.Context, delay time.Duration) (context.Context, context.CancelFunc, *criStreamState) {
	// Only contextual klog logging is redirected to a discard logger for this
	// stream. Package-global klog calls remain at the process default and are
	// not routed here; this code does not raise klog verbosity.
	logCtx := klog.NewContext(ctx, logr.Discard())
	streamCtx, cancel := context.WithCancel(logCtx)
	state := newCRIStreamState(cancel)
	state.startEstablishmentTimer(delay)
	return streamCtx, cancel, state
}

func criStreamEstablishDelay(openedAt, now time.Time) time.Duration {
	if openedAt.IsZero() {
		return criStreamEstablishTimeout
	}
	remaining := criStreamEstablishTimeout - now.Sub(openedAt)
	remaining = min(remaining, criStreamEstablishTimeout)
	return max(remaining, time.Duration(0))
}

func criStreamEstablishTimeoutError() error {
	message := fmt.Sprintf(
		"CRI exec launch failed before the command stream was established: no switched-protocol upgrade was observed within %s; the command was not confirmed started and was not replayed; ensure the CRI adapter streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
		criStreamEstablishTimeout,
	)
	return &criSanitizedError{
		message: message,
		cause:   errCRIStreamEstablishTimeout,
		reason:  criTransportReasonTimeout,
	}
}

func criExecSessionNotInitializedError() error {
	return errors.New(
		"CRI exec launch failed: the exec session is not initialized; negotiate a new exec session and retry",
	)
}

type criConnTracker struct {
	mu    sync.Mutex
	conns map[*criCancelableConn]struct{}
}

func (t *criConnTracker) add(conn *criCancelableConn) {
	if t == nil || conn == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.conns == nil {
		t.conns = make(map[*criCancelableConn]struct{})
	}
	t.conns[conn] = struct{}{}
}

func (t *criConnTracker) remove(conn *criCancelableConn) {
	if t == nil || conn == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	delete(t.conns, conn)
}

func (t *criConnTracker) closeAll() {
	if t == nil {
		return
	}
	t.mu.Lock()
	conns := make([]*criCancelableConn, 0, len(t.conns))
	for conn := range t.conns {
		conns = append(conns, conn)
	}
	t.mu.Unlock()
	for _, conn := range conns {
		_ = conn.Close()
	}
}

func criCancelAwareDialContextWithTracker(
	streamCtx context.Context,
	tracker *criConnTracker,
) func(context.Context, string, string) (net.Conn, error) {
	dialer := &net.Dialer{}
	return func(ctx context.Context, network, addr string) (net.Conn, error) {
		if err := streamCtx.Err(); err != nil {
			return nil, err
		}
		conn, err := dialer.DialContext(ctx, network, addr)
		if err != nil {
			return nil, err
		}
		cancelable := &criCancelableConn{Conn: conn, tracker: tracker}
		// SPDY header and rejection-body reads ignore request context cancellation,
		// so cancellation closes the underlying connection to unblock them.
		cancelable.stop = context.AfterFunc(streamCtx, func() {
			_ = cancelable.closeUnderlying()
		})
		if err := streamCtx.Err(); err != nil {
			_ = cancelable.Close()
			return nil, err
		}
		tracker.add(cancelable)
		return cancelable, nil
	}
}

type criCancelableConn struct {
	net.Conn
	stop      func() bool
	tracker   *criConnTracker
	closeOnce sync.Once
	closeErr  error
}

func (c *criCancelableConn) Close() error {
	if c.stop != nil {
		c.stop()
	}
	return c.closeUnderlying()
}

func (c *criCancelableConn) closeUnderlying() error {
	c.closeOnce.Do(func() {
		c.closeErr = c.Conn.Close()
		if c.tracker != nil {
			c.tracker.remove(c)
		}
	})
	return c.closeErr
}

func (s *execSession) Stream(ctx context.Context, stdout, stderr io.Writer) StreamOutcome {
	if s == nil {
		return StreamOutcome{Err: criExecSessionNotInitializedError()}
	}
	delay := criStreamEstablishDelay(s.openedAt, time.Now())
	if delay > 0 && (s.target == nil || s.redactor == nil) {
		return StreamOutcome{Err: criExecSessionNotInitializedError()}
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		message := fmt.Sprintf(
			"CRI exec launch was canceled before the command stream started: %s; the command was not confirmed started and was not replayed",
			ctxErr.Error(),
		)
		return StreamOutcome{Err: sanitizedCauseError(message, ctxErr, nil, nil)}
	}
	if delay <= 0 {
		return StreamOutcome{Err: criStreamEstablishTimeoutError()}
	}
	streamCtx, cancel, state := s.prepareStreamContextWithDelay(ctx, delay)
	defer func() {
		state.finish()
		cancel()
	}()

	executor, err := s.newStreamExecutor(streamCtx, state)
	if err != nil {
		detail := s.redactor.Redact(err.Error())
		if detail == "" {
			detail = "unknown transport setup error"
		}
		message := fmt.Sprintf(
			"CRI exec launch failed while configuring the command stream transport: %s; check the loopback streaming listener configuration and retry",
			detail,
		)
		return StreamOutcome{Err: sanitizedCauseError(message, unwrapURLErrors(err), s.redactor, err)}
	}

	streamErr := executor.StreamWithContext(streamCtx, remotecommand.StreamOptions{
		Stdin:  nil,
		Stdout: wrapCRIOutputWriter(stdout, state),
		Stderr: wrapCRIOutputWriter(stderr, state),
		Tty:    false,
	})
	snapshot := state.snapshot()
	if snapshot.unsupportedProtocol && streamErr != nil {
		streamErr = newCRIUnsupportedStreamProtocolError()
	}
	outcome := StreamOutcome{
		Established: snapshot.established,
		Observed101: snapshot.observed101,
		AnyOutput:   snapshot.anyOutput,
	}
	if streamErr == nil {
		return outcome
	}
	outcome.Err = s.classifyStreamFailure(streamErr, snapshot, ctx)
	return outcome
}

func (s *execSession) newStreamExecutor(streamCtx context.Context, state *criStreamState) (remotecommand.Executor, error) {
	connTracker := &criConnTracker{}
	spdyTransport, err := streamspdy.NewRoundTripperWithConfig(streamspdy.RoundTripperConfig{
		UpgradeTransport: &http.Transport{
			DialContext: criCancelAwareDialContextWithTracker(streamCtx, connTracker),
		},
		PingPeriod: 5 * time.Second,
	})
	if err != nil {
		return nil, err
	}
	primary, err := remotecommand.NewSPDYExecutorRejectRedirects(
		&criTrackingRoundTripper{
			base:                   spdyTransport,
			state:                  state,
			spdyProtocolValidation: true,
			connTracker:            connTracker,
		},
		transportspdy.NewUpgraderForStreaming(spdyTransport),
		http.MethodPost,
		s.target,
	)
	if err != nil {
		return nil, err
	}

	// The client-go WebSocket round tripper performs one WebSocket handshake and
	// does not follow redirects. The wrapped base transport gets a GotConn trace
	// hook on the stream context so cancellation closes the raw WebSocket
	// connection even if the handshake is stalled or a late successful handshake
	// is abandoned by the tracking round tripper.
	wsConfig := &rest.Config{
		WrapTransport: func(base http.RoundTripper) http.RoundTripper {
			return &criTrackingRoundTripper{
				base: &criWebSocketCancelRoundTripper{
					base:      base,
					streamCtx: streamCtx,
				},
				state: state,
			}
		},
	}
	secondary, err := remotecommand.NewWebSocketExecutor(wsConfig, http.MethodGet, s.target.String())
	if err != nil {
		return nil, err
	}

	return remotecommand.NewFallbackExecutor(
		primary,
		secondary,
		criStreamShouldFallback(streamCtx, state, nil),
	)
}

func (s *execSession) classifyStreamFailure(
	streamErr error,
	snapshot criStreamSnapshot,
	parentCtx context.Context,
) error {
	if preserved, ok := s.preserveTypedExitError(streamErr); ok {
		return preserved
	}
	commandStarted := snapshot.commandStarted()
	if criIsUnsupportedStreamProtocolError(streamErr) {
		if !commandStarted {
			return newCRIUnsupportedStreamProtocolError()
		}
		message := fmt.Sprintf(
			"CRI exec stream failed after the command stream was established: %s; %s",
			criUnsupportedProtocolReason,
			criUnknownOutcomeWarning,
		)
		return sanitizedCauseErrorWithReason(
			message,
			streamErr,
			s.redactor,
			streamErr,
			criTransportReasonUnsupportedProtocol,
		)
	}
	if parentErr := parentCtx.Err(); parentErr != nil {
		return s.streamContextFailure(parentErr, commandStarted, streamErr)
	}
	if snapshot.establishTimedOut && !commandStarted {
		return criStreamEstablishTimeoutError()
	}

	unwrapped := unwrapURLErrors(streamErr)
	detail := s.redactor.Redact(unwrapped.Error())
	if detail == "" {
		detail = "unknown stream error"
	}

	if snapshot.observedRedirect && !commandStarted {
		message := fmt.Sprintf(
			"CRI exec launch failed because the streaming listener redirected the upgrade request (%s); redirects are rejected and never followed, the command was not confirmed started and was not replayed; configure the adapter streaming listener to serve the returned loopback destination directly (for cri-dockerd use --streaming-bind-addr=127.0.0.1), then retry",
			detail,
		)
		return sanitizedCauseErrorWithReason(
			message,
			unwrapped,
			s.redactor,
			streamErr,
			criTransportReasonRedirectRejected,
		)
	}
	if commandStarted {
		message := fmt.Sprintf(
			"CRI exec stream failed after the command stream was established: %s; %s",
			detail,
			criUnknownOutcomeWarning,
		)
		reason := criTransportReasonFromError(streamErr)
		if reason == criTransportReasonUnknown {
			reason = criClassifyTransportReason(unwrapped)
		}
		return sanitizedCauseErrorWithReason(message, unwrapped, s.redactor, streamErr, reason)
	}
	if snapshot.fallbackAttempted && snapshot.observedOtherResponse {
		message := fmt.Sprintf(
			"CRI exec launch failed: the streaming listener rejected the SPDY upgrade and the WebSocket fallback also failed: %s; the command was not confirmed started and was not replayed; ensure the CRI adapter streaming listener is reachable on loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1), then retry",
			detail,
		)
		return sanitizedCauseErrorWithReason(
			message,
			unwrapped,
			s.redactor,
			streamErr,
			criTransportReasonFallbackFailed,
		)
	}
	if snapshot.observedOtherResponse {
		message := fmt.Sprintf(
			"CRI exec launch failed: the streaming listener rejected the upgrade request: %s; the WebSocket fallback was not used, and the command was not confirmed started or replayed; ensure the CRI adapter streaming listener is reachable on loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1), then retry",
			detail,
		)
		return sanitizedCauseErrorWithReason(
			message,
			unwrapped,
			s.redactor,
			streamErr,
			criTransportReasonUpgradeRejected,
		)
	}
	return s.transportLaunchFailure(unwrapped, detail, streamErr)
}

func (s *execSession) preserveTypedExitError(err error) (error, bool) {
	exitErr, matched := errors.AsType[exitStatusError](err)
	if !matched {
		return nil, false
	}
	if !s.redactor.Contains(exitErr.Error()) {
		return exitErr, true
	}
	message := fmt.Sprintf(
		"CRI command exited with status %d; the runtime reported a nonzero exit code",
		exitErr.ExitStatus(),
	)
	return &criSanitizedError{message: message, cause: exitErr, original: err}, true
}

func (s *execSession) streamContextFailure(parentErr error, commandStarted bool, original error) error {
	if errors.Is(parentErr, context.DeadlineExceeded) {
		if commandStarted {
			message := "CRI exec stream exceeded the caller deadline after the command stream was established; the bot stopped waiting and the command may still be running in the shared container; the outcome is unknown and the command was not replayed"
			return &criSanitizedError{message: message, cause: parentErr, original: original, reason: criTransportReasonTimeout}
		}
		message := "CRI exec launch failed before the command stream was established: the caller deadline expired before a switched-protocol upgrade was observed; the command was not confirmed started and was not replayed; ensure the CRI adapter streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry"
		return &criSanitizedError{message: message, cause: parentErr, original: original, reason: criTransportReasonTimeout}
	}
	if commandStarted {
		message := "CRI exec stream was canceled by the caller after the command stream was established; the command may still be running in the shared container and its outcome is unknown; the command was not replayed"
		return &criSanitizedError{message: message, cause: parentErr, original: original}
	}
	message := "CRI exec launch was canceled by the caller before the command stream was established; no switched-protocol upgrade was observed, so the command was not confirmed started and was not replayed"
	return &criSanitizedError{message: message, cause: parentErr, original: original}
}

func (s *execSession) transportLaunchFailure(unwrapped error, detail string, original error) error {
	lowerDetail := strings.ToLower(detail)
	var message string
	var reason criTransportReason
	switch {
	case errors.Is(unwrapped, syscall.ECONNREFUSED) || strings.Contains(lowerDetail, "connection refused"):
		reason = criTransportReasonConnectionRefused
		message = fmt.Sprintf(
			"CRI exec launch failed before the command stream was established: connection to the loopback streaming listener was refused (%s); the command was not confirmed started and was not replayed; ensure the CRI adapter streaming listener is running and reachable on loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1), then retry",
			detail,
		)
	case isCRITimeoutError(unwrapped, lowerDetail):
		reason = criTransportReasonTimeout
		message = fmt.Sprintf(
			"CRI exec launch failed before the command stream was established: the streaming connection timed out before an upgrade response was observed (%s); the command was not confirmed started and was not replayed; ensure the CRI adapter streaming listener is reachable on loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1), then retry",
			detail,
		)
	case isCRIConnectionResetOrEOF(unwrapped, lowerDetail):
		reason = criConnectionFailureReason(unwrapped, lowerDetail)
		message = fmt.Sprintf(
			"CRI exec launch failed before the command stream was established: the streaming connection ended before an upgrade response was observed (%s); the command was not confirmed started and was not replayed; ensure the CRI adapter streaming listener is reachable on loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1), then retry",
			detail,
		)
	default:
		reason = criClassifyTransportReason(unwrapped)
		message = fmt.Sprintf(
			"CRI exec launch failed before the command stream was established: the streaming request failed before an upgrade response was observed (%s); the command was not confirmed started and was not replayed; ensure the CRI adapter streaming listener is reachable on loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1), then retry",
			detail,
		)
	}
	return sanitizedCauseErrorWithReason(message, unwrapped, s.redactor, original, reason)
}

func isCRITimeoutError(err error, lowerDetail string) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	if netErr, matched := errors.AsType[net.Error](err); matched && netErr.Timeout() {
		return true
	}
	return strings.Contains(lowerDetail, "timeout") ||
		strings.Contains(lowerDetail, "timed out") ||
		strings.Contains(lowerDetail, "deadline exceeded")
}

func isCRIConnectionResetOrEOF(err error, lowerDetail string) bool {
	if errors.Is(err, io.EOF) ||
		errors.Is(err, io.ErrUnexpectedEOF) ||
		errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.EPIPE) {
		return true
	}
	return strings.Contains(lowerDetail, "eof") ||
		strings.Contains(lowerDetail, "reset by peer") ||
		strings.Contains(lowerDetail, "connection reset") ||
		strings.Contains(lowerDetail, "broken pipe")
}

func criConnectionFailureReason(err error, lowerDetail string) criTransportReason {
	if errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.EPIPE) ||
		strings.Contains(lowerDetail, "reset by peer") ||
		strings.Contains(lowerDetail, "connection reset") ||
		strings.Contains(lowerDetail, "broken pipe") {
		return criTransportReasonConnectionReset
	}
	return criTransportReasonEOF
}

func criClassifyTransportReason(err error) criTransportReason {
	if err == nil {
		return criTransportReasonUnknown
	}
	if criIsUnsupportedStreamProtocolError(err) {
		return criTransportReasonUnsupportedProtocol
	}
	lower := strings.ToLower(err.Error())
	switch {
	case criMissingExecutableError(err, lower):
		return criTransportReasonExecutableNotFound
	case errors.Is(err, syscall.ECONNREFUSED) ||
		strings.Contains(lower, "connection refused") ||
		strings.Contains(lower, "connection to the loopback streaming listener was refused"):
		return criTransportReasonConnectionRefused
	case errors.Is(err, context.DeadlineExceeded) || isCRITimeoutError(err, lower):
		return criTransportReasonTimeout
	case strings.Contains(lower, "redirects are rejected") ||
		strings.Contains(lower, "redirected the upgrade"):
		return criTransportReasonRedirectRejected
	case strings.Contains(lower, "websocket fallback also failed"):
		return criTransportReasonFallbackFailed
	case strings.Contains(lower, "rejected the upgrade request"):
		return criTransportReasonUpgradeRejected
	case errors.Is(err, io.EOF) ||
		errors.Is(err, io.ErrUnexpectedEOF) ||
		strings.Contains(lower, "eof") ||
		strings.Contains(lower, "ended unexpectedly"):
		return criTransportReasonEOF
	case errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.EPIPE) ||
		strings.Contains(lower, "reset by peer") ||
		strings.Contains(lower, "connection reset") ||
		strings.Contains(lower, "broken pipe"):
		return criTransportReasonConnectionReset
	case strings.Contains(lower, "decode") || strings.Contains(lower, "protocol"):
		return criTransportReasonProtocolOrDecode
	default:
		return criTransportReasonUnknown
	}
}

func criMissingExecutableError(err error, lowerDetail string) bool {
	if errors.Is(err, exec.ErrNotFound) {
		return true
	}
	if strings.Contains(lowerDetail, "executable file not found") ||
		strings.Contains(lowerDetail, "not found in $path") {
		return true
	}
	return strings.Contains(lowerDetail, "no such file or directory") &&
		(strings.Contains(lowerDetail, "exec:") ||
			strings.Contains(lowerDetail, "oci runtime") ||
			strings.Contains(lowerDetail, "exec failed"))
}

func criTransportReasonFromError(err error) criTransportReason {
	for err != nil {
		if sanitized, ok := err.(*criSanitizedError); ok {
			if sanitized.reason != criTransportReasonUnknown {
				return sanitized.reason
			}
			if sanitized.cause != nil {
				err = sanitized.cause
				continue
			}
			err = sanitized.original
			continue
		}
		if multi, ok := err.(interface{ Unwrap() []error }); ok {
			for _, child := range multi.Unwrap() {
				if reason := criTransportReasonFromError(child); reason != criTransportReasonUnknown {
					return reason
				}
			}
			return criTransportReasonUnknown
		}
		if single, ok := err.(interface{ Unwrap() error }); ok {
			err = single.Unwrap()
			continue
		}
		break
	}
	return criTransportReasonUnknown
}

func criTransportReasonFor(err error) criTransportReason {
	if reason := criTransportReasonFromError(err); reason != criTransportReasonUnknown {
		return reason
	}
	return criClassifyTransportReason(err)
}

type criStreamState struct {
	mu sync.Mutex

	cancel            context.CancelFunc
	establishTimer    *time.Timer
	establishTimedOut bool
	finished          bool

	observed101           bool
	observedRedirect      bool
	observedOtherResponse bool
	unsupportedProtocol   bool
	established           bool
	fallbackAttempted     bool
	anyOutput             atomic.Bool
}

type criStreamSnapshot struct {
	established           bool
	observed101           bool
	observedRedirect      bool
	observedOtherResponse bool
	unsupportedProtocol   bool
	establishTimedOut     bool
	fallbackAttempted     bool
	anyOutput             bool
}

func newCRIStreamState(cancel context.CancelFunc) *criStreamState {
	return &criStreamState{cancel: cancel}
}

func (st *criStreamState) startEstablishmentTimer(delay time.Duration) {
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.finished {
		return
	}
	if delay < 0 {
		delay = 0
	}
	st.establishTimer = time.AfterFunc(delay, st.onEstablishmentTimeout)
}

func (st *criStreamState) onEstablishmentTimeout() {
	st.mu.Lock()
	if st.finished || st.established {
		st.mu.Unlock()
		return
	}
	st.establishTimedOut = true
	cancel := st.cancel
	st.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (st *criStreamState) finish() {
	st.mu.Lock()
	st.finished = true
	timer := st.establishTimer
	st.mu.Unlock()
	if timer != nil {
		timer.Stop()
	}
}

func (st *criStreamState) observeResponse(statusCode int) {
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.finished {
		return
	}
	switch {
	case statusCode == http.StatusSwitchingProtocols:
		st.observed101 = true
		if !st.establishTimedOut {
			st.established = true
			if st.establishTimer != nil {
				st.establishTimer.Stop()
			}
		}
	case statusCode >= 300 && statusCode < 400:
		st.observedRedirect = true
	default:
		st.observedOtherResponse = true
	}
}

func (st *criStreamState) snapshot() criStreamSnapshot {
	st.mu.Lock()
	defer st.mu.Unlock()
	return criStreamSnapshot{
		established:           st.established,
		observed101:           st.observed101,
		observedRedirect:      st.observedRedirect,
		observedOtherResponse: st.observedOtherResponse,
		unsupportedProtocol:   st.unsupportedProtocol,
		establishTimedOut:     st.establishTimedOut,
		fallbackAttempted:     st.fallbackAttempted,
		anyOutput:             st.anyOutput.Load(),
	}
}

func (s criStreamSnapshot) commandStarted() bool {
	return criCommandStarted(s.established, s.observed101, s.anyOutput)
}

func (st *criStreamState) observeUnsupportedProtocol() {
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.finished {
		return
	}
	st.unsupportedProtocol = true
}

func (st *criStreamState) canFallback() bool {
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.finished ||
		st.establishTimedOut ||
		st.established ||
		st.observed101 ||
		st.observedRedirect ||
		!st.observedOtherResponse ||
		st.fallbackAttempted ||
		st.anyOutput.Load() {
		return false
	}
	st.fallbackAttempted = true
	return true
}

func criStreamShouldFallback(ctx context.Context, state *criStreamState, policyErr error) func(error) bool {
	return func(streamErr error) bool {
		if streamErr == nil || policyErr != nil || ctx.Err() != nil {
			return false
		}
		return state != nil && state.canFallback()
	}
}

type criTrackingRoundTripper struct {
	base                   http.RoundTripper
	state                  *criStreamState
	spdyProtocolValidation bool
	connTracker            *criConnTracker
	cancelWaitHook         func()
}

type criRoundTripResult struct {
	resp *http.Response
	err  error
}

func criSupportedStreamProtocolVersion(version string) bool {
	switch version {
	case "",
		remotecommandapi.StreamProtocolV1Name,
		remotecommandapi.StreamProtocolV2Name,
		remotecommandapi.StreamProtocolV3Name,
		remotecommandapi.StreamProtocolV4Name,
		remotecommandapi.StreamProtocolV5Name:
		return true
	default:
		return false
	}
}

func (rt *criTrackingRoundTripper) observeResponse(resp *http.Response) {
	if resp != nil && rt.state != nil {
		rt.state.observeResponse(resp.StatusCode)
	}
}

func (rt *criTrackingRoundTripper) closeResponse(resp *http.Response) {
	if resp != nil && resp.Body != nil {
		_ = resp.Body.Close()
	}
	if rt.connTracker != nil {
		rt.connTracker.closeAll()
	}
}

func (rt *criTrackingRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	if rt.base == nil {
		return nil, errors.New("CRI stream transport is not configured")
	}
	resultCh := make(chan criRoundTripResult)
	done := make(chan struct{})
	baseDone := make(chan struct{})
	go func() {
		defer close(baseDone)
		resp, err := rt.base.RoundTrip(req)
		rt.observeResponse(resp)
		select {
		case resultCh <- criRoundTripResult{resp: resp, err: err}:
		case <-done:
			rt.closeResponse(resp)
		}
	}()

	select {
	case result := <-resultCh:
		if result.resp != nil {
			if rt.spdyProtocolValidation &&
				result.resp.StatusCode == http.StatusSwitchingProtocols &&
				!criSupportedStreamProtocolVersion(result.resp.Header.Get(streamhttp.HeaderProtocolVersion)) {
				if rt.state != nil {
					rt.state.observeUnsupportedProtocol()
				}
				rt.closeResponse(result.resp)
				return nil, newCRIUnsupportedStreamProtocolError()
			}
			if result.err != nil && result.resp.Body != nil {
				_ = result.resp.Body.Close()
			}
		}
		return result.resp, result.err
	case <-req.Context().Done():
		close(done)
		if rt.cancelWaitHook != nil {
			rt.cancelWaitHook()
		}
		timer := time.NewTimer(criRoundTripCancellationWait)
		select {
		case <-baseDone:
			timer.Stop()
		case <-timer.C:
		}
		return nil, req.Context().Err()
	}
}

type criWebSocketCancelRoundTripper struct {
	base      http.RoundTripper
	streamCtx context.Context
}

func (rt *criWebSocketCancelRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	if rt.base == nil {
		return nil, errors.New("CRI WebSocket stream transport is not configured")
	}
	streamCtx := rt.streamCtx
	if streamCtx == nil {
		streamCtx = req.Context()
	}
	trace := &httptrace.ClientTrace{
		GotConn: func(info httptrace.GotConnInfo) {
			conn := info.Conn
			if conn == nil {
				return
			}
			if streamCtx.Err() != nil {
				_ = conn.Close()
				return
			}
			context.AfterFunc(streamCtx, func() {
				_ = conn.Close()
			})
		},
	}
	tracedCtx := httptrace.WithClientTrace(req.Context(), trace)
	return rt.base.RoundTrip(req.WithContext(tracedCtx))
}

type criOutputWriter struct {
	dst   io.Writer
	state *criStreamState
}

func (w *criOutputWriter) Write(p []byte) (int, error) {
	if len(p) > 0 {
		w.state.anyOutput.Store(true)
	}
	return w.dst.Write(p)
}

func wrapCRIOutputWriter(dst io.Writer, state *criStreamState) io.Writer {
	if dst == nil {
		return nil
	}
	return &criOutputWriter{dst: dst, state: state}
}

type criSanitizedError struct {
	message  string
	cause    error
	original error
	reason   criTransportReason
}

func (e *criSanitizedError) Error() string {
	return e.message
}

func (e *criSanitizedError) Unwrap() error {
	return e.cause
}

func (e *criSanitizedError) Is(target error) bool {
	if e.cause != nil && errors.Is(e.cause, target) {
		return true
	}
	return e.original != nil && errors.Is(e.original, target)
}

func sanitizedCauseError(message string, cause error, redactor *sensitiveRedactor, original error) error {
	return sanitizedCauseErrorWithReason(message, cause, redactor, original, criTransportReasonUnknown)
}

func sanitizedCauseErrorWithReason(
	message string,
	cause error,
	redactor *sensitiveRedactor,
	original error,
	reason criTransportReason,
) error {
	if reason == criTransportReasonUnknown {
		reason = criTransportReasonFromError(cause)
	}
	if reason == criTransportReasonUnknown {
		reason = criTransportReasonFromError(original)
	}
	if cause == nil {
		if original == nil {
			return &criSanitizedError{message: message, reason: reason}
		}
		return &criSanitizedError{message: message, original: original, reason: reason}
	}
	safeCause := cause
	if redactor != nil && redactor.Contains(cause.Error()) {
		safeCause = nil
	}
	return &criSanitizedError{message: message, cause: safeCause, original: original, reason: reason}
}

func unwrapURLErrors(err error) error {
	for {
		urlErr, matched := errors.AsType[*url.Error](err)
		if !matched || urlErr.Err == nil {
			return err
		}
		err = urlErr.Err
	}
}

type sensitiveRedactor struct {
	secrets []string
}

func newSensitiveRedactor(values ...string) *sensitiveRedactor {
	seen := make(map[string]struct{}, len(values))
	secrets := make([]string, 0, len(values))
	for _, value := range values {
		if value == "" || value == "/" {
			continue
		}
		if _, exists := seen[value]; exists {
			continue
		}
		seen[value] = struct{}{}
		secrets = append(secrets, value)
	}
	slices.SortFunc(secrets, func(a, b string) int {
		if len(a) != len(b) {
			return cmp.Compare(len(b), len(a))
		}
		return cmp.Compare(a, b)
	})
	return &sensitiveRedactor{secrets: secrets}
}

func newEndpointRedactor(endpoint string, parsed *url.URL) *sensitiveRedactor {
	values := []string{endpoint}
	if parsed != nil {
		values = append(values, parsed.String(), parsed.Path, parsed.RawPath, parsed.Host)
		if index := strings.LastIndex(parsed.Path, "/"); index >= 0 && index+1 < len(parsed.Path) {
			values = append(values, parsed.Path[index+1:])
		}
	}
	return newSensitiveRedactor(values...)
}

func newExecURLRedactor(rawURL string, parsed *url.URL) *sensitiveRedactor {
	values := []string{rawURL}
	if parsed != nil {
		values = append(
			values,
			parsed.String(),
			parsed.EscapedPath(),
			parsed.Path,
			parsed.RawPath,
			parsed.RawQuery,
			parsed.Fragment,
			parsed.RawFragment,
			parsed.Host,
			parsed.Hostname(),
			parsed.Port(),
		)
		for segment := range strings.SplitSeq(parsed.Path, "/") {
			values = append(values, segment)
		}
		for pair := range strings.SplitSeq(parsed.RawQuery, "&") {
			if pair == "" {
				continue
			}
			key, value, found := strings.Cut(pair, "=")
			values = append(values, key)
			if found {
				values = append(values, value)
				if decoded, err := url.QueryUnescape(value); err == nil {
					values = append(values, decoded)
				}
			}
		}
	}
	return newSensitiveRedactor(values...)
}

func (r *sensitiveRedactor) Redact(text string) string {
	if r != nil {
		for _, secret := range r.secrets {
			text = strings.ReplaceAll(text, secret, "[redacted]")
		}
	}
	return redactURLText(text)
}

func (r *sensitiveRedactor) Contains(text string) bool {
	return r != nil && r.Redact(text) != text
}

var sensitiveURLSchemes = []string{"http://", "https://", "unix://", "ws://", "wss://"}

func redactURLText(text string) string {
	var builder strings.Builder
	cursor := 0
	changed := false
	for {
		index := firstSensitiveURLIndex(text[cursor:])
		if index < 0 {
			break
		}
		index += cursor
		changed = true
		builder.WriteString(text[cursor:index])
		builder.WriteString("[redacted]")
		end := index
		for end < len(text) && !isURLTerminator(text[end]) {
			end++
		}
		cursor = end
	}
	if !changed {
		return text
	}
	builder.WriteString(text[cursor:])
	return builder.String()
}

func firstSensitiveURLIndex(text string) int {
	index := -1
	for _, scheme := range sensitiveURLSchemes {
		found := indexFoldASCII(text, scheme)
		if found >= 0 && (index < 0 || found < index) {
			index = found
		}
	}
	return index
}

func indexFoldASCII(text, lowerNeedle string) int {
	if len(text) < len(lowerNeedle) {
		return -1
	}
	for start := 0; start <= len(text)-len(lowerNeedle); start++ {
		matched := true
		for offset := range len(lowerNeedle) {
			value := text[start+offset]
			if value >= 'A' && value <= 'Z' {
				value += 'a' - 'A'
			}
			if value != lowerNeedle[offset] {
				matched = false
				break
			}
		}
		if matched {
			return start
		}
	}
	return -1
}

func isURLTerminator(value byte) bool {
	switch value {
	case ' ', '\t', '\n', '\r', '"', '\'', '<', '>', '`':
		return true
	default:
		return false
	}
}
