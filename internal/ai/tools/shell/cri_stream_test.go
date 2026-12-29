package shell

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	osexec "os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	remotecommandapi "k8s.io/apimachinery/pkg/util/remotecommand"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/remotecommand"
	clientwebsocket "k8s.io/client-go/transport/websocket"
	"k8s.io/client-go/util/exec"
	"k8s.io/klog/v2"
	streamhttp "k8s.io/streaming/pkg/httpstream"
	streamspdy "k8s.io/streaming/pkg/httpstream/spdy"
	"k8s.io/streaming/pkg/httpstream/wsstream"
)

const (
	criTestStreamTypeHeader = "streamType"
	criTestStreamTypeStdout = "stdout"
	criTestStreamTypeStderr = "stderr"
	criTestStreamTypeError  = "error"

	criTestStatusSuccess = `{"status":"Success"}`
	criTestStatusExit7   = `{"status":"Failure","reason":"NonZeroExitCode","details":{"causes":[{"reason":"ExitCode","message":"7"}]}}`
)

type criTestExecClient struct {
	criClient

	execURL         string
	execErr         error
	afterExec       func(ctx context.Context)
	execFn          func(context.Context) (string, error)
	calls           int
	lastContainerID string
	lastArgv        []string
}

func (c *criTestExecClient) Exec(ctx context.Context, containerID string, argv []string) (string, error) {
	c.calls++
	c.lastContainerID = containerID
	c.lastArgv = append([]string(nil), argv...)
	if c.afterExec != nil {
		c.afterExec(ctx)
	}
	if c.execFn != nil {
		return c.execFn(ctx)
	}
	return c.execURL, c.execErr
}

func (c *criTestExecClient) Close() error {
	return nil
}

func criTestOpenSession(t *testing.T, rawURL string) *execSession {
	t.Helper()
	client := &criTestExecClient{execURL: rawURL}
	session, err := openExecSession(t.Context(), client, "container-1", []string{"sh", "-c", "printf test"})
	require.NoError(t, err)
	require.NotNil(t, session)
	return session
}

func TestCRIURLPolicyMatrix(t *testing.T) {
	accepted := []string{
		"http://127.0.0.1:43210/exec/abc",
		"http://127.0.0.1:43210/exec/session?token=sentinel",
		"http://127.0.0.2:1/exec",
		"http://127.1.2.3:65535/exec/session",
		"http://[::1]:43210/exec/session",
		"http://localhost:43210/exec/session",
		"http://LOCALHOST:43210/exec/session",
		"http://127.0.0.1:43210/exec#fragment",
	}
	for _, rawURL := range accepted {
		t.Run(fmt.Sprintf("accepts %s", rawURL), func(t *testing.T) {
			client := &criTestExecClient{execURL: rawURL}
			session, err := openExecSession(t.Context(), client, "container-9", []string{"echo", "ok"})
			require.NoError(t, err)
			require.NotNil(t, session)
			assert.Equal(t, 1, client.calls)
			assert.Equal(t, "container-9", client.lastContainerID)
			assert.Equal(t, []string{"echo", "ok"}, client.lastArgv)
			assert.Equal(t, rawURL, session.rawURL)
			assert.NotNil(t, session.target)
			assert.NotNil(t, session.redactor)
			assert.False(t, session.openedAt.IsZero())
		})
	}

	rejected := []struct {
		name      string
		rawURL    string
		reason    string
		forbidden []string
	}{
		{name: "empty", rawURL: "", reason: "empty"},
		{name: "ftp scheme", rawURL: "ftp://127.0.0.1:43210/exec", reason: "scheme must be http", forbidden: []string{"ftp://"}},
		{name: "https scheme", rawURL: "https://127.0.0.1:43210/exec", reason: "scheme must be http", forbidden: []string{"https://"}},
		{name: "userinfo", rawURL: "http://user@127.0.0.1:43210/exec", reason: "userinfo", forbidden: []string{"user@"}},
		{name: "userinfo with secret", rawURL: "http://sentinel-user:sentinel-pass@127.0.0.1:43210/exec?token=sentinel", reason: "userinfo", forbidden: []string{"sentinel-user", "sentinel-pass", "sentinel"}},
		{name: "non-loopback ipv4", rawURL: "http://10.0.0.5:43210/exec", reason: "loopback IP literal", forbidden: []string{"10.0.0.5"}},
		{name: "non-loopback hostname", rawURL: "http://example.com:43210/exec?token=sentinel", reason: "loopback IP literal", forbidden: []string{"example.com", "sentinel"}},
		{name: "non-loopback ipv6", rawURL: "http://[2001:db8::1]:43210/exec", reason: "loopback IP literal", forbidden: []string{"2001:db8"}},
		{name: "wildcard ipv4", rawURL: "http://0.0.0.0:43210/exec", reason: "loopback IP literal", forbidden: []string{"0.0.0.0"}},
		{name: "wildcard ipv6", rawURL: "http://[::]:43210/exec?token=sentinel", reason: "loopback IP literal", forbidden: []string{"[::]", "sentinel"}},
		{name: "missing port", rawURL: "http://127.0.0.1/exec", reason: "explicit numeric port"},
		{name: "port zero", rawURL: "http://127.0.0.1:0/exec", reason: "between 1 and 65535"},
		{name: "port too large", rawURL: "http://127.0.0.1:65536/exec", reason: "between 1 and 65535"},
		{name: "non-numeric port", rawURL: "http://127.0.0.1:abc/exec?token=sentinel", reason: "malformed or has an invalid port", forbidden: []string{"sentinel", "abc"}},
		{name: "missing path", rawURL: "http://127.0.0.1:43210?token=sentinel", reason: "non-empty path", forbidden: []string{"sentinel"}},
		{name: "rootless host", rawURL: "http:///exec?token=sentinel", reason: "loopback host", forbidden: []string{"sentinel"}},
		{name: "malformed host", rawURL: "http://[::1:43210/exec?token=sentinel", reason: "malformed or has an invalid port", forbidden: []string{"sentinel", "43210"}},
	}
	for _, testCase := range rejected {
		t.Run(fmt.Sprintf("rejects %s", testCase.name), func(t *testing.T) {
			client := &criTestExecClient{execURL: testCase.rawURL}
			session, err := openExecSession(t.Context(), client, "container-1", []string{"echo", "no"})
			require.Error(t, err)
			assert.Nil(t, session)
			assert.Equal(t, 1, client.calls, "exec negotiation should happen before URL validation")
			assert.Contains(t, err.Error(), "rejected before dialing")
			assert.Contains(t, err.Error(), testCase.reason)
			assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
			assert.Contains(t, err.Error(), "reachable")
			assert.NotContains(t, err.Error(), "http://")
			assert.NotContains(t, err.Error(), "https://")
			if testCase.rawURL != "" {
				assert.NotContains(t, err.Error(), testCase.rawURL)
			}
			for _, forbidden := range testCase.forbidden {
				assert.NotContains(t, err.Error(), forbidden)
			}
		})
	}
}

func TestCRIStreamOpenNegotiationErrors(t *testing.T) {
	t.Run("nil client", func(t *testing.T) {
		session, err := openExecSession(t.Context(), nil, "container-1", []string{"echo", "no"})
		require.Error(t, err)
		assert.Nil(t, session)
		assert.Contains(t, err.Error(), "CRI client is not available")
	})

	t.Run("pre-canceled context does not call client", func(t *testing.T) {
		client := &criTestExecClient{execURL: "http://127.0.0.1:43210/exec/session"}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		session, err := openExecSession(ctx, client, "container-1", []string{"echo", "no"})
		require.Error(t, err)
		assert.Nil(t, session)
		assert.Equal(t, 0, client.calls)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.Contains(t, err.Error(), "not replayed")
	})

	t.Run("exec error is sanitized", func(t *testing.T) {
		rawURL := "http://127.0.0.1:43210/exec/session?token=sentinel"
		client := &criTestExecClient{execErr: fmt.Errorf("negotiation failed for %s", rawURL)}
		session, err := openExecSession(t.Context(), client, "container-1", []string{"echo", "no"})
		require.Error(t, err)
		assert.Nil(t, session)
		assert.Contains(t, err.Error(), "CRI exec launch negotiation failed")
		assert.Contains(t, err.Error(), "[redacted]")
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.Contains(t, err.Error(), "not replayed")
		assert.NotContains(t, err.Error(), rawURL)
		assert.NotContains(t, err.Error(), "sentinel")
		assert.NotContains(t, err.Error(), "http://")
	})

	t.Run("cancellation after exec returns rejects session", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		client := &criTestExecClient{
			execURL: "http://127.0.0.1:43210/exec/session?token=sentinel",
			afterExec: func(context.Context) {
				cancel()
			},
		}
		session, err := openExecSession(ctx, client, "container-1", []string{"echo", "no"})
		require.Error(t, err)
		assert.Nil(t, session)
		assert.Equal(t, 1, client.calls)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.Contains(t, err.Error(), "not replayed")
	})
}

func TestCRIStreamRedaction(t *testing.T) {
	rawURL := "http://127.0.0.1:43210/exec/session?token=sentinel-token&next=http%3A%2F%2Fexample.com%2Fpath#frag-sentinel"
	parsed, err := url.Parse(rawURL)
	require.NoError(t, err)
	redactor := newExecURLRedactor(rawURL, parsed)

	samples := []string{
		rawURL,
		parsed.String(),
		"sentinel-token",
		"http://example.com/path",
		"frag-sentinel",
		"/exec/session",
		"127.0.0.1:43210",
	}
	for _, sample := range samples {
		text := fmt.Sprintf("prefix %s suffix", sample)
		redacted := redactor.Redact(text)
		assert.Contains(t, redacted, "[redacted]")
		assert.NotContains(t, redacted, sample)
		assert.Contains(t, redacted, "prefix")
		assert.Contains(t, redacted, "suffix")
	}
	assert.True(t, redactor.Contains(rawURL))
	assert.False(t, redactor.Contains("ordinary message"))

	capitalized := fmt.Sprintf("café: %s", rawURL)
	redacted := redactURLText(capitalized)
	assert.Equal(t, "café: [redacted]", redacted)
	assert.NoError(t, err)
	assert.Equal(t, "unchanged text", redactURLText("unchanged text"))
	assert.Equal(t, "x [redacted]", redactURLText("x HTTP://127.0.0.1:43210/exec"))
}

func TestCRIFallbackPredicateMatrix(t *testing.T) {
	newContext := func(t *testing.T) (context.Context, context.CancelFunc) {
		t.Helper()
		ctx, cancel := context.WithCancel(context.Background())
		t.Cleanup(cancel)
		return ctx, cancel
	}

	tests := []struct {
		name      string
		observed  []int
		anyOutput bool
		finished  bool
		timedOut  bool
		cancelCtx bool
		nilState  bool
		streamErr error
		policyErr error
		want      bool
	}{
		{
			name:      "spdy rejected response allows fallback",
			observed:  []int{http.StatusBadRequest},
			streamErr: errors.New("unable to upgrade connection"),
			want:      true,
		},
		{
			name:      "server error response allows fallback",
			observed:  []int{http.StatusInternalServerError},
			streamErr: errors.New("unable to upgrade connection"),
			want:      true,
		},
		{
			name:      "no observed response does not fall back",
			streamErr: errors.New("unable to upgrade connection: EOF"),
			want:      false,
		},
		{
			name:      "nil error does not fall back",
			observed:  []int{http.StatusBadRequest},
			streamErr: nil,
			want:      false,
		},
		{
			name:      "policy rejection does not fall back",
			observed:  []int{http.StatusBadRequest},
			streamErr: errors.New("upgrade rejected"),
			policyErr: errors.New("destination URL rejected"),
			want:      false,
		},
		{
			name:      "canceled context does not fall back",
			observed:  []int{http.StatusBadRequest},
			cancelCtx: true,
			streamErr: errors.New("upgrade rejected"),
			want:      false,
		},
		{
			name:      "101 upgrade does not fall back",
			observed:  []int{http.StatusSwitchingProtocols},
			streamErr: errors.New("stream ended"),
			want:      false,
		},
		{
			name:      "redirect does not fall back",
			observed:  []int{http.StatusFound},
			streamErr: errors.New("redirect not allowed"),
			want:      false,
		},
		{
			name:      "redirect after other response does not fall back",
			observed:  []int{http.StatusBadRequest, http.StatusFound},
			streamErr: errors.New("redirect not allowed"),
			want:      false,
		},
		{
			name:      "other response after 101 does not fall back",
			observed:  []int{http.StatusSwitchingProtocols, http.StatusBadRequest},
			streamErr: errors.New("stream failed"),
			want:      false,
		},
		{
			name:      "101 after other response does not fall back",
			observed:  []int{http.StatusBadRequest, http.StatusSwitchingProtocols},
			streamErr: errors.New("upgrade rejected"),
			want:      false,
		},
		{
			name:      "output blocks fallback",
			observed:  []int{http.StatusBadRequest},
			anyOutput: true,
			streamErr: errors.New("upgrade rejected"),
			want:      false,
		},
		{
			name:      "finished stream does not fall back",
			observed:  []int{http.StatusBadRequest},
			finished:  true,
			streamErr: errors.New("upgrade rejected"),
			want:      false,
		},
		{
			name:      "establishment timeout does not fall back",
			observed:  []int{http.StatusBadRequest},
			timedOut:  true,
			streamErr: errors.New("upgrade rejected"),
			want:      false,
		},
		{
			name:      "nil state does not fall back",
			observed:  []int{http.StatusBadRequest},
			nilState:  true,
			streamErr: errors.New("upgrade rejected"),
			want:      false,
		},
	}

	for _, testCase := range tests {
		t.Run(testCase.name, func(t *testing.T) {
			ctx, cancel := newContext(t)
			if testCase.cancelCtx {
				cancel()
			}
			var state *criStreamState
			if !testCase.nilState {
				state = newCRIStreamState(nil)
				for _, statusCode := range testCase.observed {
					state.observeResponse(statusCode)
				}
				if testCase.anyOutput {
					state.anyOutput.Store(true)
				}
				if testCase.finished {
					state.finish()
				}
				if testCase.timedOut {
					state.mu.Lock()
					state.establishTimedOut = true
					state.mu.Unlock()
				}
			}
			shouldFallback := criStreamShouldFallback(ctx, state, testCase.policyErr)
			assert.Equal(t, testCase.want, shouldFallback(testCase.streamErr))
			if testCase.want {
				assert.False(t, shouldFallback(testCase.streamErr), "second call must not repeat fallback")
			}
		})
	}
}

type criTestRoundTripFunc func(*http.Request) (*http.Response, error)

func (f criTestRoundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

type criTestTrackedBody struct {
	closed atomic.Bool
}

func (b *criTestTrackedBody) Read([]byte) (int, error) {
	return 0, io.EOF
}

func (b *criTestTrackedBody) Close() error {
	b.closed.Store(true)
	return nil
}

func TestCRIFallbackTrackingRoundTripper(t *testing.T) {
	request := func(ctx context.Context) *http.Request {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://127.0.0.1:43210/exec/session", nil)
		require.NoError(t, err)
		return req
	}

	t.Run("observes rejected response from library-shaped result", func(t *testing.T) {
		body := &criTestTrackedBody{}
		state := newCRIStreamState(nil)
		baseResp := &http.Response{StatusCode: http.StatusBadRequest, Body: body}
		transport := &criTrackingRoundTripper{
			base: criTestRoundTripFunc(func(*http.Request) (*http.Response, error) {
				return baseResp, nil
			}),
			state: state,
		}
		resp, err := transport.RoundTrip(request(t.Context()))
		require.NoError(t, err)
		require.NotNil(t, resp)
		defer func() {
			_ = resp.Body.Close()
		}()
		assert.Same(t, baseResp, resp)
		assert.False(t, body.closed.Load())
		assert.True(t, criStreamShouldFallback(t.Context(), state, nil)(errors.New("unable to upgrade connection")))
	})

	t.Run("observes and rejects redirect response", func(t *testing.T) {
		state := newCRIStreamState(nil)
		baseResp := &http.Response{StatusCode: http.StatusFound, Body: &criTestTrackedBody{}}
		transport := &criTrackingRoundTripper{
			base: criTestRoundTripFunc(func(*http.Request) (*http.Response, error) {
				return baseResp, nil
			}),
			state: state,
		}
		resp, err := transport.RoundTrip(request(t.Context()))
		require.NoError(t, err)
		require.NotNil(t, resp)
		defer func() {
			_ = resp.Body.Close()
		}()
		assert.Same(t, baseResp, resp)
		assert.True(t, state.snapshot().observedRedirect)
		assert.False(t, criStreamShouldFallback(t.Context(), state, nil)(errors.New("redirect not allowed")))
	})

	t.Run("observes 101 and then error closes body", func(t *testing.T) {
		state := newCRIStreamState(nil)
		body := &criTestTrackedBody{}
		baseResp := &http.Response{StatusCode: http.StatusSwitchingProtocols, Body: body}
		baseErr := errors.New("stream ended after upgrade")
		transport := &criTrackingRoundTripper{
			base: criTestRoundTripFunc(func(*http.Request) (*http.Response, error) {
				return baseResp, baseErr
			}),
			state: state,
		}
		resp, err := transport.RoundTrip(request(t.Context()))
		require.ErrorIs(t, err, baseErr)
		require.NotNil(t, resp)
		defer func() {
			_ = resp.Body.Close()
		}()
		assert.Same(t, baseResp, resp)
		assert.True(t, body.closed.Load())
		snapshot := state.snapshot()
		assert.True(t, snapshot.observed101)
		assert.True(t, snapshot.established)
		assert.False(t, criStreamShouldFallback(t.Context(), state, nil)(baseErr))
	})

	t.Run("error without response never falls back", func(t *testing.T) {
		errorCases := []struct {
			name string
			err  error
		}{
			{name: "library upgrade error", err: errors.New("unable to upgrade connection: EOF")},
			{name: "eof", err: io.EOF},
			{name: "reset", err: syscall.ECONNRESET},
			{name: "timeout", err: context.DeadlineExceeded},
		}
		for _, errorCase := range errorCases {
			t.Run(errorCase.name, func(t *testing.T) {
				state := newCRIStreamState(nil)
				transport := &criTrackingRoundTripper{
					base: criTestRoundTripFunc(func(*http.Request) (*http.Response, error) {
						return nil, errorCase.err
					}),
					state: state,
				}
				resp, err := transport.RoundTrip(request(t.Context()))
				require.ErrorIs(t, err, errorCase.err)
				assert.Nil(t, resp)
				if resp != nil && resp.Body != nil {
					_ = resp.Body.Close()
				}
				snapshot := state.snapshot()
				assert.False(t, snapshot.observed101)
				assert.False(t, snapshot.observedRedirect)
				assert.False(t, snapshot.observedOtherResponse)
				assert.False(t, criStreamShouldFallback(t.Context(), state, nil)(errorCase.err))
			})
		}
	})

	t.Run("request context bounds transport wait", func(t *testing.T) {
		state := newCRIStreamState(nil)
		release := make(chan struct{})
		resultReturned := make(chan struct{})
		body := &criTestTrackedBody{}
		transport := &criTrackingRoundTripper{
			base: criTestRoundTripFunc(func(*http.Request) (*http.Response, error) {
				<-release
				close(resultReturned)
				return &http.Response{StatusCode: http.StatusBadRequest, Body: body}, nil
			}),
			state: state,
		}
		ctx, cancel := context.WithTimeout(t.Context(), 40*time.Millisecond)
		defer cancel()
		start := time.Now()
		resp, err := transport.RoundTrip(request(ctx))
		elapsed := time.Since(start)
		require.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Nil(t, resp)
		if resp != nil && resp.Body != nil {
			_ = resp.Body.Close()
		}
		assert.Less(t, elapsed, time.Second)
		close(release)
		select {
		case <-resultReturned:
		case <-time.After(time.Second):
			t.Fatal("base round trip did not return after release")
		}
		require.Eventually(t, func() bool {
			return body.closed.Load()
		}, time.Second, 5*time.Millisecond)
		assert.True(t, state.snapshot().observedOtherResponse)
	})

	t.Run("cancellation racing a ready 101 response keeps observed upgrade evidence", func(t *testing.T) {
		state := newCRIStreamState(nil)
		responseReady := make(chan struct{})
		baseReturning := make(chan struct{})
		release := make(chan struct{})
		body := &criTestTrackedBody{}
		upgradeResp := &http.Response{
			StatusCode: http.StatusSwitchingProtocols,
			Header: http.Header{
				streamhttp.HeaderProtocolVersion: []string{remotecommandapi.StreamProtocolV5Name},
			},
			Body: body,
		}
		transport := &criTrackingRoundTripper{
			base: criTestRoundTripFunc(func(req *http.Request) (*http.Response, error) {
				close(responseReady)
				<-req.Context().Done()
				close(baseReturning)
				<-release
				return upgradeResp, nil
			}),
			state:                  state,
			spdyProtocolValidation: true,
		}
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan criRoundTripResult, 1)
		go func() {
			resp, err := transport.RoundTrip(request(ctx))
			if resp != nil && resp.Body != nil {
				_ = resp.Body.Close()
			}
			done <- criRoundTripResult{resp: resp, err: err}
		}()
		criTestWaitChannel(t, responseReady, "base round trip to obtain the response")
		cancel()
		select {
		case <-baseReturning:
		case <-time.After(time.Second):
			t.Fatal("base round trip did not observe cancellation")
		}
		close(release)
		result := criTestWaitValue(t, done)
		require.ErrorIs(t, result.err, context.Canceled)
		assert.Nil(t, result.resp)
		assert.True(t, body.closed.Load())

		snapshot := state.snapshot()
		assert.True(t, snapshot.observed101)
		assert.True(t, snapshot.commandStarted())
		rawURL := "http://127.0.0.1:43210/exec/session?token=sentinel"
		parsed, err := url.Parse(rawURL)
		require.NoError(t, err)
		session := &execSession{
			target:   parsed,
			rawURL:   rawURL,
			redactor: newExecURLRedactor(rawURL, parsed),
			openedAt: time.Now(),
		}
		classified := session.classifyStreamFailure(result.err, snapshot, ctx)
		require.Error(t, classified)
		assert.NotContains(t, classified.Error(), "before the command stream was established")
		assert.NotContains(t, classified.Error(), "not confirmed started")
		assert.Contains(t, classified.Error(), "after the command stream was established")
		assert.Contains(t, classified.Error(), "outcome is unknown")
	})
}

type criTestStreamBehavior struct {
	stdout          string
	stderr          string
	status          string
	expectedStreams int
	hold            <-chan struct{}
}

func criTestServeSPDY(t *testing.T, w http.ResponseWriter, r *http.Request, behavior criTestStreamBehavior) {
	t.Helper()
	if _, err := streamhttp.Handshake(r, w, []string{remotecommandapi.StreamProtocolV5Name}); err != nil {
		t.Errorf("SPDY handshake failed: %v", err)
		return
	}
	upgrader := streamspdy.NewResponseUpgrader()
	streamCh := make(chan streamhttp.Stream, 6)
	conn := upgrader.UpgradeResponse(w, r, func(stream streamhttp.Stream, _ <-chan struct{}) error {
		streamCh <- stream
		return nil
	})
	if conn == nil {
		t.Errorf("SPDY upgrade returned nil connection")
		return
	}
	defer func() {
		_ = conn.Close()
	}()

	expected := behavior.expectedStreams
	if expected == 0 {
		expected = 3
	}
	streams := make(map[string]streamhttp.Stream, expected)
	timer := time.NewTimer(5 * time.Second)
	defer timer.Stop()
	for len(streams) < expected {
		select {
		case stream := <-streamCh:
			streamType := stream.Headers().Get(criTestStreamTypeHeader)
			streams[streamType] = stream
		case <-timer.C:
			t.Errorf("timed out waiting for %d SPDY streams, got %d", expected, len(streams))
			return
		case <-r.Context().Done():
			return
		}
	}
	if behavior.hold != nil {
		select {
		case <-behavior.hold:
		case <-r.Context().Done():
			return
		}
	}
	if behavior.stdout != "" {
		if _, err := streams[criTestStreamTypeStdout].Write([]byte(behavior.stdout)); err != nil {
			t.Errorf("SPDY stdout write failed: %v", err)
		}
	}
	if behavior.stderr != "" {
		if _, err := streams[criTestStreamTypeStderr].Write([]byte(behavior.stderr)); err != nil {
			t.Errorf("SPDY stderr write failed: %v", err)
		}
	}
	if behavior.status != "" {
		if _, err := streams[criTestStreamTypeError].Write([]byte(behavior.status)); err != nil {
			t.Errorf("SPDY status write failed: %v", err)
		}
	}
}

func criTestServeWebSocket(t *testing.T, w http.ResponseWriter, r *http.Request, behavior criTestStreamBehavior) {
	t.Helper()
	channels := make([]wsstream.ChannelType, 5)
	for i := range channels {
		channels[i] = wsstream.IgnoreChannel
	}
	channels[remotecommandapi.StreamStdIn] = wsstream.IgnoreChannel
	channels[remotecommandapi.StreamStdOut] = wsstream.WriteChannel
	channels[remotecommandapi.StreamStdErr] = wsstream.WriteChannel
	channels[remotecommandapi.StreamErr] = wsstream.WriteChannel
	channels[remotecommandapi.StreamResize] = wsstream.IgnoreChannel
	conn := wsstream.NewConn(map[string]wsstream.ChannelProtocolConfig{
		remotecommandapi.StreamProtocolV5Name: {
			Binary:   true,
			Channels: channels,
		},
	})
	conn.SetIdleTimeout(time.Minute)
	protocol, streams, err := conn.Open(w, r)
	if err != nil {
		t.Errorf("WebSocket open failed: %v", err)
		return
	}
	if protocol != remotecommandapi.StreamProtocolV5Name {
		t.Errorf("negotiated protocol %q, want %q", protocol, remotecommandapi.StreamProtocolV5Name)
	}
	defer func() {
		_ = conn.Close()
	}()
	if behavior.stdout != "" {
		if _, err := streams[remotecommandapi.StreamStdOut].Write([]byte(behavior.stdout)); err != nil {
			t.Errorf("WebSocket stdout write failed: %v", err)
		}
	}
	if behavior.stderr != "" {
		if _, err := streams[remotecommandapi.StreamStdErr].Write([]byte(behavior.stderr)); err != nil {
			t.Errorf("WebSocket stderr write failed: %v", err)
		}
	}
	if behavior.hold != nil {
		select {
		case <-behavior.hold:
		case <-r.Context().Done():
			return
		}
	}
	if behavior.status != "" {
		if _, err := streams[remotecommandapi.StreamErr].Write([]byte(behavior.status)); err != nil {
			t.Errorf("WebSocket status write failed: %v", err)
		}
	}
}

func criTestTargetURL(t *testing.T, server *httptest.Server) string {
	t.Helper()
	parsed, err := url.Parse(server.URL)
	require.NoError(t, err)
	parsed.Path = "/exec/session"
	parsed.RawQuery = "token=sentinel"
	return parsed.String()
}

func TestCRIStreamSPDYPrimary(t *testing.T) {
	t.Run("success output and typed exit status", func(t *testing.T) {
		var spdyRequests atomic.Int32
		var webSocketRequests atomic.Int32
		var lastProtocolVersion string
		var mu sync.Mutex
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				webSocketRequests.Add(1)
				http.NotFound(w, r)
				return
			}
			spdyRequests.Add(1)
			assert.Equal(t, "/exec/session", r.URL.Path)
			assert.Equal(t, "sentinel", r.URL.Query().Get("token"))
			mu.Lock()
			lastProtocolVersion = r.Header.Get(streamhttp.HeaderProtocolVersion)
			mu.Unlock()
			behavior := criTestStreamBehavior{
				stdout: "spdy-out\n",
				stderr: "spdy-err\n",
				status: criTestStatusSuccess,
			}
			if spdyRequests.Load() > 1 {
				behavior.stdout = "spdy-exit-out\n"
				behavior.status = criTestStatusExit7
			}
			criTestServeSPDY(t, w, r, behavior)
		}))
		t.Cleanup(server.Close)
		targetURL := criTestTargetURL(t, server)

		session := criTestOpenSession(t, targetURL)
		var stdout bytes.Buffer
		var stderr bytes.Buffer
		outcome := session.Stream(t.Context(), &stdout, &stderr)
		require.NoError(t, outcome.Err)
		assert.True(t, outcome.Established)
		assert.True(t, outcome.AnyOutput)
		assert.Equal(t, "spdy-out\n", stdout.String())
		assert.Equal(t, "spdy-err\n", stderr.String())
		assert.Equal(t, int32(1), spdyRequests.Load())
		assert.Equal(t, int32(0), webSocketRequests.Load())
		mu.Lock()
		assert.Contains(t, lastProtocolVersion, remotecommandapi.StreamProtocolV5Name)
		mu.Unlock()

		secondSession := criTestOpenSession(t, targetURL)
		stdout.Reset()
		stderr.Reset()
		typedOutcome := secondSession.Stream(t.Context(), &stdout, &stderr)
		require.Error(t, typedOutcome.Err)
		assert.True(t, typedOutcome.Established)
		assert.True(t, typedOutcome.AnyOutput)
		assert.Equal(t, "spdy-exit-out\n", stdout.String())
		exitErr, matched := errors.AsType[exitStatusError](typedOutcome.Err)
		require.True(t, matched)
		assert.Equal(t, 7, exitErr.ExitStatus())
		code, classified := ClassifyStreamError(typedOutcome.Err)
		assert.True(t, classified)
		assert.Equal(t, 7, code)
		assert.Equal(t, int32(2), spdyRequests.Load())
		assert.Equal(t, int32(0), webSocketRequests.Load())
	})

	t.Run("post-establishment runtime failure is sanitized", func(t *testing.T) {
		var fallbackRequests atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				fallbackRequests.Add(1)
				http.NotFound(w, r)
				return
			}
			serverTarget := fmt.Sprintf("http://%s/exec/session?token=sentinel", r.Host)
			statusJSON := fmt.Sprintf(
				`{"status":"Failure","message":"runtime failed at %s"}`,
				serverTarget,
			)
			criTestServeSPDY(t, w, r, criTestStreamBehavior{
				status:          statusJSON,
				expectedStreams: 2,
			})
		}))
		t.Cleanup(server.Close)
		rawURL := criTestTargetURL(t, server)
		session := criTestOpenSession(t, rawURL)
		var stdout bytes.Buffer
		outcome := session.Stream(t.Context(), &stdout, nil)
		require.Error(t, outcome.Err)
		assert.True(t, outcome.Established)
		assert.False(t, outcome.AnyOutput)
		assert.Contains(t, outcome.Err.Error(), "after the command stream was established")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
		assert.Contains(t, outcome.Err.Error(), "[redacted]")
		assert.NotContains(t, outcome.Err.Error(), rawURL)
		assert.NotContains(t, outcome.Err.Error(), "sentinel")
		assert.NotContains(t, outcome.Err.Error(), "runtime failed at http://")
		assert.Equal(t, int32(0), fallbackRequests.Load())
	})
}

func TestCRIStreamWebSocketFallback(t *testing.T) {
	t.Run("spdy rejection falls back to websocket v5 with output", func(t *testing.T) {
		var spdyRequests atomic.Int32
		var webSocketRequests atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.Method {
			case http.MethodPost:
				spdyRequests.Add(1)
				http.Error(w, "SPDY upgrade disabled", http.StatusBadRequest)
			case http.MethodGet:
				webSocketRequests.Add(1)
				assert.Equal(t, "/exec/session", r.URL.Path)
				assert.Equal(t, "sentinel", r.URL.Query().Get("token"))
				criTestServeWebSocket(t, w, r, criTestStreamBehavior{
					stdout: "ws-out\n",
					stderr: "ws-err\n",
					status: criTestStatusSuccess,
				})
			default:
				t.Errorf("unexpected HTTP method %s", r.Method)
			}
		}))
		t.Cleanup(server.Close)
		session := criTestOpenSession(t, criTestTargetURL(t, server))
		var stdout bytes.Buffer
		var stderr bytes.Buffer
		outcome := session.Stream(t.Context(), &stdout, &stderr)
		require.NoError(t, outcome.Err)
		assert.True(t, outcome.Established)
		assert.True(t, outcome.AnyOutput)
		assert.Equal(t, "ws-out\n", stdout.String())
		assert.Equal(t, "ws-err\n", stderr.String())
		assert.Equal(t, int32(1), spdyRequests.Load())
		assert.Equal(t, int32(1), webSocketRequests.Load())
	})

	t.Run("websocket typed nonzero exit status is preserved", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost {
				http.Error(w, "SPDY upgrade disabled", http.StatusBadRequest)
				return
			}
			criTestServeWebSocket(t, w, r, criTestStreamBehavior{
				stdout: "partial\n",
				status: criTestStatusExit7,
			})
		}))
		t.Cleanup(server.Close)
		session := criTestOpenSession(t, criTestTargetURL(t, server))
		var stdout bytes.Buffer
		outcome := session.Stream(t.Context(), &stdout, nil)
		require.Error(t, outcome.Err)
		assert.True(t, outcome.Established)
		assert.True(t, outcome.AnyOutput)
		assert.Equal(t, "partial\n", stdout.String())
		codeErr, matched := errors.AsType[exec.CodeExitError](outcome.Err)
		require.True(t, matched, "expected original client-go typed exit error")
		assert.Equal(t, 7, codeErr.Code)
		code, classified := ClassifyStreamError(outcome.Err)
		assert.True(t, classified)
		assert.Equal(t, 7, code)
	})

	t.Run("websocket success with nil output writers", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost {
				http.Error(w, "SPDY upgrade disabled", http.StatusBadRequest)
				return
			}
			criTestServeWebSocket(t, w, r, criTestStreamBehavior{
				stdout: "ignored\n",
				status: criTestStatusSuccess,
			})
		}))
		t.Cleanup(server.Close)
		session := criTestOpenSession(t, criTestTargetURL(t, server))
		outcome := session.Stream(t.Context(), nil, nil)
		require.NoError(t, outcome.Err)
		assert.True(t, outcome.Established)
		assert.False(t, outcome.AnyOutput)
	})

	t.Run("both protocol failures are sanitized", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			serverTarget := fmt.Sprintf("http://%s/exec/session?token=sentinel", r.Host)
			if r.Method == http.MethodPost {
				http.Error(w, fmt.Sprintf("SPDY failed for %s", serverTarget), http.StatusBadRequest)
				return
			}
			http.Error(w, fmt.Sprintf("WebSocket failed for %s", serverTarget), http.StatusForbidden)
		}))
		t.Cleanup(server.Close)
		rawURL := criTestTargetURL(t, server)
		session := criTestOpenSession(t, rawURL)
		outcome := session.Stream(t.Context(), nil, nil)
		require.Error(t, outcome.Err)
		assert.False(t, outcome.Established)
		assert.False(t, outcome.AnyOutput)
		assert.Contains(t, outcome.Err.Error(), "WebSocket fallback also failed")
		assert.Contains(t, outcome.Err.Error(), "not confirmed started")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
		assert.Contains(t, outcome.Err.Error(), "--streaming-bind-addr=127.0.0.1")
		assert.Contains(t, outcome.Err.Error(), "[redacted]")
		assert.NotContains(t, outcome.Err.Error(), rawURL)
		assert.NotContains(t, outcome.Err.Error(), "sentinel")
		assert.NotContains(t, outcome.Err.Error(), "http://")
	})
}

func TestCRIStreamRedirectsRejected(t *testing.T) {
	t.Run("spdy redirect rejected without fallback or follow", func(t *testing.T) {
		var postRequests atomic.Int32
		var getRequests atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost {
				postRequests.Add(1)
				location := fmt.Sprintf("http://%s/followed?token=sentinel", r.Host)
				w.Header().Set("Location", location)
				w.WriteHeader(http.StatusFound)
				return
			}
			getRequests.Add(1)
			http.NotFound(w, r)
		}))
		t.Cleanup(server.Close)
		rawURL := criTestTargetURL(t, server)
		session := criTestOpenSession(t, rawURL)
		outcome := session.Stream(t.Context(), nil, nil)
		require.Error(t, outcome.Err)
		assert.False(t, outcome.Established)
		assert.False(t, outcome.AnyOutput)
		assert.Contains(t, outcome.Err.Error(), "redirects are rejected and never followed")
		assert.Contains(t, outcome.Err.Error(), "not confirmed started")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
		assert.Contains(t, outcome.Err.Error(), "--streaming-bind-addr=127.0.0.1")
		assert.NotContains(t, outcome.Err.Error(), "sentinel")
		assert.NotContains(t, outcome.Err.Error(), rawURL)
		assert.NotContains(t, outcome.Err.Error(), "/followed")
		assert.Equal(t, int32(1), postRequests.Load())
		assert.Equal(t, int32(0), getRequests.Load())
	})

	t.Run("websocket redirect rejected without follow", func(t *testing.T) {
		var postRequests atomic.Int32
		var initialGetRequests atomic.Int32
		var followedGetRequests atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost {
				postRequests.Add(1)
				http.Error(w, "SPDY upgrade disabled", http.StatusBadRequest)
				return
			}
			if r.URL.Path == "/exec/session" {
				initialGetRequests.Add(1)
				location := fmt.Sprintf("http://%s/followed?token=sentinel", r.Host)
				w.Header().Set("Location", location)
				w.WriteHeader(http.StatusFound)
				return
			}
			followedGetRequests.Add(1)
			http.NotFound(w, r)
		}))
		t.Cleanup(server.Close)
		rawURL := criTestTargetURL(t, server)
		session := criTestOpenSession(t, rawURL)
		outcome := session.Stream(t.Context(), nil, nil)
		require.Error(t, outcome.Err)
		assert.False(t, outcome.Established)
		assert.False(t, outcome.AnyOutput)
		assert.Contains(t, outcome.Err.Error(), "WebSocket fallback also failed")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
		assert.Contains(t, outcome.Err.Error(), "302")
		assert.NotContains(t, outcome.Err.Error(), "sentinel")
		assert.NotContains(t, outcome.Err.Error(), rawURL)
		assert.NotContains(t, outcome.Err.Error(), "followed")
		assert.Equal(t, int32(1), postRequests.Load())
		assert.Equal(t, int32(1), initialGetRequests.Load())
		assert.Equal(t, int32(0), followedGetRequests.Load())
	})
}

type criTestStalledServer struct {
	targetURL     string
	stalled       chan struct{}
	closeObserved chan error
	cleanup       func()
}

func newCRITestStalledServer(t *testing.T, response string) *criTestStalledServer {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)

	stalled := make(chan struct{})
	closeObserved := make(chan error, 1)
	done := make(chan struct{})
	var connMu sync.Mutex
	var conn net.Conn
	closeAll := func() {
		_ = listener.Close()
		connMu.Lock()
		accepted := conn
		connMu.Unlock()
		if accepted != nil {
			_ = accepted.Close()
		}
	}

	go func() {
		defer close(done)
		accepted, acceptErr := listener.Accept()
		if acceptErr != nil {
			return
		}
		connMu.Lock()
		conn = accepted
		connMu.Unlock()
		defer func() {
			_ = accepted.Close()
		}()
		reader := bufio.NewReader(accepted)
		if _, readErr := http.ReadRequest(reader); readErr != nil {
			return
		}
		if response != "" {
			if _, writeErr := accepted.Write([]byte(response)); writeErr != nil {
				return
			}
		}
		close(stalled)
		buf := make([]byte, 1)
		_, readErr := reader.Read(buf)
		closeObserved <- readErr
	}()

	var cleanupOnce sync.Once
	cleanup := func() {
		cleanupOnce.Do(func() {
			closeAll()
			select {
			case <-done:
			case <-time.After(time.Second):
			}
		})
	}
	t.Cleanup(cleanup)
	return &criTestStalledServer{
		targetURL:     fmt.Sprintf("http://%s/exec/session?token=sentinel", listener.Addr().String()),
		stalled:       stalled,
		closeObserved: closeObserved,
		cleanup:       cleanup,
	}
}

func criTestWaitOutcome(t *testing.T, done <-chan StreamOutcome, description string) StreamOutcome {
	t.Helper()
	select {
	case outcome := <-done:
		return outcome
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for %s", description)
		return StreamOutcome{}
	}
}

func criTestWaitValue[T any](t *testing.T, ch <-chan T) T {
	t.Helper()
	select {
	case value := <-ch:
		return value
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for test value")
		var zero T
		return zero
	}
}

func criTestWaitStalledConnClosed(t *testing.T, server *criTestStalledServer) {
	t.Helper()
	criTestWaitConnClosed(t, server.closeObserved, "stalled server connection")
}

func criTestWaitConnClosed(t *testing.T, closeObserved <-chan error, description string) {
	t.Helper()
	select {
	case err := <-closeObserved:
		require.Error(t, err)
		assert.ErrorIs(t, err, io.EOF)
	case <-time.After(2 * time.Second):
		t.Fatalf("%s was not closed", description)
	}
}

func TestCRIStreamStalledEstablishmentCancellation(t *testing.T) {
	shapes := []struct {
		name     string
		response string
	}{
		{name: "no response headers"},
		{
			name:     "rejection headers with stalled body",
			response: "HTTP/1.1 400 Bad Request\r\nContent-Length: 100\r\n\r\npartial",
		},
	}

	for _, shape := range shapes {
		t.Run(shape.name, func(t *testing.T) {
			t.Run("caller cancellation", func(t *testing.T) {
				server := newCRITestStalledServer(t, shape.response)
				session := criTestOpenSession(t, server.targetURL)
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				done := make(chan StreamOutcome, 1)
				go func() {
					done <- session.Stream(ctx, nil, nil)
				}()
				criTestWaitChannel(t, server.stalled, "server to accept and stall")
				select {
				case outcome := <-done:
					t.Fatalf("Stream returned before cancellation: %+v", outcome)
				case <-time.After(50 * time.Millisecond):
				}
				start := time.Now()
				cancel()
				outcome := criTestWaitOutcome(t, done, "caller cancellation")
				assert.Less(t, time.Since(start), time.Second)
				require.Error(t, outcome.Err)
				assert.False(t, outcome.Established)
				assert.False(t, outcome.AnyOutput)
				assert.ErrorIs(t, outcome.Err, context.Canceled)
				assert.Contains(t, outcome.Err.Error(), "canceled by the caller before the command stream was established")
				assert.Contains(t, outcome.Err.Error(), "not replayed")
				criTestWaitStalledConnClosed(t, server)
				server.cleanup()
			})

			t.Run("establishment deadline", func(t *testing.T) {
				server := newCRITestStalledServer(t, shape.response)
				session := criTestOpenSession(t, server.targetURL)
				session.openedAt = time.Now().Add(-criStreamEstablishTimeout + 400*time.Millisecond)
				done := make(chan StreamOutcome, 1)
				start := time.Now()
				go func() {
					done <- session.Stream(t.Context(), nil, nil)
				}()
				criTestWaitChannel(t, server.stalled, "server to accept and stall")
				outcome := criTestWaitOutcome(t, done, "establishment deadline")
				assert.Less(t, time.Since(start), 2*time.Second)
				require.Error(t, outcome.Err)
				assert.False(t, outcome.Established)
				assert.False(t, outcome.AnyOutput)
				assert.ErrorIs(t, outcome.Err, errCRIStreamEstablishTimeout)
				assert.Contains(t, outcome.Err.Error(), "no switched-protocol upgrade was observed within 15s")
				assert.Contains(t, outcome.Err.Error(), "not confirmed started")
				assert.Contains(t, outcome.Err.Error(), "not replayed")
				criTestWaitStalledConnClosed(t, server)
				server.cleanup()
			})
		})
	}
}

func TestCRIStreamUnsupportedSPDYProtocol(t *testing.T) {
	versions := []string{
		"v99.channel.k8s.io",
		"\u00a0v5.channel.k8s.io",
		"v5.channel.k8s.io\u00a0",
		"\u3000v5.channel.k8s.io",
		"v5.channel.k8s.io\u3000",
	}
	for _, version := range versions {
		t.Run(fmt.Sprintf("%q", version), func(t *testing.T) {
			var fallbackRequests atomic.Int32
			closeObserved := make(chan error, 1)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost {
					fallbackRequests.Add(1)
					http.NotFound(w, r)
					return
				}
				hijacker, ok := w.(http.Hijacker)
				if !ok {
					t.Errorf("response writer does not support hijacking")
					return
				}
				conn, rw, err := hijacker.Hijack()
				if err != nil {
					t.Errorf("hijack failed: %v", err)
					return
				}
				defer func() {
					_ = conn.Close()
				}()
				_, writeErr := fmt.Fprintf(
					rw,
					"HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: SPDY/3.1\r\nX-Stream-Protocol-Version: %s\r\n\r\n",
					version,
				)
				if writeErr == nil {
					writeErr = rw.Flush()
				}
				if writeErr != nil {
					closeObserved <- writeErr
					return
				}
				buf := make([]byte, 1)
				_, readErr := rw.Read(buf)
				closeObserved <- readErr
			}))
			t.Cleanup(server.Close)
			rawURL := criTestTargetURL(t, server)
			session := criTestOpenSession(t, rawURL)
			outcome := session.Stream(t.Context(), nil, nil)
			require.Error(t, outcome.Err)
			assert.True(t, outcome.Observed101)
			assert.ErrorIs(t, outcome.Err, errCRIUnsupportedStreamProtocol)
			assert.Contains(t, outcome.Err.Error(), "the streaming listener returned a 101 upgrade with an unsupported stream protocol version")
			assert.Contains(t, outcome.Err.Error(), "after the command stream was established")
			assert.Contains(t, outcome.Err.Error(), "the command may have run or may still be running in the shared container and the outcome is unknown")
			assert.Contains(t, outcome.Err.Error(), "not replayed")
			assert.Contains(t, outcome.Err.Error(), "inspect the shared workload before deciding whether to retry because retrying may run the command again")
			assert.NotContains(t, outcome.Err.Error(), "not confirmed started")
			assert.NotContains(t, outcome.Err.Error(), "before the command stream was established")
			assert.NotContains(t, outcome.Err.Error(), version)
			assert.NotContains(t, outcome.Err.Error(), "sentinel")
			assert.NotContains(t, outcome.Err.Error(), rawURL)
			assert.NotContains(t, outcome.Err.Error(), "http://")
			assert.Equal(t, int32(0), fallbackRequests.Load())
			criTestWaitConnClosed(t, closeObserved, "unsupported-protocol peer connection")
		})
	}
}

type criTestStalledWebSocketFallbackServer struct {
	targetURL        string
	stalled          chan struct{}
	closeObserved    chan error
	fallbackRequests *atomic.Int32
}

func newCRITestStalledWebSocketFallbackServer(t *testing.T) *criTestStalledWebSocketFallbackServer {
	t.Helper()
	stalled := make(chan struct{})
	closeObserved := make(chan error, 1)
	var stalledOnce sync.Once
	var fallbackRequests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			http.Error(w, "SPDY upgrade disabled", http.StatusBadRequest)
			return
		}
		fallbackRequests.Add(1)
		hijacker, ok := w.(http.Hijacker)
		if !ok {
			t.Errorf("response writer does not support hijacking")
			return
		}
		conn, rw, err := hijacker.Hijack()
		if err != nil {
			t.Errorf("hijack failed: %v", err)
			return
		}
		defer func() {
			_ = conn.Close()
		}()
		stalledOnce.Do(func() { close(stalled) })
		buf := make([]byte, 1)
		_, readErr := rw.Read(buf)
		closeObserved <- readErr
	}))
	t.Cleanup(server.Close)
	return &criTestStalledWebSocketFallbackServer{
		targetURL:        criTestTargetURL(t, server),
		stalled:          stalled,
		closeObserved:    closeObserved,
		fallbackRequests: &fallbackRequests,
	}
}

func TestCRIStreamWebSocketFallbackCancellation(t *testing.T) {
	for _, testCase := range []struct {
		name          string
		cancelCaller  bool
		shortDeadline bool
	}{
		{name: "caller cancellation", cancelCaller: true},
		{name: "establishment deadline", shortDeadline: true},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			server := newCRITestStalledWebSocketFallbackServer(t)
			session := criTestOpenSession(t, server.targetURL)
			if testCase.shortDeadline {
				session.openedAt = time.Now().Add(-criStreamEstablishTimeout + 400*time.Millisecond)
			}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			done := make(chan StreamOutcome, 1)
			start := time.Now()
			go func() {
				done <- session.Stream(ctx, nil, nil)
			}()
			criTestWaitChannel(t, server.stalled, "WebSocket fallback handshake to stall")
			if testCase.cancelCaller {
				cancel()
			}
			outcome := criTestWaitOutcome(t, done, "WebSocket fallback cancellation")
			assert.Less(t, time.Since(start), 2*time.Second)
			require.Error(t, outcome.Err)
			assert.False(t, outcome.Established)
			assert.False(t, outcome.AnyOutput)
			if testCase.cancelCaller {
				assert.ErrorIs(t, outcome.Err, context.Canceled)
				assert.Contains(t, outcome.Err.Error(), "canceled by the caller before the command stream was established")
			} else {
				assert.ErrorIs(t, outcome.Err, errCRIStreamEstablishTimeout)
				assert.Contains(t, outcome.Err.Error(), "no switched-protocol upgrade was observed")
			}
			assert.Contains(t, outcome.Err.Error(), "not replayed")
			assert.NotContains(t, outcome.Err.Error(), "sentinel")
			assert.NotContains(t, outcome.Err.Error(), "http://")
			assert.Equal(t, int32(1), server.fallbackRequests.Load())
			criTestWaitConnClosed(t, server.closeObserved, "stalled WebSocket fallback connection")
		})
	}
}

type criTestGateRoundTripper struct {
	base          http.RoundTripper
	responseReady chan struct{}
	release       chan struct{}
}

func (rt *criTestGateRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := rt.base.RoundTrip(req)
	if resp != nil && err == nil {
		close(rt.responseReady)
		<-rt.release
	}
	return resp, err
}

type criTestWebSocketHandshakeServer struct {
	targetURL     string
	handshakeSent chan struct{}
	closeObserved chan error
}

func newCRITestWebSocketHandshakeServer(t *testing.T) *criTestWebSocketHandshakeServer {
	t.Helper()
	handshakeSent := make(chan struct{}, 1)
	closeObserved := make(chan error, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.NotFound(w, r)
			return
		}
		hijacker, ok := w.(http.Hijacker)
		if !ok {
			t.Errorf("response writer does not support hijacking")
			return
		}
		conn, rw, err := hijacker.Hijack()
		if err != nil {
			t.Errorf("hijack failed: %v", err)
			return
		}
		defer func() {
			_ = conn.Close()
		}()
		key := r.Header.Get("Sec-WebSocket-Key")
		sum := sha1.Sum([]byte(fmt.Sprintf("%s258EAFA5-E914-47DA-95CA-C5AB0DC85B11", key)))
		accept := base64.StdEncoding.EncodeToString(sum[:])
		protocol := strings.TrimSpace(strings.Split(r.Header.Get("Sec-WebSocket-Protocol"), ",")[0])
		var response strings.Builder
		response.WriteString("HTTP/1.1 101 Switching Protocols\r\n")
		response.WriteString("Upgrade: websocket\r\n")
		response.WriteString("Connection: Upgrade\r\n")
		response.WriteString("Sec-WebSocket-Accept: ")
		response.WriteString(accept)
		response.WriteString("\r\n")
		if protocol != "" {
			response.WriteString("Sec-WebSocket-Protocol: ")
			response.WriteString(protocol)
			response.WriteString("\r\n")
		}
		response.WriteString("\r\n")
		_, writeErr := rw.WriteString(response.String())
		if writeErr == nil {
			writeErr = rw.Flush()
		}
		if writeErr != nil {
			closeObserved <- writeErr
			return
		}
		handshakeSent <- struct{}{}
		buf := make([]byte, 1)
		for {
			_, readErr := rw.Read(buf)
			if readErr != nil {
				closeObserved <- readErr
				return
			}
		}
	}))
	t.Cleanup(server.Close)
	return &criTestWebSocketHandshakeServer{
		targetURL:     criTestTargetURL(t, server),
		handshakeSent: handshakeSent,
		closeObserved: closeObserved,
	}
}

func TestCRITrackingRoundTripperLateWebSocketHandshakeCancellation(t *testing.T) {
	peer := newCRITestWebSocketHandshakeServer(t)
	wsBase, _, err := clientwebsocket.RoundTripperFor(&rest.Config{})
	require.NoError(t, err)
	responseReady := make(chan struct{})
	release := make(chan struct{})
	gate := &criTestGateRoundTripper{
		base:          wsBase,
		responseReady: responseReady,
		release:       release,
	}
	streamCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	state := newCRIStreamState(cancel)
	tracking := &criTrackingRoundTripper{
		base: &criWebSocketCancelRoundTripper{
			base:      gate,
			streamCtx: streamCtx,
		},
		state: state,
	}
	abandoned := make(chan struct{})
	tracking.cancelWaitHook = func() {
		close(abandoned)
	}
	req, err := http.NewRequestWithContext(streamCtx, http.MethodGet, peer.targetURL, nil)
	require.NoError(t, err)
	req.Header[wsstream.WebSocketProtocolHeader] = []string{remotecommandapi.StreamProtocolV5Name}
	done := make(chan criRoundTripResult, 1)
	go func() {
		resp, roundTripErr := tracking.RoundTrip(req)
		if resp != nil && resp.Body != nil {
			_ = resp.Body.Close()
		}
		done <- criRoundTripResult{resp: resp, err: roundTripErr}
	}()
	criTestWaitChannel(t, peer.handshakeSent, "WebSocket handshake response")
	criTestWaitChannel(t, responseReady, "WebSocket transport success")
	cancel()
	criTestWaitChannel(t, abandoned, "tracking round trip abandonment")
	criTestWaitConnClosed(t, peer.closeObserved, "abandoned late WebSocket handshake connection")
	close(release)
	result := criTestWaitValue(t, done)
	require.ErrorIs(t, result.err, context.Canceled)
	assert.Nil(t, result.resp)
}

func TestCRIStreamTransportFailures(t *testing.T) {
	t.Run("connection refused is actionable and not replayed", func(t *testing.T) {
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		address := listener.Addr().String()
		require.NoError(t, listener.Close())
		rawURL := fmt.Sprintf("http://%s/exec/session?token=sentinel", address)
		session := criTestOpenSession(t, rawURL)
		outcome := session.Stream(t.Context(), nil, nil)
		require.Error(t, outcome.Err)
		assert.False(t, outcome.Established)
		assert.False(t, outcome.AnyOutput)
		assert.Contains(t, outcome.Err.Error(), "connection to the loopback streaming listener was refused")
		assert.Contains(t, outcome.Err.Error(), "--streaming-bind-addr=127.0.0.1")
		assert.Contains(t, outcome.Err.Error(), "not confirmed started")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
		assert.NotContains(t, outcome.Err.Error(), rawURL)
		assert.NotContains(t, outcome.Err.Error(), "sentinel")
		assert.NotContains(t, outcome.Err.Error(), "http://")
	})

	t.Run("closed connection without response does not fall back", func(t *testing.T) {
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		t.Cleanup(func() {
			_ = listener.Close()
		})
		var accepted atomic.Int32
		go func() {
			for {
				conn, acceptErr := listener.Accept()
				if acceptErr != nil {
					return
				}
				accepted.Add(1)
				_ = conn.Close()
			}
		}()
		rawURL := fmt.Sprintf("http://%s/exec/session?token=sentinel", listener.Addr().String())
		session := criTestOpenSession(t, rawURL)
		outcome := session.Stream(t.Context(), nil, nil)
		require.Error(t, outcome.Err)
		assert.False(t, outcome.Established)
		assert.Contains(t, outcome.Err.Error(), "connection ended before an upgrade response was observed")
		assert.Contains(t, outcome.Err.Error(), "not confirmed started")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
		assert.NotContains(t, outcome.Err.Error(), rawURL)
		assert.NotContains(t, outcome.Err.Error(), "sentinel")
		assert.Equal(t, int32(1), accepted.Load())
	})
}

type criTestNotifyWriter struct {
	mu      sync.Mutex
	buffer  bytes.Buffer
	once    sync.Once
	written chan struct{}
}

func newCRITestNotifyWriter() *criTestNotifyWriter {
	return &criTestNotifyWriter{written: make(chan struct{})}
}

func (w *criTestNotifyWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	n, err := w.buffer.Write(p)
	w.mu.Unlock()
	if n > 0 {
		w.once.Do(func() {
			close(w.written)
		})
	}
	return n, err
}

func (w *criTestNotifyWriter) String() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.buffer.String()
}

func criTestWaitChannel(t *testing.T, ch <-chan struct{}, description string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for %s", description)
	}
}

func criTestStartHoldSPDYServer(t *testing.T) (string, <-chan struct{}, func()) {
	t.Helper()
	started := make(chan struct{}, 1)
	release := make(chan struct{})
	var releaseOnce sync.Once
	releaseFn := func() {
		releaseOnce.Do(func() {
			close(release)
		})
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case started <- struct{}{}:
		default:
		}
		select {
		case <-release:
			http.Error(w, "released", http.StatusBadRequest)
		case <-r.Context().Done():
		}
	}))
	t.Cleanup(server.Close)
	t.Cleanup(releaseFn)
	return criTestTargetURL(t, server), started, releaseFn
}

func TestCRIStreamDeadlines(t *testing.T) {
	t.Run("caller deadline before establishment", func(t *testing.T) {
		targetURL, started, release := criTestStartHoldSPDYServer(t)
		session := criTestOpenSession(t, targetURL)
		ctx, cancel := context.WithTimeout(t.Context(), 150*time.Millisecond)
		defer cancel()
		start := time.Now()
		outcome := session.Stream(ctx, nil, nil)
		elapsed := time.Since(start)
		criTestWaitChannel(t, started, "SPDY request to reach server")
		require.Error(t, outcome.Err)
		assert.False(t, outcome.Established)
		assert.False(t, outcome.AnyOutput)
		assert.ErrorIs(t, outcome.Err, context.DeadlineExceeded)
		assert.Contains(t, outcome.Err.Error(), "caller deadline expired before a switched-protocol upgrade was observed")
		assert.Contains(t, outcome.Err.Error(), "--streaming-bind-addr=127.0.0.1")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
		assert.NotContains(t, outcome.Err.Error(), targetURL)
		assert.NotContains(t, outcome.Err.Error(), "sentinel")
		assert.Less(t, elapsed, 2*time.Second)
		release()
	})

	t.Run("caller deadline after 101 and output", func(t *testing.T) {
		release := make(chan struct{})
		var releaseOnce sync.Once
		releaseFn := func() {
			releaseOnce.Do(func() {
				close(release)
			})
		}
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost {
				http.Error(w, "SPDY upgrade disabled", http.StatusBadRequest)
				return
			}
			criTestServeWebSocket(t, w, r, criTestStreamBehavior{
				stdout: "started\n",
				hold:   release,
			})
		}))
		t.Cleanup(server.Close)
		t.Cleanup(releaseFn)
		rawURL := criTestTargetURL(t, server)
		session := criTestOpenSession(t, rawURL)
		writer := newCRITestNotifyWriter()
		ctx, cancel := context.WithTimeout(t.Context(), 400*time.Millisecond)
		defer cancel()
		type streamResult struct {
			outcome StreamOutcome
		}
		done := make(chan streamResult, 1)
		go func() {
			done <- streamResult{outcome: session.Stream(ctx, writer, nil)}
		}()
		criTestWaitChannel(t, writer.written, "WebSocket output to arrive")
		var result streamResult
		select {
		case result = <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("Stream did not return after caller deadline")
		}
		require.Error(t, result.outcome.Err)
		assert.True(t, result.outcome.Established)
		assert.True(t, result.outcome.AnyOutput)
		assert.Equal(t, "started\n", writer.String())
		assert.ErrorIs(t, result.outcome.Err, context.DeadlineExceeded)
		assert.Contains(t, result.outcome.Err.Error(), "exceeded the caller deadline after the command stream was established")
		assert.Contains(t, result.outcome.Err.Error(), "outcome is unknown")
		assert.Contains(t, result.outcome.Err.Error(), "not replayed")
		assert.NotContains(t, result.outcome.Err.Error(), rawURL)
		assert.NotContains(t, result.outcome.Err.Error(), "sentinel")
		releaseFn()
	})

	t.Run("internal establishment deadline uses 15s cap", func(t *testing.T) {
		targetURL, started, release := criTestStartHoldSPDYServer(t)
		client := &criTestExecClient{execURL: targetURL}
		session, err := openExecSession(t.Context(), client, "container-1", []string{"true"})
		require.NoError(t, err)
		session.openedAt = time.Now().Add(-criStreamEstablishTimeout + 300*time.Millisecond)
		start := time.Now()
		outcome := session.Stream(t.Context(), nil, nil)
		elapsed := time.Since(start)
		criTestWaitChannel(t, started, "SPDY request to reach server")
		require.Error(t, outcome.Err)
		assert.False(t, outcome.Established)
		assert.False(t, outcome.AnyOutput)
		assert.Contains(t, outcome.Err.Error(), "no switched-protocol upgrade was observed within 15s")
		assert.Contains(t, outcome.Err.Error(), "--streaming-bind-addr=127.0.0.1")
		assert.Contains(t, outcome.Err.Error(), "not confirmed started")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
		assert.NotContains(t, outcome.Err.Error(), targetURL)
		assert.NotContains(t, outcome.Err.Error(), "sentinel")
		assert.ErrorIs(t, outcome.Err, errCRIStreamEstablishTimeout)
		assert.Less(t, elapsed, 2*time.Second)
		release()
	})
}

func TestCRIStreamCallerCancellation(t *testing.T) {
	t.Run("pre-canceled before stream starts", func(t *testing.T) {
		session := criTestOpenSession(t, "http://127.0.0.1:43210/exec/session?token=sentinel")
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		outcome := session.Stream(ctx, nil, nil)
		require.Error(t, outcome.Err)
		assert.False(t, outcome.Established)
		assert.False(t, outcome.AnyOutput)
		assert.ErrorIs(t, outcome.Err, context.Canceled)
		assert.Contains(t, outcome.Err.Error(), "canceled before the command stream started")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
	})

	t.Run("canceled during establishment", func(t *testing.T) {
		targetURL, started, release := criTestStartHoldSPDYServer(t)
		session := criTestOpenSession(t, targetURL)
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan StreamOutcome, 1)
		go func() {
			done <- session.Stream(ctx, nil, nil)
		}()
		criTestWaitChannel(t, started, "SPDY request to reach server")
		cancel()
		var outcome StreamOutcome
		select {
		case outcome = <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("Stream did not return after caller cancellation")
		}
		require.Error(t, outcome.Err)
		assert.False(t, outcome.Established)
		assert.ErrorIs(t, outcome.Err, context.Canceled)
		assert.Contains(t, outcome.Err.Error(), "canceled by the caller before the command stream was established")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
		assert.NotContains(t, outcome.Err.Error(), targetURL)
		assert.NotContains(t, outcome.Err.Error(), "sentinel")
		release()
	})

	t.Run("canceled after establishment", func(t *testing.T) {
		release := make(chan struct{})
		var releaseOnce sync.Once
		releaseFn := func() {
			releaseOnce.Do(func() {
				close(release)
			})
		}
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost {
				http.Error(w, "SPDY upgrade disabled", http.StatusBadRequest)
				return
			}
			criTestServeWebSocket(t, w, r, criTestStreamBehavior{
				stdout: "started\n",
				hold:   release,
			})
		}))
		t.Cleanup(server.Close)
		t.Cleanup(releaseFn)
		rawURL := criTestTargetURL(t, server)
		session := criTestOpenSession(t, rawURL)
		writer := newCRITestNotifyWriter()
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan StreamOutcome, 1)
		go func() {
			done <- session.Stream(ctx, writer, nil)
		}()
		criTestWaitChannel(t, writer.written, "WebSocket output to arrive")
		cancel()
		var outcome StreamOutcome
		select {
		case outcome = <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("Stream did not return after caller cancellation")
		}
		require.Error(t, outcome.Err)
		assert.True(t, outcome.Established)
		assert.True(t, outcome.AnyOutput)
		assert.ErrorIs(t, outcome.Err, context.Canceled)
		assert.Contains(t, outcome.Err.Error(), "canceled by the caller after the command stream was established")
		assert.Contains(t, outcome.Err.Error(), "outcome is unknown")
		assert.Contains(t, outcome.Err.Error(), "not replayed")
		assert.NotContains(t, outcome.Err.Error(), rawURL)
		assert.NotContains(t, outcome.Err.Error(), "sentinel")
		releaseFn()
	})
}

func TestCRIStreamEstablishmentTimer(t *testing.T) {
	t.Run("remaining delay calculation", func(t *testing.T) {
		now := time.Now()
		assert.Equal(t, criStreamEstablishTimeout, criStreamEstablishDelay(time.Time{}, now))
		assert.Equal(t, criStreamEstablishTimeout, criStreamEstablishDelay(now.Add(time.Second), now))
		assert.Equal(t, criStreamEstablishTimeout, criStreamEstablishDelay(now, now))
		assert.InDelta(t, 11.0, criStreamEstablishDelay(now.Add(-4*time.Second), now).Seconds(), 0.001)
		assert.Equal(t, time.Duration(0), criStreamEstablishDelay(now.Add(-20*time.Second), now))
	})

	t.Run("fires at 15s and cancels stream context", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			session := &execSession{openedAt: time.Now()}
			streamCtx, cancel, state := session.prepareStreamContext(context.Background())
			defer func() {
				state.finish()
				cancel()
			}()
			time.Sleep(criStreamEstablishTimeout - time.Second)
			assert.NoError(t, streamCtx.Err())
			assert.False(t, state.snapshot().establishTimedOut)
			time.Sleep(time.Second)
			synctest.Wait()
			assert.ErrorIs(t, streamCtx.Err(), context.Canceled)
			snapshot := state.snapshot()
			assert.True(t, snapshot.establishTimedOut)
			assert.False(t, snapshot.established)
		})
	})

	t.Run("101 stops timer before deadline", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			session := &execSession{openedAt: time.Now()}
			streamCtx, cancel, state := session.prepareStreamContext(context.Background())
			defer func() {
				state.finish()
				cancel()
			}()
			time.Sleep(10 * time.Second)
			state.observeResponse(http.StatusSwitchingProtocols)
			time.Sleep(10 * time.Second)
			assert.NoError(t, streamCtx.Err())
			snapshot := state.snapshot()
			assert.True(t, snapshot.observed101)
			assert.True(t, snapshot.established)
			assert.False(t, snapshot.establishTimedOut)
		})
	})

	t.Run("101 after timeout does not establish", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			session := &execSession{openedAt: time.Now()}
			streamCtx, cancel, state := session.prepareStreamContext(context.Background())
			defer func() {
				state.finish()
				cancel()
			}()
			time.Sleep(criStreamEstablishTimeout)
			synctest.Wait()
			assert.ErrorIs(t, streamCtx.Err(), context.Canceled)
			state.observeResponse(http.StatusSwitchingProtocols)
			snapshot := state.snapshot()
			assert.True(t, snapshot.observed101)
			assert.False(t, snapshot.established)
			assert.True(t, snapshot.establishTimedOut)
		})
	})

	t.Run("elapsed negotiation time shortens remaining window", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			session := &execSession{openedAt: time.Now().Add(-10 * time.Second)}
			streamCtx, cancel, state := session.prepareStreamContext(context.Background())
			defer func() {
				state.finish()
				cancel()
			}()
			time.Sleep(4 * time.Second)
			assert.NoError(t, streamCtx.Err())
			assert.False(t, state.snapshot().establishTimedOut)
			time.Sleep(time.Second)
			synctest.Wait()
			assert.ErrorIs(t, streamCtx.Err(), context.Canceled)
			assert.True(t, state.snapshot().establishTimedOut)
		})
	})

	t.Run("caller deadline is inherited by stream context", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			session := &execSession{openedAt: time.Now()}
			parentCtx, parentCancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer parentCancel()
			streamCtx, cancel, state := session.prepareStreamContext(parentCtx)
			defer func() {
				state.finish()
				cancel()
			}()
			deadline, hasDeadline := streamCtx.Deadline()
			require.True(t, hasDeadline)
			assert.InDelta(t, 2.0, time.Until(deadline).Seconds(), 0.001)
			time.Sleep(2 * time.Second)
			synctest.Wait()
			assert.ErrorIs(t, streamCtx.Err(), context.DeadlineExceeded)
			assert.False(t, state.snapshot().establishTimedOut)
		})
	})
}

func TestCRIStreamEstablishmentDeadlineStartsAtExec(t *testing.T) {
	t.Run("exec negotiation receives the remaining 15-second budget", func(t *testing.T) {
		client := &criTestExecClient{execURL: "http://127.0.0.1:43210/exec/session"}
		var (
			deadline    time.Time
			hasDeadline bool
		)
		client.afterExec = func(ctx context.Context) {
			deadline, hasDeadline = ctx.Deadline()
		}
		callerCtx, cancel := context.WithTimeout(t.Context(), 60*time.Second)
		defer cancel()
		start := time.Now()
		session, err := openExecSession(callerCtx, client, "container-1", []string{"true"})
		require.NoError(t, err)
		require.NotNil(t, session)
		require.True(t, hasDeadline)
		remaining := deadline.Sub(start)
		assert.Equal(t, criStreamEstablishTimeout, deadline.Sub(session.openedAt))
		assert.LessOrEqual(t, remaining, criStreamEstablishTimeout+time.Second)
		assert.Greater(t, remaining, criStreamEstablishTimeout-2*time.Second)
		assert.Equal(t, 1, client.calls)
	})

	t.Run("caller deadline takes precedence over the internal budget", func(t *testing.T) {
		client := &criTestExecClient{execURL: "http://127.0.0.1:43210/exec/session"}
		var deadline time.Time
		client.afterExec = func(ctx context.Context) {
			deadline, _ = ctx.Deadline()
		}
		callerCtx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		start := time.Now()
		_, err := openExecSession(callerCtx, client, "container-1", []string{"true"})
		require.NoError(t, err)
		remaining := deadline.Sub(start)
		assert.LessOrEqual(t, remaining, 2*time.Second)
		assert.Greater(t, remaining, time.Second)
	})

	t.Run("blocking exec negotiation times out at the establishment deadline", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			rawURL := "http://127.0.0.1:43210/exec/session?token=sentinel"
			client := &criTestExecClient{}
			client.execFn = func(ctx context.Context) (string, error) {
				<-ctx.Done()
				return "", fmt.Errorf("negotiation blocked for %s: %w", rawURL, ctx.Err())
			}
			session, err := openExecSession(context.Background(), client, "container-1", []string{"true"})
			require.Error(t, err)
			assert.Nil(t, session)
			assert.ErrorIs(t, err, context.DeadlineExceeded)
			assert.ErrorIs(t, err, errCRIExecNegotiationEstablishTimeout)
			assert.Contains(t, err.Error(), "15-second establishment deadline")
			assert.Contains(t, err.Error(), "not confirmed started")
			assert.Contains(t, err.Error(), "not replayed")
			assert.NotContains(t, err.Error(), rawURL)
			assert.NotContains(t, err.Error(), "sentinel")
			assert.NotContains(t, err.Error(), "http://")
			assert.Equal(t, 1, client.calls)
		})
	})

	t.Run("exhausted budget returns establishment timeout without dialing", func(t *testing.T) {
		for _, elapsed := range []time.Duration{
			criStreamEstablishTimeout,
			criStreamEstablishTimeout + time.Second,
		} {
			t.Run(elapsed.String(), func(t *testing.T) {
				listener, err := net.Listen("tcp", "127.0.0.1:0")
				require.NoError(t, err)
				var accepted atomic.Int32
				acceptDone := make(chan struct{})
				go func() {
					defer close(acceptDone)
					for {
						conn, acceptErr := listener.Accept()
						if acceptErr != nil {
							return
						}
						accepted.Add(1)
						_ = conn.Close()
					}
				}()
				t.Cleanup(func() {
					_ = listener.Close()
					select {
					case <-acceptDone:
					case <-time.After(time.Second):
					}
				})
				targetURL := fmt.Sprintf("http://%s/exec/session?token=sentinel", listener.Addr().String())
				session := criTestOpenSession(t, targetURL)
				session.openedAt = time.Now().Add(-elapsed)
				start := time.Now()
				outcome := session.Stream(t.Context(), nil, nil)
				assert.Less(t, time.Since(start), time.Second)
				require.Error(t, outcome.Err)
				assert.False(t, outcome.Established)
				assert.False(t, outcome.AnyOutput)
				assert.ErrorIs(t, outcome.Err, errCRIStreamEstablishTimeout)
				assert.Contains(t, outcome.Err.Error(), "no switched-protocol upgrade was observed within 15s")
				assert.Contains(t, outcome.Err.Error(), "not confirmed started")
				assert.Contains(t, outcome.Err.Error(), "not replayed")
				time.Sleep(50 * time.Millisecond)
				assert.Zero(t, accepted.Load())
			})
		}
	})
}

type criTestCaptureSink struct {
	mu       sync.Mutex
	messages []string
}

func (s *criTestCaptureSink) Init(logr.RuntimeInfo) {}

func (s *criTestCaptureSink) Enabled(int) bool {
	return true
}

func (s *criTestCaptureSink) Info(_ int, msg string, keysAndValues ...any) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.messages = append(s.messages, fmt.Sprintf("%s %v", msg, keysAndValues))
}

func (s *criTestCaptureSink) Error(err error, msg string, keysAndValues ...any) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.messages = append(s.messages, fmt.Sprintf("%v %s %v", err, msg, keysAndValues))
}

func (s *criTestCaptureSink) WithValues(...any) logr.LogSink {
	return s
}

func (s *criTestCaptureSink) WithName(string) logr.LogSink {
	return s
}

func (s *criTestCaptureSink) Messages() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.messages...)
}

func (s *criTestCaptureSink) Reset() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.messages = nil
}

type criTestExecutor struct {
	err    error
	called bool
}

func (e *criTestExecutor) Stream(options remotecommand.StreamOptions) error {
	return e.StreamWithContext(context.Background(), options)
}

func (e *criTestExecutor) StreamWithContext(context.Context, remotecommand.StreamOptions) error {
	e.called = true
	return e.err
}

func TestCRIStreamKlogSuppression(t *testing.T) {
	sink := &criTestCaptureSink{}
	klog.SetLoggerWithOptions(logr.New(sink), klog.ContextualLogger(true))
	defer klog.ClearLogger()

	controlURL := "http://127.0.0.1:43210/exec/session?token=sentinel"
	controlPrimary := &criTestExecutor{err: fmt.Errorf("control primary failure at %s", controlURL)}
	controlSecondary := &criTestExecutor{}
	controlExecutor, err := remotecommand.NewFallbackExecutor(controlPrimary, controlSecondary, func(error) bool {
		return true
	})
	require.NoError(t, err)
	require.NoError(t, controlExecutor.StreamWithContext(context.Background(), remotecommand.StreamOptions{}))
	require.True(t, controlPrimary.called)
	require.True(t, controlSecondary.called)
	controlMessages := sink.Messages()
	require.NotEmpty(t, controlMessages)
	foundControlFallback := false
	for _, message := range controlMessages {
		if strings.Contains(message, "RemoteCommand fallback") &&
			strings.Contains(message, controlURL) {
			foundControlFallback = true
		}
	}
	require.True(t, foundControlFallback, "control context should surface fallback log: %v", controlMessages)
	sink.Reset()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			http.Error(w, "SPDY upgrade disabled", http.StatusBadRequest)
			return
		}
		criTestServeWebSocket(t, w, r, criTestStreamBehavior{
			stdout: "stdout\n",
			status: criTestStatusSuccess,
		})
	}))
	t.Cleanup(server.Close)
	rawURL := criTestTargetURL(t, server)
	session := criTestOpenSession(t, rawURL)
	var stdout bytes.Buffer
	outcome := session.Stream(t.Context(), &stdout, nil)
	require.NoError(t, outcome.Err)
	assert.True(t, outcome.Established)
	assert.Equal(t, "stdout\n", stdout.String())

	for _, message := range sink.Messages() {
		assert.NotContains(t, message, "RemoteCommand fallback")
		assert.NotContains(t, message, rawURL)
		assert.NotContains(t, message, "sentinel")
	}
}

func TestCRIStreamInvalidSession(t *testing.T) {
	var nilSession *execSession
	outcome := nilSession.Stream(t.Context(), nil, nil)
	require.Error(t, outcome.Err)
	assert.False(t, outcome.Established)
	assert.False(t, outcome.AnyOutput)
	assert.Contains(t, outcome.Err.Error(), "exec session is not initialized")

	emptySession := &execSession{}
	outcome = emptySession.Stream(t.Context(), nil, nil)
	require.Error(t, outcome.Err)
	assert.Contains(t, outcome.Err.Error(), "exec session is not initialized")
}

func TestCRIClassifyTransportReasonMissingExecutable(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want criTransportReason
	}{
		{
			name: "OCI missing executable",
			err:  errors.New(`OCI runtime exec failed: exec: "sh": executable file not found in $PATH`),
			want: criTransportReasonExecutableNotFound,
		},
		{
			name: "not found in PATH",
			err:  errors.New(`runtime error: "bash": executable not found in $PATH`),
			want: criTransportReasonExecutableNotFound,
		},
		{
			name: "exec no such file",
			err:  errors.New(`exec: "sh": no such file or directory`),
			want: criTransportReasonExecutableNotFound,
		},
		{
			name: "exec ErrNotFound",
			err:  fmt.Errorf("lookup failed: %w", osexec.ErrNotFound),
			want: criTransportReasonExecutableNotFound,
		},
		{
			name: "generic filesystem error",
			err:  errors.New("open /etc/hostname: no such file or directory"),
			want: criTransportReasonUnknown,
		},
		{
			name: "unsupported protocol text is not sentinel",
			err:  errors.New("runtime codec error: unsupported stream protocol version"),
			want: criTransportReasonProtocolOrDecode,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, criClassifyTransportReason(tc.err))
		})
	}
}

func TestCRIStreamSanitizedFailureClassification(t *testing.T) {
	rawURL := "http://127.0.0.1:43210/exec/session?token=sentinel"
	parsed, err := url.Parse(rawURL)
	require.NoError(t, err)
	session := &execSession{
		target:   parsed,
		rawURL:   rawURL,
		redactor: newExecURLRedactor(rawURL, parsed),
		openedAt: time.Now(),
	}
	background := context.Background()

	t.Run("typed exit error preserved exactly", func(t *testing.T) {
		exitErr := exec.CodeExitError{Code: 9, Err: errors.New("command terminated with exit code 9")}
		err := session.classifyStreamFailure(exitErr, criStreamSnapshot{}, background)
		assert.Equal(t, exitErr, err)
		code, ok := ClassifyStreamError(err)
		assert.True(t, ok)
		assert.Equal(t, 9, code)
	})

	t.Run("typed exit error containing secret is sanitized but typed", func(t *testing.T) {
		exitErr := exec.CodeExitError{Code: 11, Err: fmt.Errorf("failed using %s", rawURL)}
		err := session.classifyStreamFailure(exitErr, criStreamSnapshot{established: true}, background)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "status 11")
		assert.NotContains(t, err.Error(), rawURL)
		assert.NotContains(t, err.Error(), "sentinel")
		typed, matched := errors.AsType[exitStatusError](err)
		require.True(t, matched)
		assert.Equal(t, 11, typed.ExitStatus())
		code, classified := ClassifyStreamError(err)
		assert.True(t, classified)
		assert.Equal(t, 11, code)
	})

	t.Run("parent deadline and cancellation distinctions", func(t *testing.T) {
		deadlineCtx, deadlineCancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
		defer deadlineCancel()
		beforeDeadline := session.classifyStreamFailure(errors.New("stream failed"), criStreamSnapshot{}, deadlineCtx)
		assert.ErrorIs(t, beforeDeadline, context.DeadlineExceeded)
		assert.Contains(t, beforeDeadline.Error(), "caller deadline expired before a switched-protocol upgrade was observed")
		assert.Contains(t, beforeDeadline.Error(), "--streaming-bind-addr=127.0.0.1")
		assert.NotContains(t, beforeDeadline.Error(), rawURL)

		afterDeadline := session.classifyStreamFailure(errors.New("stream failed"), criStreamSnapshot{established: true}, deadlineCtx)
		assert.ErrorIs(t, afterDeadline, context.DeadlineExceeded)
		assert.Contains(t, afterDeadline.Error(), "exceeded the caller deadline after the command stream was established")
		assert.Contains(t, afterDeadline.Error(), "outcome is unknown")

		cancelCtx, cancel := context.WithCancel(context.Background())
		cancel()
		beforeCancel := session.classifyStreamFailure(errors.New("stream failed"), criStreamSnapshot{}, cancelCtx)
		assert.ErrorIs(t, beforeCancel, context.Canceled)
		assert.Contains(t, beforeCancel.Error(), "canceled by the caller before the command stream was established")

		afterCancel := session.classifyStreamFailure(errors.New("stream failed"), criStreamSnapshot{established: true}, cancelCtx)
		assert.ErrorIs(t, afterCancel, context.Canceled)
		assert.Contains(t, afterCancel.Error(), "canceled by the caller after the command stream was established")
		assert.Contains(t, afterCancel.Error(), "outcome is unknown")
	})

	t.Run("internal establishment timeout", func(t *testing.T) {
		err := session.classifyStreamFailure(errors.New("context canceled"), criStreamSnapshot{establishTimedOut: true}, background)
		require.Error(t, err)
		assert.ErrorIs(t, err, errCRIStreamEstablishTimeout)
		assert.Contains(t, err.Error(), "within 15s")
		assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.Contains(t, err.Error(), "not replayed")
	})

	t.Run("late 101 or output after establishment timeout is unknown outcome", func(t *testing.T) {
		snapshots := []struct {
			name     string
			snapshot criStreamSnapshot
		}{
			{
				name: "observed 101 after timeout",
				snapshot: criStreamSnapshot{
					establishTimedOut: true,
					observed101:       true,
				},
			},
			{
				name: "output observed after timeout",
				snapshot: criStreamSnapshot{
					establishTimedOut: true,
					anyOutput:         true,
				},
			},
		}
		for _, tc := range snapshots {
			t.Run(tc.name, func(t *testing.T) {
				err := session.classifyStreamFailure(errors.New("stream failed"), tc.snapshot, background)
				require.Error(t, err)
				assert.NotContains(t, err.Error(), "not confirmed started")
				assert.NotContains(t, err.Error(), "no switched-protocol upgrade")
				assert.NotErrorIs(t, err, errCRIStreamEstablishTimeout)
				assert.Contains(t, err.Error(), "after the command stream was established")
				assert.Contains(t, err.Error(), "may have run or may still be running")
				assert.Contains(t, err.Error(), "outcome is unknown")
				assert.Contains(t, err.Error(), "not replayed")
			})
		}

		canceledCtx, cancel := context.WithCancel(background)
		cancel()
		canceledErr := session.classifyStreamFailure(
			errors.New("stream failed"),
			criStreamSnapshot{establishTimedOut: true, observed101: true},
			canceledCtx,
		)
		require.Error(t, canceledErr)
		assert.NotContains(t, canceledErr.Error(), "before the command stream was established")
		assert.NotContains(t, canceledErr.Error(), "not confirmed started")
		assert.Contains(t, canceledErr.Error(), "after the command stream was established")
		assert.Contains(t, canceledErr.Error(), "outcome is unknown")
		assert.ErrorIs(t, canceledErr, context.Canceled)

		state := newCRIStreamState(nil)
		state.anyOutput.Store(true)
		assert.True(t, state.snapshot().anyOutput)
	})

	t.Run("redirect and established outcomes", func(t *testing.T) {
		redirectErr := session.classifyStreamFailure(
			fmt.Errorf("redirect to %s", rawURL),
			criStreamSnapshot{observedRedirect: true},
			background,
		)
		assert.Contains(t, redirectErr.Error(), "redirects are rejected and never followed")
		assert.Contains(t, redirectErr.Error(), "[redacted]")
		assert.NotContains(t, redirectErr.Error(), rawURL)
		assert.NotContains(t, redirectErr.Error(), "sentinel")

		establishedErr := session.classifyStreamFailure(
			fmt.Errorf("stream failed at %s", rawURL),
			criStreamSnapshot{established: true},
			background,
		)
		assert.Contains(t, establishedErr.Error(), "after the command stream was established")
		assert.Contains(t, establishedErr.Error(), "outcome is unknown")
		assert.Contains(t, establishedErr.Error(), "not replayed")
		assert.Contains(t, establishedErr.Error(), "[redacted]")
		assert.NotContains(t, establishedErr.Error(), rawURL)
		assert.NotContains(t, establishedErr.Error(), "sentinel")

		observed101Err := session.classifyStreamFailure(
			fmt.Errorf("stream failed at %s", rawURL),
			criStreamSnapshot{observed101: true},
			background,
		)
		assert.Contains(t, observed101Err.Error(), "after the command stream was established")
		assert.NotContains(t, observed101Err.Error(), rawURL)
	})

	t.Run("fallback failure classification", func(t *testing.T) {
		fallbackErr := session.classifyStreamFailure(
			fmt.Errorf("websocket failed at %s", rawURL),
			criStreamSnapshot{observedOtherResponse: true, fallbackAttempted: true},
			background,
		)
		assert.Contains(t, fallbackErr.Error(), "WebSocket fallback also failed")
		assert.Contains(t, fallbackErr.Error(), "not confirmed started")
		assert.Contains(t, fallbackErr.Error(), "not replayed")
		assert.Contains(t, fallbackErr.Error(), "[redacted]")
		assert.NotContains(t, fallbackErr.Error(), rawURL)
		assert.NotContains(t, fallbackErr.Error(), "sentinel")

		noFallbackErr := session.classifyStreamFailure(
			fmt.Errorf("upgrade rejected at %s", rawURL),
			criStreamSnapshot{observedOtherResponse: true},
			background,
		)
		assert.Contains(t, noFallbackErr.Error(), "WebSocket fallback was not used")
		assert.NotContains(t, noFallbackErr.Error(), rawURL)
		assert.NotContains(t, noFallbackErr.Error(), "sentinel")
	})

	t.Run("transport failure categories", func(t *testing.T) {
		refused := session.classifyStreamFailure(fmt.Errorf("dial failed: %w", syscall.ECONNREFUSED), criStreamSnapshot{}, background)
		assert.Contains(t, refused.Error(), "connection to the loopback streaming listener was refused")
		assert.Contains(t, refused.Error(), "--streaming-bind-addr=127.0.0.1")
		assert.Contains(t, refused.Error(), "not replayed")

		timedOut := session.classifyStreamFailure(fmt.Errorf("stream failed using %s: %w", rawURL, context.DeadlineExceeded), criStreamSnapshot{}, background)
		assert.Contains(t, timedOut.Error(), "streaming connection timed out")
		assert.Contains(t, timedOut.Error(), "[redacted]")
		assert.NotContains(t, timedOut.Error(), rawURL)
		assert.NotContains(t, timedOut.Error(), "sentinel")

		reset := session.classifyStreamFailure(fmt.Errorf("stream failed: %w", syscall.ECONNRESET), criStreamSnapshot{}, background)
		assert.Contains(t, reset.Error(), "streaming connection ended before an upgrade response was observed")
		assert.Contains(t, reset.Error(), "not confirmed started")

		eof := session.classifyStreamFailure(io.EOF, criStreamSnapshot{}, background)
		assert.Contains(t, eof.Error(), "streaming connection ended before an upgrade response was observed")
		assert.Contains(t, eof.Error(), "not replayed")

		generic := session.classifyStreamFailure(fmt.Errorf("unexpected failure at %s", rawURL), criStreamSnapshot{}, background)
		assert.Contains(t, generic.Error(), "streaming request failed before an upgrade response was observed")
		assert.Contains(t, generic.Error(), "[redacted]")
		assert.NotContains(t, generic.Error(), rawURL)
		assert.NotContains(t, generic.Error(), "sentinel")
	})

	t.Run("unsupported protocol sentinel preserves launch evidence", func(t *testing.T) {
		preEstablishment := session.classifyStreamFailure(
			newCRIUnsupportedStreamProtocolError(),
			criStreamSnapshot{},
			background,
		)
		require.ErrorIs(t, preEstablishment, errCRIUnsupportedStreamProtocol)
		assert.Contains(t, preEstablishment.Error(), "V5-V1")
		assert.Contains(t, preEstablishment.Error(), "not confirmed started")
		assert.NotContains(t, preEstablishment.Error(), "outcome is unknown")

		postEstablishment := session.classifyStreamFailure(
			newCRIUnsupportedStreamProtocolError(),
			criStreamSnapshot{observed101: true},
			background,
		)
		require.ErrorIs(t, postEstablishment, errCRIUnsupportedStreamProtocol)
		assert.Contains(t, postEstablishment.Error(), criUnsupportedProtocolReason)
		assert.Contains(t, postEstablishment.Error(), "after the command stream was established")
		assert.Contains(t, postEstablishment.Error(), "the command may have run or may still be running in the shared container and the outcome is unknown")
		assert.Contains(t, postEstablishment.Error(), "inspect the shared workload before deciding whether to retry because retrying may run the command again")
		assert.NotContains(t, postEstablishment.Error(), "not confirmed started")
		assert.NotContains(t, postEstablishment.Error(), "before the command stream was established")

		runtimeErr := session.classifyStreamFailure(
			errors.New("runtime codec failed with unsupported stream protocol version"),
			criStreamSnapshot{established: true, anyOutput: true},
			background,
		)
		require.Error(t, runtimeErr)
		assert.NotErrorIs(t, runtimeErr, errCRIUnsupportedStreamProtocol)
		assert.Contains(t, runtimeErr.Error(), "after the command stream was established")
		assert.Contains(t, runtimeErr.Error(), "outcome is unknown")
		assert.NotContains(t, runtimeErr.Error(), "before the command stream was established")
	})
}
