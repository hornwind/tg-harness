package mcpintegration

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestRemoteMCPModern(t *testing.T) {
	for _, sse := range []bool{false, true} {
		t.Run(fmt.Sprint(sse), func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				require.Equal(t, "POST", r.Method)
				require.Equal(t, "2026-07-28", r.Header.Get("MCP-Protocol-Version"))
				require.Empty(t, r.Header.Get("Mcp-Session-Id"))
				var req struct {
					ID     any            `json:"id"`
					Method string         `json:"method"`
					Params map[string]any `json:"params"`
				}
				require.NoError(t, json.NewDecoder(r.Body).Decode(&req))
				require.Equal(t, req.Method, r.Header.Get("Mcp-Method"))
				meta, ok := req.Params["_meta"].(map[string]any)
				require.True(t, ok)
				require.Equal(t, "2026-07-28", meta["io.modelcontextprotocol/protocolVersion"])
				var result any
				switch req.Method {
				case "server/discover":
					result = map[string]any{"supportedVersions": []string{"2026-07-28"}, "capabilities": map[string]any{"tools": map[string]any{}}}
				case "tools/list":
					result = map[string]any{"tools": []any{map[string]any{"name": "echo", "inputSchema": map[string]any{"type": "object"}}}}
				case "tools/call":
					calls.Add(1)
					require.Equal(t, "echo", r.Header.Get("Mcp-Name"))
					result = map[string]any{"content": []any{map[string]any{"type": "text", "text": "ok"}}}
				default:
					t.Errorf("unexpected method %s", req.Method)
				}
				data, err := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": req.ID, "result": result})
				require.NoError(t, err)
				if sse {
					w.Header().Set("Content-Type", "text/event-stream")
					fmt.Fprintf(w, "event: message\ndata: %s\n\n", data)
				} else {
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write(data)
				}
			}))
			defer server.Close()
			c, err := NewMCPClient("remote", &MCPServerConfig{URL: server.URL})
			require.NoError(t, err)
			t.Cleanup(func() { _ = c.Disconnect() })
			tools, err := c.ListTools(t.Context())
			require.NoError(t, err)
			require.Len(t, tools, 1)
			result, err := c.CallTool(t.Context(), "echo", nil)
			require.NoError(t, err)
			require.Len(t, result.Content, 1)
			require.EqualValues(t, 1, calls.Load())
		})
	}
}

func TestRemoteMCPRejectsRedirectAndSecrets(t *testing.T) {
	var destinationCalls atomic.Int32
	destination := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { destinationCalls.Add(1) }))
	defer destination.Close()
	for _, status := range []int{http.StatusFound, http.StatusInternalServerError, http.StatusNotFound} {
		t.Run(fmt.Sprint(status), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Location", destination.URL)
				w.WriteHeader(status)
				fmt.Fprint(w, "upstream-secret")
			}))
			defer server.Close()
			c, err := NewMCPClient("remote", &MCPServerConfig{URL: server.URL})
			require.NoError(t, err)
			_, err = c.ListTools(t.Context())
			require.Error(t, err)
			require.NotContains(t, err.Error(), "upstream-secret")
			require.Zero(t, destinationCalls.Load())
		})
	}
}

func TestRemoteMCPToken(t *testing.T) {
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.Equal(t, "Bearer supplied-token", r.Header.Get("Authorization"))
		var req struct {
			ID     any    `json:"id"`
			Method string `json:"method"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&req))
		w.Header().Set("Content-Type", "application/json")
		result := any(map[string]any{"supportedVersions": []string{"2026-07-28"}, "capabilities": map[string]any{}})
		if req.Method == "tools/list" {
			result = map[string]any{"tools": []any{}}
		}
		require.NoError(t, json.NewEncoder(w).Encode(map[string]any{"jsonrpc": "2.0", "id": req.ID, "result": result}))
	}))
	defer server.Close()
	previous := http.DefaultTransport
	http.DefaultTransport = server.Client().Transport
	defer func() { http.DefaultTransport = previous }()
	c, err := NewMCPClient("remote", &MCPServerConfig{URL: server.URL, Token: "supplied-token"})
	require.NoError(t, err)
	defer c.Disconnect()
	_, err = c.ListTools(t.Context())
	require.NoError(t, err)
}

func TestRemoteMCPConfigValidation(t *testing.T) {
	for _, cfg := range []*MCPServerConfig{
		{URL: "https://example.com", Command: "cmd"},
		{URL: "http://example.com", Token: "secret"},
		{URL: "https://user:secret@example.com"},
		{URL: "https://example.com?access_token=secret"},
		{URL: "https://example.com#fragment"},
		{URL: "https://example.com", Token: "secret\r\nX: value"},
		{URL: "https://example.com", Args: []string{"ignored"}},
	} {
		require.Error(t, cfg.Validate())
	}
	require.NoError(t, (&MCPServerConfig{URL: "https://example.com?tenant=example", Token: "supplied-token"}).Validate())
}

func TestRemoteMCPTimeoutAnd404KeepClient(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			ID     any    `json:"id"`
			Method string `json:"method"`
			Params struct {
				Name string `json:"name"`
			} `json:"params"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&req))
		if req.Method == "tools/call" {
			calls.Add(1)
			if req.Params.Name == "slow" {
				<-r.Context().Done()
				return
			}
			if req.Params.Name == "missing" {
				w.WriteHeader(http.StatusNotFound)
				fmt.Fprint(w, "secret-response")
				return
			}
		}
		result := any(map[string]any{"content": []any{}})
		if req.Method == "server/discover" {
			result = map[string]any{"supportedVersions": []string{"2026-07-28"}, "capabilities": map[string]any{}}
		}
		w.Header().Set("Content-Type", "application/json")
		require.NoError(t, json.NewEncoder(w).Encode(map[string]any{"jsonrpc": "2.0", "id": req.ID, "result": result}))
	}))
	defer server.Close()
	c, err := NewMCPClient("remote", &MCPServerConfig{URL: server.URL, Timeout: 100 * time.Millisecond})
	require.NoError(t, err)
	require.NoError(t, c.Connect(t.Context()))
	defer c.Disconnect()
	done := make(chan error, 1)
	go func() { _, err := c.CallTool(t.Context(), "slow", nil); done <- err }()
	_, err = c.CallTool(t.Context(), "fast", nil)
	require.NoError(t, err)
	require.ErrorIs(t, <-done, context.DeadlineExceeded)
	_, err = c.CallTool(t.Context(), "missing", nil)
	require.Error(t, err)
	require.NotContains(t, err.Error(), "secret-response")
	_, err = c.CallTool(t.Context(), "fast", nil)
	require.NoError(t, err)
	require.EqualValues(t, 4, calls.Load())
	require.True(t, c.Connected.Load())
}

func TestRemoteMCPSSEParserDoesNotLogResponse(t *testing.T) {
	var logs bytes.Buffer
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logs, nil)))
	defer slog.SetDefault(previous)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			ID     any    `json:"id"`
			Method string `json:"method"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&req))
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":{\"token\":\"fixture-bearer-secret\",\"body\":\"private-upstream-body\"}}\n\n")
		result := any(map[string]any{"supportedVersions": []string{"2026-07-28"}, "capabilities": map[string]any{}})
		if req.Method == "tools/list" {
			result = map[string]any{"tools": []any{}}
		}
		data, err := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": req.ID, "result": result})
		require.NoError(t, err)
		fmt.Fprintf(w, "event: message\ndata: %s\n\n", data)
	}))
	defer server.Close()
	c, err := NewMCPClient("remote", &MCPServerConfig{URL: server.URL})
	require.NoError(t, err)
	defer c.Disconnect()
	_, err = c.ListTools(t.Context())
	require.NoError(t, err)
	require.NotContains(t, logs.String(), "fixture-bearer-secret")
	require.NotContains(t, logs.String(), "private-upstream-body")
}
