package mcpintegration

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"

	"github.com/mark3labs/mcp-go/client"
	"github.com/mark3labs/mcp-go/client/transport"
	"github.com/mark3labs/mcp-go/mcp"
)

// modernHTTP prevents SDK initialization from falling back to an older wire protocol.
type modernHTTP struct{}

func (modernHTTP) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Header.Get("MCP-Protocol-Version") != mcp.ProtocolVersion20260728 {
		return nil, fmt.Errorf("remote MCP requires protocol 2026-07-28")
	}
	resp, err := http.DefaultTransport.RoundTrip(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 {
		_ = resp.Body.Close()
		return nil, &remoteHTTPStatus{code: resp.StatusCode}
	}
	return resp, nil
}

func newHTTPConn(ctx context.Context, _ string, cfg *MCPServerConfig) (ClientConn, error) {
	headers := map[string]string{}
	if cfg.Token != "" {
		headers["Authorization"] = "Bearer " + cfg.Token
	}
	tr, err := transport.NewStreamableHTTP(cfg.URL,
		transport.WithHTTPHeaders(headers),
		// SDK parser errors can contain untrusted response data.
		transport.WithHTTPLogger(slog.New(slog.DiscardHandler)),
		transport.WithHTTPBasicClient(&http.Client{Transport: modernHTTP{}, CheckRedirect: func(_ *http.Request, _ []*http.Request) error { return http.ErrUseLastResponse }}))
	if err != nil {
		return nil, fmt.Errorf("invalid remote MCP endpoint")
	}
	c := client.NewClient(tr, client.WithProtocolVersion(mcp.ProtocolVersion20260728), client.WithDiscoverTimeout(-1))
	if err := c.Start(ctx); err != nil {
		_ = c.Close()
		return nil, safeHTTPError(err)
	}
	setupCtx, cancel := context.WithTimeout(ctx, cfg.GetTimeout())
	defer cancel()
	result, err := c.Initialize(setupCtx, mcp.InitializeRequest{Params: mcp.InitializeParams{ProtocolVersion: mcp.ProtocolVersion20260728, ClientInfo: mcp.Implementation{Name: "tg-harness", Version: "1.0.0"}}})
	if err != nil {
		_ = c.Close()
		return nil, safeHTTPError(err)
	}
	if result.ProtocolVersion != mcp.ProtocolVersion20260728 {
		_ = c.Close()
		return nil, fmt.Errorf("remote MCP requires protocol 2026-07-28")
	}
	return &httpConn{stdioConn: stdioConn{client: c}}, nil
}

type httpConn struct{ stdioConn }

func (h *httpConn) CallTool(ctx context.Context, name string, args map[string]any) (*mcp.CallToolResult, error) {
	result, err := h.stdioConn.CallTool(ctx, name, args)
	return result, safeHTTPError(err)
}
func (h *httpConn) ListTools(ctx context.Context) ([]mcp.Tool, error) {
	result, err := h.stdioConn.ListTools(ctx)
	return result, safeHTTPError(err)
}

type remoteHTTPStatus struct{ code int }

func (e *remoteHTTPStatus) Error() string { return fmt.Sprintf("remote MCP returned HTTP %d", e.code) }

func safeHTTPError(err error) error {
	if err == nil {
		return nil
	}
	message := "remote MCP request failed"
	if status, ok := errors.AsType[*remoteHTTPStatus](err); ok {
		message = status.Error()
	}
	if errors.Is(err, context.DeadlineExceeded) {
		message = "remote MCP request timed out"
	}
	if errors.Is(err, context.Canceled) {
		message = "remote MCP request canceled"
	}
	return &translatedTransportError{message: message, cause: err}
}
