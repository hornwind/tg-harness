package mcpintegration

import (
	"context"
	"errors"
	"io"
	"testing"

	"github.com/hornwind/tg-harness/tests/unit/mocks"
)

// newFakeConnFactory returns a ConnFactory that hands out the queued fake
// connections in FIFO order (and a fresh zero-value fake once the queue is
// empty). Internal tests inject it where MCPClient will store a ConnFactory.
// A reconnect (Create after queue drained) yields a fresh fake.
//
// This is the internal-test mirror of the external AsFakeConnFactory helper
// in conn_mocks_test.go: both adapt the cycle-safe *mocks.FakeClientConnFactory
// (whose Create takes `any` for the config arg) to the typed ConnFactory
// signature. The internal version is required because internal tests
// (package mcpintegration) cannot import the external _test package.
func newFakeConnFactory(fakes ...*mocks.FakeClientConn) ConnFactory {
	f := mocks.NewFakeClientConnFactory()
	for _, fc := range fakes {
		f.Queue(fc)
	}
	return func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		// FakeClientConnFactory.Create takes `any` for config to avoid an
		// import cycle (mocks cannot import mcpintegration). Pass the typed
		// pointer through; the fake ignores it.
		return f.Create(ctx, name, cfg)
	}
}

// TestNewFakeConnFactoryQueuedFakeProvesBridge guards the internal-test
// bridge for downstream callers. It proves the helper
// compiles, returns a ClientConn, and that a queued fake's programmed
// CallTool error (io.EOF) surfaces through the adapted factory.
func TestNewFakeConnFactoryQueuedFakeProvesBridge(t *testing.T) {
	queued := &mocks.FakeClientConn{CallToolErr: io.EOF}
	factory := newFakeConnFactory(queued)

	ctx := context.Background()
	conn, err := factory(ctx, "srv", nil)
	if err != nil {
		t.Fatalf("factory returned err: %v", err)
	}
	if conn == nil {
		t.Fatal("factory returned nil conn")
	}

	// The conn must be the queued fake; its programmed CallToolErr (io.EOF)
	// must surface verbatim. This proves both the FIFO handout and the
	// ClientConn interface adaptation.
	_, err = conn.CallTool(ctx, "t", nil)
	if !errors.Is(err, io.EOF) {
		t.Fatalf("CallTool err = %v, want io.EOF", err)
	}
}
