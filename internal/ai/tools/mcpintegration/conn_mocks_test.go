package mcpintegration_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/tools/mcpintegration"
	"github.com/hornwind/tg-harness/tests/unit/mocks"
	"github.com/mark3labs/mcp-go/mcp"
)

// AsFakeConnFactory adapts a *mocks.FakeClientConnFactory to
// mcpintegration.ConnFactory. It is defined here (in the external test
// package) rather than as a method on the fake because the mocks
// package cannot import mcpintegration without forming an import cycle
// (mcpintegration's internal tests import mocks). Downstream task
// tests that need to inject the fake as a ConnFactory can reuse this
// helper by importing the mcpintegration_test package, or replicate
// the one-line closure.
//
// Compile-time assertion that the result is assignable to ConnFactory.
var _ mcpintegration.ConnFactory = AsFakeConnFactory(nil)

func AsFakeConnFactory(f *mocks.FakeClientConnFactory) mcpintegration.ConnFactory {
	return func(ctx context.Context, name string, config *mcpintegration.MCPServerConfig) (mcpintegration.ClientConn, error) {
		c, err := f.Create(ctx, name, config)
		if err != nil {
			return nil, err
		}
		return c, nil
	}
}

// TestFakeClientConnSatisfiesClientConn mirrors the contract for the
// fake used in downstream reconnect/deadline tests.
func TestFakeClientConnSatisfiesClientConn(t *testing.T) {
	var c mcpintegration.ClientConn = &mocks.FakeClientConn{}
	if fmt.Sprintf("%T", c) != "*mocks.FakeClientConn" {
		t.Fatalf("FakeClientConn does not satisfy ClientConn: got %T", c)
	}
}

// TestFakeClientConnRecordsCalls verifies the recording fields update on
// each method invocation.
func TestFakeClientConnRecordsCalls(t *testing.T) {
	fc := &mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("ok", false),
		Tools: []mcp.Tool{
			mocks.CreateMockTool("t1", "desc"),
		},
	}
	ctx := context.Background()

	if _, err := fc.CallTool(ctx, "t1", map[string]any{"x": 1}); err != nil {
		t.Fatalf("unexpected CallTool err: %v", err)
	}
	if _, err := fc.ListTools(ctx); err != nil {
		t.Fatalf("unexpected ListTools err: %v", err)
	}
	if err := fc.Close(ctx); err != nil {
		t.Fatalf("unexpected Close err: %v", err)
	}

	callTool, listTools, closeN := fc.Snapshot()
	if callTool != 1 {
		t.Errorf("CallToolCalls = %d, want 1", callTool)
	}
	if listTools != 1 {
		t.Errorf("ListToolsCalls = %d, want 1", listTools)
	}
	if closeN != 1 {
		t.Errorf("CloseCalls = %d, want 1", closeN)
	}
}

// TestFakeClientConnProgrammedErrors covers the down-signal /
// non-down-error / timeout return paths that later tasks rely on.
func TestFakeClientConnProgrammedErrors(t *testing.T) {
	ctx := context.Background()

	// Down-signal: io.EOF mirrors a dead stdio pipe.
	down := &mocks.FakeClientConn{CallToolErr: io.EOF, ListToolsErr: io.EOF}
	if _, err := down.CallTool(ctx, "t", nil); !errors.Is(err, io.EOF) {
		t.Errorf("down-signal CallTool: got %v, want io.EOF", err)
	}
	if _, err := down.ListTools(ctx); !errors.Is(err, io.EOF) {
		t.Errorf("down-signal ListTools: got %v, want io.EOF", err)
	}

	// Non-down error.
	sentinel := errors.New("boom")
	nondown := &mocks.FakeClientConn{CallToolErr: sentinel, ListToolsErr: sentinel}
	if _, err := nondown.CallTool(ctx, "t", nil); !errors.Is(err, sentinel) {
		t.Errorf("non-down CallTool: got %v, want sentinel", err)
	}

	// Timeout propagation from a cancelled context.
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	hang := &mocks.FakeClientConn{BlockDuration: 5 * time.Second}
	if _, err := hang.CallTool(cancelled, "t", nil); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled CallTool: got %v, want context.Canceled", err)
	}
}

// TestFakeClientConnFactoryQueue verifies the factory hands out queued
// instances in FIFO order and records them for reconnect assertions.
func TestFakeClientConnFactoryQueue(t *testing.T) {
	factory := mocks.NewFakeClientConnFactory()

	healed := mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("healed", false),
	}
	factory.Queue(&healed)

	ctx := context.Background()
	got, err := factory.Create(ctx, "srv", nil)
	if err != nil {
		t.Fatalf("Create returned err: %v", err)
	}
	if got.CallToolResult == nil || len(got.CallToolResult.Content) == 0 {
		t.Fatal("queued fake not returned")
	}

	// Second call when queue empty returns a fresh zero-value instance.
	fresh, err := factory.Create(ctx, "srv", nil)
	if err != nil {
		t.Fatalf("second Create returned err: %v", err)
	}
	if fresh.CallToolResult != nil {
		t.Errorf("expected fresh zero-value fake, got programmed result")
	}

	created := factory.Created()
	if len(created) != 2 {
		t.Errorf("Created() len = %d, want 2", len(created))
	}
}

// TestAsFakeConnFactory verifies the adapter wraps the fake factory as
// a ConnFactory that downstream callers can inject into
// MCPClient.
func TestAsFakeConnFactory(t *testing.T) {
	factory := mocks.NewFakeClientConnFactory()
	healed := mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("healed", false),
	}
	factory.Queue(&healed)

	cf := AsFakeConnFactory(factory)
	ctx := context.Background()
	conn, err := cf(ctx, "srv", nil)
	if err != nil {
		t.Fatalf("AsFakeConnFactory returned err: %v", err)
	}
	if conn == nil {
		t.Fatal("AsFakeConnFactory returned nil conn")
	}
}
