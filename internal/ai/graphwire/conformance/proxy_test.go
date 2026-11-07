package conformance

import (
	"fmt"
	"io"
	"net"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// A controlled TCP proxy for acknowledgement-loss faults. It dials the pinned
// upstream and pipes both directions, and can cut the client side at a chosen
// forwarded-write boundary so the server finishes a commit the client will
// never see acknowledged.
//
// Bolt parameter encoding is binary, so faults are keyed on observable
// boundaries rather than byte matching. The proxy guarantees exactly this:
// the fault fires after the Nth client-to-server chunk reaches the upstream,
// both sockets are then closed, and the reply never reaches the client.
// Which semantic statement that chunk carries is NOT guaranteed; a caller
// that needs a specific boundary must measure the forwarded-write count of
// the identical operation through a transparent proxy first and then assert
// on server-side mutation counts taken through the observation client. Every
// fault case therefore records four things: the instrument, the trigger
// point, the client-observed outcome and the server mutation delta.

// proxyFault names the fault a proxy applies.
type proxyFault int

const (
	// proxyPassive forwards both directions untouched; it exists so a test
	// can prove the client survives the proxy itself before any fault is
	// injected.
	proxyPassive proxyFault = iota
	// proxySeverAfterForward forwards the Nth client-to-server write and
	// then drops both connections without delivering the server's reply:
	// the server completed the work, the client never learns it did.
	proxySeverAfterForward
	// proxyHalfCloseAfterForward forwards the Nth client-to-server write and
	// then half-closes the server-to-client direction, so the client sees a
	// clean end of stream instead of a reset.
	proxyHalfCloseAfterForward
	// proxyDelayUpstream holds every server-to-client chunk for a fixed
	// delay, which is how a caller deadline is made to expire mid-request.
	proxyDelayUpstream
)

// String names the fault for run records.
func (f proxyFault) String() string {
	switch f {
	case proxyPassive:
		return "passive"
	case proxySeverAfterForward:
		return "sever-after-forward"
	case proxyHalfCloseAfterForward:
		return "half-close-after-forward"
	case proxyDelayUpstream:
		return "delay-upstream"
	default:
		return fmt.Sprintf("proxyFault(%d)", int(f))
	}
}

// proxyConfig is one proxy's fault script. after is ignored by the passive and
// delay faults; delay is ignored by the others.
type proxyConfig struct {
	fault proxyFault
	after int
	delay time.Duration
}

// faultProxy is a listening proxy in front of one upstream address.
type faultProxy struct {
	upstream string
	cfg      proxyConfig

	listener net.Listener
	wg       sync.WaitGroup
	closer   sync.Once

	mu    sync.Mutex
	conns map[net.Conn]struct{}

	accepted  atomic.Int64
	forwarded atomic.Int64
}

// startFaultProxy listens on a loopback port and forwards to upstream.
func startFaultProxy(t *testing.T, upstream string, cfg proxyConfig) *faultProxy {
	t.Helper()
	if cfg.fault == proxyPassive && cfg.after != 0 {
		t.Fatalf("a passive proxy takes no forward boundary; got after=%d", cfg.after)
	}
	if cfg.fault != proxyPassive && cfg.fault != proxyDelayUpstream && cfg.after <= 0 {
		t.Fatalf("the %s fault needs a positive forward boundary; got after=%d", cfg.fault, cfg.after)
	}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("starting the fault proxy on loopback failed: %v", err)
	}
	proxy := &faultProxy{
		upstream: upstream,
		cfg:      cfg,
		listener: listener,
		conns:    make(map[net.Conn]struct{}),
	}
	proxy.wg.Go(proxy.acceptLoop)
	t.Cleanup(proxy.Close)
	return proxy
}

// Addr is the loopback address the adapter under fault should be pointed at.
func (p *faultProxy) Addr() string { return p.listener.Addr().String() }

// Fault names the injected fault.
func (p *faultProxy) Fault() string { return p.cfg.fault.String() }

// Accepted reports how many client connections the proxy took.
func (p *faultProxy) Accepted() int { return int(p.accepted.Load()) }

// ForwardedWrites reports how many client-to-server chunks reached the
// upstream, which is the boundary count the fault is keyed on.
func (p *faultProxy) ForwardedWrites() int { return int(p.forwarded.Load()) }

// Close stops accepting, drops every live connection and waits for the copy
// loops to exit.
func (p *faultProxy) Close() {
	p.closer.Do(func() {
		_ = p.listener.Close()
		p.mu.Lock()
		for conn := range p.conns {
			_ = conn.Close()
		}
		p.mu.Unlock()
		p.wg.Wait()
	})
}

// track registers a live connection for Close.
func (p *faultProxy) track(conn net.Conn) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.conns[conn] = struct{}{}
}

// untrack removes a closed connection.
func (p *faultProxy) untrack(conn net.Conn) {
	p.mu.Lock()
	defer p.mu.Unlock()
	delete(p.conns, conn)
}

// acceptLoop serves connections until the listener closes.
func (p *faultProxy) acceptLoop() {
	for {
		client, err := p.listener.Accept()
		if err != nil {
			return
		}
		p.accepted.Add(1)
		p.wg.Go(func() { p.serve(client) })
	}
}

// serve pipes one client connection to its own upstream connection.
func (p *faultProxy) serve(client net.Conn) {
	defer p.untrack(client)
	p.track(client)

	upstream, err := net.DialTimeout("tcp", p.upstream, guardDialTimeout)
	if err != nil {
		_ = client.Close()
		return
	}
	defer p.untrack(upstream)
	p.track(upstream)
	defer func() {
		_ = client.Close()
		_ = upstream.Close()
	}()

	done := make(chan struct{}, 2)
	p.wg.Go(func() {
		defer func() { done <- struct{}{} }()
		p.copyClientToServer(client, upstream)
	})
	p.wg.Go(func() {
		defer func() { done <- struct{}{} }()
		p.copyServerToClient(upstream, client)
	})
	<-done
	<-done
}

// copyClientToServer forwards client bytes upstream and applies the
// forward-boundary faults.
func (p *faultProxy) copyClientToServer(client, upstream net.Conn) {
	buffer := make([]byte, 4096)
	for {
		n, err := client.Read(buffer)
		if n > 0 {
			if _, writeErr := upstream.Write(buffer[:n]); writeErr != nil {
				return
			}
			forwarded := p.forwarded.Add(1)
			if int(forwarded) == p.cfg.after {
				switch p.cfg.fault {
				case proxySeverAfterForward:
					// The write reached the server; the reply never reaches
					// the client.
					_ = client.Close()
					_ = upstream.Close()
					return
				case proxyHalfCloseAfterForward:
					if tcp, ok := client.(*net.TCPConn); ok {
						_ = tcp.CloseWrite()
					}
				}
			}
		}
		if err != nil {
			if tcp, ok := upstream.(*net.TCPConn); ok {
				_ = tcp.CloseWrite()
			}
			return
		}
	}
}

// copyServerToClient forwards server bytes back and applies the delay fault.
func (p *faultProxy) copyServerToClient(upstream, client net.Conn) {
	buffer := make([]byte, 4096)
	for {
		n, err := upstream.Read(buffer)
		if n > 0 {
			if p.cfg.fault == proxyDelayUpstream && p.cfg.delay > 0 {
				time.Sleep(p.cfg.delay)
			}
			if _, writeErr := client.Write(buffer[:n]); writeErr != nil {
				return
			}
		}
		if err != nil {
			if tcp, ok := client.(*net.TCPConn); ok {
				_ = tcp.CloseWrite()
			}
			return
		}
	}
}

// startEchoServer is a loopback TCP server that echoes every byte back, used
// to prove the proxy's plumbing without a database server.
func startEchoServer(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("starting the echo server failed: %v", err)
	}
	var wg sync.WaitGroup
	wg.Go(func() {
		for {
			conn, acceptErr := listener.Accept()
			if acceptErr != nil {
				return
			}
			wg.Go(func() {
				defer func() { _ = conn.Close() }()
				_, _ = io.Copy(conn, conn)
			})
		}
	})
	t.Cleanup(func() {
		_ = listener.Close()
		wg.Wait()
	})
	return listener.Addr().String()
}

// TestFaultProxyPassesThrough proves the passive proxy is transparent: bytes
// survive in both directions and the counters observe the traffic.
func TestFaultProxyPassesThrough(t *testing.T) {
	upstream := startEchoServer(t)
	proxy := startFaultProxy(t, upstream, proxyConfig{fault: proxyPassive})

	conn, err := net.DialTimeout("tcp", proxy.Addr(), guardDialTimeout)
	if err != nil {
		t.Fatalf("dialing the proxy failed: %v", err)
	}
	defer func() { _ = conn.Close() }()

	const payload = "ping through the proxy"
	if _, err := conn.Write([]byte(payload)); err != nil {
		t.Fatalf("writing through the proxy failed: %v", err)
	}
	if err := conn.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatalf("setting the read deadline failed: %v", err)
	}
	received := make([]byte, len(payload))
	if _, err := io.ReadFull(conn, received); err != nil {
		t.Fatalf("reading the echo back through the proxy failed: %v", err)
	}
	if string(received) != payload {
		t.Fatalf("the proxy returned %q, want %q", received, payload)
	}
	if proxy.Accepted() != 1 || proxy.ForwardedWrites() != 1 {
		t.Fatalf("the proxy recorded accepted=%d forwarded=%d, want 1 and 1", proxy.Accepted(), proxy.ForwardedWrites())
	}
}

// TestFaultProxySeversAfterForward proves the acknowledgement-loss fault: the
// upstream receives the forwarded write and the client never reads a reply.
func TestFaultProxySeversAfterForward(t *testing.T) {
	upstream := startEchoServer(t)
	proxy := startFaultProxy(t, upstream, proxyConfig{fault: proxySeverAfterForward, after: 1})

	conn, err := net.DialTimeout("tcp", proxy.Addr(), guardDialTimeout)
	if err != nil {
		t.Fatalf("dialing the proxy failed: %v", err)
	}
	defer func() { _ = conn.Close() }()

	if _, err := conn.Write([]byte("commit")); err != nil {
		t.Fatalf("writing the committed statement through the proxy failed: %v", err)
	}
	if err := conn.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatalf("setting the read deadline failed: %v", err)
	}
	buffer := make([]byte, 16)
	n, readErr := conn.Read(buffer)
	if readErr == nil {
		t.Fatalf("the client read %q after the acknowledgement was severed; the fault did not fire", buffer[:n])
	}
	if proxy.ForwardedWrites() != 1 {
		t.Fatalf("the proxy forwarded %d writes before severing, want exactly 1", proxy.ForwardedWrites())
	}
}

// TestFaultProxyHalfClose proves the half-close fault ends the server-to-client
// direction as a clean end of stream instead of a reset.
func TestFaultProxyHalfClose(t *testing.T) {
	upstream := startEchoServer(t)
	proxy := startFaultProxy(t, upstream, proxyConfig{fault: proxyHalfCloseAfterForward, after: 1})

	conn, err := net.DialTimeout("tcp", proxy.Addr(), guardDialTimeout)
	if err != nil {
		t.Fatalf("dialing the proxy failed: %v", err)
	}
	defer func() { _ = conn.Close() }()

	if _, err := conn.Write([]byte("half")); err != nil {
		t.Fatalf("writing through the proxy failed: %v", err)
	}
	if err := conn.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatalf("setting the read deadline failed: %v", err)
	}
	buffer := make([]byte, 8)
	if _, err := conn.Read(buffer); err != io.EOF {
		t.Fatalf("the half-closed direction returned %v, want end of stream", err)
	}
	if proxy.ForwardedWrites() != 1 {
		t.Fatalf("the proxy forwarded %d writes before the half-close, want exactly 1", proxy.ForwardedWrites())
	}
}
