package vision

import (
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"net/url"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCheckURLSafety(t *testing.T) {
	tests := []struct {
		name     string
		rawURL   string
		wantErr  bool
		errPart  string // substring the actionable error must contain
		needsDNS bool   // skip under -short (requires DNS resolution)
	}{
		// --- Allowed (no DNS) ---
		{name: "public ipv4 literal allowed", rawURL: "http://8.8.8.8/i.png", wantErr: false},
		{name: "public ipv6 literal allowed", rawURL: "http://[2606:4700:4700::1111]/i.png", wantErr: false},
		{name: "public ipv4 with port allowed", rawURL: "http://8.8.8.8:8080/i.png", wantErr: false},

		// --- Scheme rejection ---
		{name: "scheme ftp rejected", rawURL: "ftp://example.com/i.png", wantErr: true, errPart: "scheme"},
		{name: "scheme file rejected", rawURL: "file:///etc/passwd", wantErr: true, errPart: "scheme"},
		{name: "scheme empty rejected", rawURL: "example.com/i.png", wantErr: true, errPart: "scheme"},
		{name: "scheme data rejected", rawURL: "data:image/png;base64,iVBORw0KGgo=", wantErr: true, errPart: "scheme"},

		// --- Unparseable URL (url.Parse itself returns an error) ---
		{name: "unparseable url rejected", rawURL: "http://[::1", wantErr: true, errPart: "could not be parsed"},

		// --- Userinfo rejection ---
		{name: "userinfo user pass rejected", rawURL: "http://user:pass@8.8.8.8/i.png", wantErr: true, errPart: "credentials"},
		{name: "userinfo user only rejected", rawURL: "http://user@8.8.8.8/i.png", wantErr: true, errPart: "credentials"},

		// --- Empty host ---
		{name: "empty host rejected", rawURL: "http:///path", wantErr: true, errPart: "no host"},
		{name: "http scheme only rejected", rawURL: "http://", wantErr: true, errPart: "no host"},

		// --- Loopback ---
		{name: "loopback v4 blocked", rawURL: "http://127.0.0.1/i.png", wantErr: true, errPart: "127.0.0.1"},
		{name: "loopback v4 high range blocked", rawURL: "http://127.255.255.254/i.png", wantErr: true},
		{name: "loopback v4 with port blocked", rawURL: "http://127.0.0.1:8080/i.png", wantErr: true, errPart: "127.0.0.1"},
		{name: "loopback v6 blocked", rawURL: "http://[::1]/i.png", wantErr: true, errPart: "::1"},

		// --- RFC1918 private ---
		{name: "rfc1918 10/8 blocked", rawURL: "http://10.1.2.3/i.png", wantErr: true, errPart: "private"},
		{name: "rfc1918 172.16/12 blocked", rawURL: "http://172.16.0.1/i.png", wantErr: true},
		{name: "rfc1918 172.31 boundary blocked", rawURL: "http://172.31.255.255/i.png", wantErr: true},
		{name: "rfc1918 192.168/16 blocked", rawURL: "http://192.168.1.1/i.png", wantErr: true},

		// --- Link-local ---
		{name: "link-local v4 blocked", rawURL: "http://169.254.0.1/i.png", wantErr: true},
		{name: "link-local v6 blocked", rawURL: "http://[fe80::1]/i.png", wantErr: true},
		{name: "link-local v6 zoned blocked", rawURL: "http://[fe80::1%25eth0]/i.png", wantErr: true},

		// --- Multicast ---
		{name: "multicast v4 blocked", rawURL: "http://224.0.0.1/i.png", wantErr: true},
		{name: "multicast v6 blocked", rawURL: "http://[ff02::1]/i.png", wantErr: true},

		// --- Unspecified ---
		{name: "unspecified v4 blocked", rawURL: "http://0.0.0.0/i.png", wantErr: true},
		{name: "unspecified v6 blocked", rawURL: "http://[::]/i.png", wantErr: true},

		// --- Other reserved ranges ---
		{name: "this-network 0/8 blocked", rawURL: "http://0.1.2.3/i.png", wantErr: true},
		{name: "cgnat 100.64/10 blocked", rawURL: "http://100.64.0.1/i.png", wantErr: true},
		{name: "ietf protocol 192.0.0/24 blocked", rawURL: "http://192.0.0.1/i.png", wantErr: true},
		{name: "benchmark 198.18/15 blocked", rawURL: "http://198.18.0.1/i.png", wantErr: true},
		{name: "benchmark 198.19 boundary blocked", rawURL: "http://198.19.255.255/i.png", wantErr: true},
		{name: "reserved class-e 240/4 blocked", rawURL: "http://240.0.0.1/i.png", wantErr: true},
		{name: "ipv6 ula fc00::/7 blocked", rawURL: "http://[fd00::1]/i.png", wantErr: true},

		// --- Metadata IPs (belt-and-braces) ---
		{name: "aws metadata ip blocked", rawURL: "http://169.254.169.254/latest/meta-data", wantErr: true, errPart: "metadata"},
		{name: "ecs metadata ip blocked", rawURL: "http://169.254.170.2/v2/metadata", wantErr: true, errPart: "metadata"},
		{name: "ecs metadata v6 ip blocked", rawURL: "http://[fd00:ec2::254]/v2/metadata", wantErr: true, errPart: "metadata"},

		// --- Metadata hosts (by name, before DNS) ---
		{name: "gcp metadata host blocked", rawURL: "http://metadata.google.internal/", wantErr: true, errPart: "metadata"},
		{name: "gcp metadata goog blocked", rawURL: "http://metadata.goog/", wantErr: true, errPart: "metadata"},
		{name: "gcp metadata host trailing dot blocked", rawURL: "http://metadata.google.internal./", wantErr: true, errPart: "metadata"},
		{name: "gcp metadata host uppercase blocked", rawURL: "http://METADATA.GOOG/", wantErr: true, errPart: "metadata"},

		// --- IPv4-mapped IPv6 (must not escape IPv4 ranges) ---
		{name: "ipv4-mapped ipv6 loopback blocked", rawURL: "http://[::ffff:127.0.0.1]/i.png", wantErr: true},
		{name: "ipv4-mapped ipv6 metadata blocked", rawURL: "http://[::ffff:169.254.169.254]/i.png", wantErr: true, errPart: "metadata"},
		{name: "ipv4-mapped ipv6 rfc1918 blocked", rawURL: "http://[::ffff:10.0.0.1]/i.png", wantErr: true},

		// --- Non-dotted numeric IP notation (fail-closed via DNS path) ---
		{name: "non-dotted numeric ip fail-closed", rawURL: "http://2852039166/i.png", wantErr: true, needsDNS: true},

		// --- DNS failure: the error must name the unresolvable host ---
		{name: "dns failure names host", rawURL: "http://vision-audit-unresolvable.invalid/i.png", wantErr: true, errPart: "vision-audit-unresolvable.invalid", needsDNS: true},

		// --- DNS-dependent ---
		{name: "public dns name allowed", rawURL: "https://example.com/i.png", wantErr: false, needsDNS: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.needsDNS && testing.Short() {
				t.Skip("requires DNS resolution; skipped in -short mode")
			}
			err := checkURLSafety(tt.rawURL)
			if tt.wantErr {
				require.Error(t, err, "expected rejection for URL %q", tt.rawURL)
				if tt.errPart != "" {
					assert.Contains(t, err.Error(), tt.errPart,
						"error for URL %q should mention %q", tt.rawURL, tt.errPart)
				}
			} else {
				assert.NoError(t, err, "expected allow for URL %q", tt.rawURL)
			}
		})
	}
}

func TestSSRFBlockedIPReason(t *testing.T) {
	tests := []struct {
		name string
		ip   string
		want string // expected substring in reason; empty means allowed
	}{
		// --- Allowed ---
		{name: "public v4 allowed", ip: "8.8.8.8", want: ""},
		{name: "public v6 allowed", ip: "2606:4700:4700::1111", want: ""},
		{name: "public v4 not in any blocked range", ip: "172.32.0.1", want: ""},

		// --- Loopback ---
		{name: "loopback v4", ip: "127.0.0.1", want: "loopback"},
		{name: "loopback v4 high", ip: "127.255.255.254", want: "loopback"},
		{name: "loopback v6", ip: "::1", want: "loopback"},

		// --- RFC1918 ---
		{name: "private 10/8", ip: "10.0.0.1", want: "RFC1918"},
		{name: "private 172.16/12 low boundary", ip: "172.16.0.0", want: "RFC1918"},
		{name: "private 172.31/12 high boundary", ip: "172.31.255.255", want: "RFC1918"},
		{name: "private 172.32 just outside allowed", ip: "172.32.0.1", want: ""},
		{name: "private 192.168/16", ip: "192.168.1.1", want: "RFC1918"},

		// --- Link-local ---
		{name: "link-local v4", ip: "169.254.0.1", want: "link-local"},
		{name: "link-local v6", ip: "fe80::1", want: "link-local"},

		// --- Multicast ---
		{name: "multicast v4", ip: "224.0.0.1", want: "multicast"},
		{name: "multicast v6", ip: "ff02::1", want: "multicast"},

		// --- Unspecified ---
		{name: "unspecified v4", ip: "0.0.0.0", want: "unspecified"},
		{name: "unspecified v6", ip: "::", want: "unspecified"},

		// --- Other reserved ---
		{name: "this-network 0/8", ip: "0.1.2.3", want: "this-network"},
		{name: "cgnat", ip: "100.64.0.1", want: "CGNAT"},
		{name: "ietf protocol", ip: "192.0.0.1", want: "IETF"},
		{name: "benchmark", ip: "198.18.0.1", want: "benchmark"},
		{name: "reserved class-e", ip: "240.0.0.1", want: "class-E"},
		{name: "ipv6 ula", ip: "fd00::1", want: "unique-local"},

		// --- Metadata IPs ---
		{name: "aws metadata ip", ip: "169.254.169.254", want: "metadata"},
		{name: "ecs metadata ip", ip: "169.254.170.2", want: "metadata"},
		{name: "ecs metadata v6", ip: "fd00:ec2::254", want: "metadata"},

		// --- IPv4-mapped IPv6 (Unmap required) ---
		{name: "mapped loopback", ip: "::ffff:127.0.0.1", want: "loopback"},
		{name: "mapped metadata", ip: "::ffff:169.254.169.254", want: "metadata"},
		{name: "mapped rfc1918", ip: "::ffff:10.0.0.1", want: "RFC1918"},
		{name: "mapped link-local", ip: "::ffff:169.254.0.1", want: "link-local"},
		{name: "mapped public allowed", ip: "::ffff:8.8.8.8", want: ""},

		// --- Zoned addresses (WithZone required) ---
		{name: "zoned link-local", ip: "fe80::1%eth0", want: "link-local"},
		{name: "zoned loopback mapped", ip: "::ffff:127.0.0.1%eth0", want: "loopback"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ip := netip.MustParseAddr(tt.ip)
			got := blockedIPReason(ip)
			if tt.want == "" {
				assert.Empty(t, got, "expected IP %s to be allowed (no block reason)", tt.ip)
			} else {
				assert.Contains(t, got, tt.want,
					"expected reason for IP %s to contain %q, got %q", tt.ip, tt.want, got)
			}
		})
	}
}

// withPermissiveGuard swaps checkURLSafety for an always-allow fake and
// restores the real guard on test cleanup. httptest servers bind to loopback,
// which the real guard blocks, so plain fetch tests need the swap.
func withPermissiveGuard(t *testing.T) {
	t.Helper()
	orig := checkURLSafety
	checkURLSafety = func(string) error { return nil }
	t.Cleanup(func() { checkURLSafety = orig })
}

// withTinyBackoff shrinks retryBackoff so retry tests do not sleep for real
// seconds. Restored on cleanup.
func withTinyBackoff(t *testing.T) {
	t.Helper()
	orig := retryBackoff
	retryBackoff = 1 * time.Millisecond
	t.Cleanup(func() { retryBackoff = orig })
}

// roundTripFunc adapts a function into an http.RoundTripper for tests.
type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestFetchImageFromURL_StatusClasses(t *testing.T) {
	withPermissiveGuard(t)
	withTinyBackoff(t)

	tests := []struct {
		name        string
		handler     http.HandlerFunc
		wantErr     bool
		wantBody    []byte
		wantCT      string
		wantHits    int32
		errContains []string
		timeout     time.Duration
	}{
		{
			name: "200 success returns exact bytes and content type",
			handler: func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "image/png")
				_, err := fmt.Fprint(w, "PNGDATA")
				assert.NoError(t, err)
			},
			wantBody: []byte("PNGDATA"),
			wantCT:   "image/png",
			wantHits: 1,
			timeout:  5 * time.Second,
		},
		{
			name: "403 fail fast single attempt",
			handler: func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusForbidden)
			},
			wantErr:     true,
			wantHits:    1,
			errContains: []string{"403"},
			timeout:     5 * time.Second,
		},
		{
			name: "404 fail fast single attempt",
			handler: func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusNotFound)
			},
			wantErr:     true,
			wantHits:    1,
			errContains: []string{"404"},
			timeout:     5 * time.Second,
		},
		{
			name: "429 retried three times then exhaustion error",
			handler: func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Retry-After", "1")
				w.WriteHeader(http.StatusTooManyRequests)
			},
			wantErr:     true,
			wantHits:    3,
			errContains: []string{"429", "after 3 attempts", "Try again later"},
			timeout:     5 * time.Second,
		},
		{
			name: "500 retried three times then exhaustion error",
			handler: func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusInternalServerError)
			},
			wantErr:     true,
			wantHits:    3,
			errContains: []string{"500", "after 3 attempts", "Try again later"},
			timeout:     5 * time.Second,
		},
		{
			name: "transport timeout retried three times",
			handler: func(w http.ResponseWriter, r *http.Request) {
				<-r.Context().Done()
			},
			wantErr:     true,
			wantHits:    3,
			errContains: []string{"transport error", "50ms", "Try again later"},
			timeout:     50 * time.Millisecond,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var hits atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				hits.Add(1)
				tt.handler(w, r)
			}))
			t.Cleanup(srv.Close)

			body, ct, err := FetchImageFromURL(srv.URL, "VisionTool/1.0", tt.timeout)

			assert.Equal(t, tt.wantHits, hits.Load(), "server hit count mismatch")
			if tt.wantErr {
				require.Error(t, err)
				for _, sub := range tt.errContains {
					assert.Contains(t, err.Error(), sub)
				}
			} else {
				require.NoError(t, err)
				assert.Equal(t, tt.wantBody, body)
				assert.Equal(t, tt.wantCT, ct)
			}
		})
	}
}

func TestFetchImageFromURL_ContentLengthAbort(t *testing.T) {
	withPermissiveGuard(t)

	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		// Declare a Content-Length far above the cap so OnResponseHeaders
		// aborts before the body is read.
		w.Header().Set("Content-Length", strconv.Itoa(200*1024*1024))
		w.Header().Set("Content-Type", "image/png")
		w.WriteHeader(200)
	}))
	t.Cleanup(srv.Close)

	_, _, err := FetchImageFromURL(srv.URL, "VisionTool/1.0", 5*time.Second)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "cap")
	assert.Contains(t, err.Error(), "aborted")
	assert.Contains(t, err.Error(), "50 MB", "cap abort must name the 50 MB cap size")
	assert.Contains(t, err.Error(), "before", "cap abort must state it was aborted before the body read")
	assert.Equal(t, int32(1), hits.Load(), "cap abort must not be retried")
}

func TestFetchImageFromURL_BodyTruncation(t *testing.T) {
	withPermissiveGuard(t)

	origCap := maxDownloadBytes
	maxDownloadBytes = 1024
	t.Cleanup(func() { maxDownloadBytes = origCap })

	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "image/png")
		// Write exactly cap bytes. Content-Length auto-set to cap, which
		// does NOT trigger the pre-abort gate (cap > cap is false). The
		// post-read gate catches len(body) >= cap.
		_, err := w.Write(make([]byte, maxDownloadBytes))
		assert.NoError(t, err)
	}))
	t.Cleanup(srv.Close)

	_, _, err := FetchImageFromURL(srv.URL, "VisionTool/1.0", 5*time.Second)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "truncated")
	assert.Equal(t, int32(1), hits.Load(), "truncation must not be retried")
}

func TestFetchImageFromURL_RedirectRevalidation(t *testing.T) {
	withTinyBackoff(t)

	srvB := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("server B handler should never be reached; redirect must be blocked")
	}))
	t.Cleanup(srvB.Close)

	srvA := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, srvB.URL, http.StatusFound)
	}))
	t.Cleanup(srvA.Close)

	// Guard permits the initial URL (server A) and denies the redirect
	// target (server B).
	srvAURL, err := url.Parse(srvA.URL)
	require.NoError(t, err)
	srvAHost := srvAURL.Host

	orig := checkURLSafety
	checkURLSafety = func(rawURL string) error {
		u, pErr := url.Parse(rawURL)
		if pErr != nil {
			return fmt.Errorf("blocked redirect target")
		}
		if u.Host == srvAHost {
			return nil
		}
		return fmt.Errorf("blocked redirect target")
	}
	t.Cleanup(func() { checkURLSafety = orig })

	srvBURL, err := url.Parse(srvB.URL)
	require.NoError(t, err)
	srvBHost := srvBURL.Hostname()

	_, _, err = FetchImageFromURL(srvA.URL, "VisionTool/1.0", 5*time.Second)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "redirected to")
	assert.Contains(t, err.Error(), "blocked")
	assert.Contains(t, err.Error(), srvBHost)
}

func TestFetchImageFromURL_HopCap(t *testing.T) {
	withPermissiveGuard(t)
	withTinyBackoff(t)

	var hops atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		next := hops.Add(1)
		http.Redirect(w, r, fmt.Sprintf("/hop/%d", next), http.StatusFound)
	}))
	t.Cleanup(srv.Close)

	_, _, err := FetchImageFromURL(srv.URL, "VisionTool/1.0", 5*time.Second)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "redirect")
	assert.Contains(t, err.Error(), "maximum of 10 redirects",
		"hop cap error must name the 10-hop limit")
	assert.GreaterOrEqual(t, hops.Load(), int32(maxRedirectHops),
		"should follow close to the hop cap before aborting")
}

func TestFetchImageFromURL_RequestInspection(t *testing.T) {
	withPermissiveGuard(t)

	var gotAE, gotUA string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAE = r.Header.Get("Accept-Encoding")
		gotUA = r.Header.Get("User-Agent")
		w.Header().Set("Content-Type", "image/png")
		_, err := fmt.Fprint(w, "ok")
		assert.NoError(t, err)
	}))
	t.Cleanup(srv.Close)

	_, _, err := FetchImageFromURL(srv.URL, "VisionTool/1.0", 5*time.Second)
	require.NoError(t, err)
	assert.Equal(t, "identity", gotAE, "Accept-Encoding must be identity")
	assert.Equal(t, "VisionTool/1.0", gotUA, "configured user-agent must be sent")
}

func TestFetchImageFromURL_RealGuardPreFlight(t *testing.T) {
	withTinyBackoff(t)

	// Do NOT swap checkURLSafety: use the REAL guard. 8.8.8.8 is a public IP
	// and passes the pre-flight. The sentinel transport then fails
	// immediately so no real dial or DNS lookup occurs.
	sentinel := errors.New("sentinel-transport-error")
	orig := newFetchTransport
	newFetchTransport = func() http.RoundTripper {
		return roundTripFunc(func(*http.Request) (*http.Response, error) {
			return nil, sentinel
		})
	}
	t.Cleanup(func() { newFetchTransport = orig })

	_, _, err := FetchImageFromURL("http://8.8.8.8/", "VisionTool/1.0", 5*time.Second)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "8.8.8.8", "error must name the host")
	assert.Contains(t, err.Error(), "sentinel-transport-error",
		"transport sentinel must propagate, proving no real dial happened")
}
