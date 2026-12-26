package vision

import (
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/gocolly/colly/v2"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// blockedRange pairs an IP prefix with a human-readable reason so the
// rejection error tells the caller why the address is blocked.
type blockedRange struct {
	prefix netip.Prefix
	reason string
}

// blockedRanges is the static IP blocklist consulted by blockedIPReason. It
// covers loopback, RFC1918 private, link-local, multicast, unspecified,
// IPv6 unique-local, and other reserved/infrastructure ranges that must never
// be reachable from an LLM-supplied image URL. Order matters only for reason
// specificity: more specific ranges (0.0.0.0/32) precede broader ones
// (0.0.0.0/8) so the reported reason is the most informative match.
var blockedRanges = []blockedRange{
	{netip.MustParsePrefix("127.0.0.0/8"), "loopback address"},
	{netip.MustParsePrefix("::1/128"), "loopback address"},
	{netip.MustParsePrefix("10.0.0.0/8"), "RFC1918 private address"},
	{netip.MustParsePrefix("172.16.0.0/12"), "RFC1918 private address"},
	{netip.MustParsePrefix("192.168.0.0/16"), "RFC1918 private address"},
	{netip.MustParsePrefix("169.254.0.0/16"), "link-local address"},
	{netip.MustParsePrefix("fe80::/10"), "link-local address"},
	{netip.MustParsePrefix("224.0.0.0/4"), "multicast address"},
	{netip.MustParsePrefix("ff00::/8"), "multicast address"},
	{netip.MustParsePrefix("0.0.0.0/32"), "unspecified address"},
	{netip.MustParsePrefix("::/128"), "unspecified address"},
	{netip.MustParsePrefix("fc00::/7"), "IPv6 unique-local address"},
	{netip.MustParsePrefix("0.0.0.0/8"), "reserved this-network address"},
	{netip.MustParsePrefix("100.64.0.0/10"), "CGNAT address"},
	{netip.MustParsePrefix("192.0.0.0/24"), "IETF protocol assignment address"},
	{netip.MustParsePrefix("198.18.0.0/15"), "benchmark testing address"},
	{netip.MustParsePrefix("240.0.0.0/4"), "reserved class-E address"},
}

// blockedMetadataIPs are hard-blocked cloud metadata endpoints. They are
// already covered by the link-local and ULA ranges above, but matching them
// explicitly yields the most specific rejection reason ("cloud metadata
// endpoint" instead of the broader range name).
var blockedMetadataIPs = []netip.Addr{
	netip.MustParseAddr("169.254.169.254"),
	netip.MustParseAddr("169.254.170.2"),
	netip.MustParseAddr("fd00:ec2::254"),
}

// blockedMetadataHosts are hard-blocked by hostname before any DNS lookup.
// This prevents a crafted DNS record that points one of these names at a
// public IP from bypassing the IP blocklist. Comparison is case-insensitive
// and ignores a trailing dot so variants like "metadata.google.internal." or
// "METADATA.GOOG" cannot evade the check.
var blockedMetadataHosts = []string{
	"metadata.google.internal",
	"metadata.goog",
}

// checkURLSafety validates an image URL against the SSRF policy before any
// network I/O. It enforces: an http/https scheme allowlist, rejection of
// userinfo-bearing URLs, and fail-closed host handling. IP literals are
// checked directly against the blocklist without DNS; DNS names are resolved
// and every resolved IP must pass; anything that is neither a valid IP
// literal nor a resolvable name is rejected. It is a package-level var so
// fetcher tests can inject a permissive fake (httptest servers bind to
// loopback, which the real guard blocks). The returned error is
// self-contained and actionable.
var checkURLSafety = func(rawURL string) error {
	u, err := url.Parse(rawURL)
	if err != nil {
		// Do not embed the raw parse error: url.Parse includes the full URL
		// text in its error string, which could echo any embedded userinfo
		// back into logs. Give a safe, actionable reason instead.
		return fmt.Errorf(
			"the image URL could not be parsed: it is not a valid URL. Provide a full http(s) URL like https://example.com/image.png")
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return fmt.Errorf(
			"the image URL scheme %q is not allowed: only http and https are accepted. Provide a full URL starting with http:// or https://", u.Scheme,
		)
	}
	if u.User != nil {
		return fmt.Errorf(
			"the image URL for host %q contains embedded credentials (userinfo), which are not allowed. Provide the URL without user:pass@", u.Hostname(),
		)
	}

	// u.Hostname() returns the host without port and without IPv6 brackets,
	// so it is safe to feed directly into netip.ParseAddr.
	host := u.Hostname()
	if host == "" {
		return fmt.Errorf(
			"the image URL has no host. Provide a full http(s) URL like https://example.com/image.png")
	}

	// Block metadata hostnames by name before any DNS lookup. The trailing-dot
	// trim and case-insensitive comparison prevent trivial evasions.
	normalizedHost := strings.TrimSuffix(host, ".")
	if slices.ContainsFunc(blockedMetadataHosts, func(b string) bool {
		return strings.EqualFold(normalizedHost, b)
	}) {
		return fmt.Errorf(
			"the image URL host %q is a blocked cloud metadata endpoint and cannot be fetched. Use a public image host instead", host,
		)
	}

	// If the host is an IP literal, check it directly against the blocklist
	// without any DNS lookup. This is deterministic and avoids leaking the
	// request intent to an internal DNS resolver.
	if ip, parseErr := netip.ParseAddr(host); parseErr == nil {
		if reason := blockedIPReason(ip); reason != "" {
			return fmt.Errorf(
				"the image URL host %q is blocked: %s. Use a public image host instead", host, reason,
			)
		}
		return nil
	}

	// The host is not an IP literal, so treat it as a DNS name. Resolve it and
	// require EVERY resolved address to pass the blocklist. A resolution
	// failure (NXDOMAIN, timeout, or any resolver error) rejects fail-closed:
	// the guard never allows a host it cannot fully verify. This also rejects
	// non-dotted numeric IP notations (e.g. http://2852039166/) that stdlib
	// IP parsing does not accept but a C resolver might interpret at dial
	// time -- those fall through to DNS, and either the lookup fails
	// (fail-closed) or a resolver that understands the notation returns an IP
	// that the blocklist catches.
	ips, lookupErr := net.LookupIP(host)
	if lookupErr != nil {
		return fmt.Errorf(
			"the image URL host %q could not be resolved (DNS lookup failed). Verify the hostname is correct and reachable from the server", host,
		)
	}
	if len(ips) == 0 {
		return fmt.Errorf(
			"the image URL host %q resolved to zero IP addresses. Verify the hostname is correct", host,
		)
	}
	for _, resolved := range ips {
		addr, addrErr := netip.ParseAddr(resolved.String())
		if addrErr != nil {
			// The resolver returned an address netip cannot parse. Reject
			// fail-closed rather than trusting an address that could not be
			// validated against the blocklist.
			return fmt.Errorf(
				"the image URL host %q resolved to an address that could not be parsed and was rejected for safety. Try a different image host", host,
			)
		}
		if reason := blockedIPReason(addr); reason != "" {
			return fmt.Errorf(
				"the image URL host %q resolved to %s, which is blocked: %s. Use a public image host instead", host, addr.String(), reason,
			)
		}
	}

	return nil
}

// blockedIPReason returns a non-empty, machine-stable reason string when ip
// falls into a blocked range or matches a hard-blocked metadata endpoint, or
// an empty string when the address is allowed.
//
// Normalization (Unmap then WithZone("")) is mandatory before range checks:
//   - Unmap converts IPv4-mapped IPv6 forms (::ffff:1.2.3.4) to their IPv4
//     equivalent so they are caught by the IPv4 ranges. Without this,
//     ::ffff:127.0.0.1 would escape 127.0.0.0/8 because it is classified as
//     IPv6.
//   - WithZone("") strips the zone identifier (fe80::1%eth0 -> fe80::1)
//     because Prefix.Contains returns false for a zoned address: the prefix
//     and the address have different internal family/zone markers, so the
//     containment check silently fails. Without this strip, a zoned
//     link-local address would bypass the fe80::/10 check entirely.
//
// The order matters: Unmap first (it may change the family), then WithZone
// (it operates on whatever family remains).
func blockedIPReason(ip netip.Addr) string {
	ip = ip.Unmap().WithZone("")

	if slices.Contains(blockedMetadataIPs, ip) {
		return "cloud metadata endpoint"
	}

	for _, br := range blockedRanges {
		if br.prefix.Contains(ip) {
			return br.reason
		}
	}
	return ""
}

// maxDownloadBytes caps a single image download. It is a package var (not a
// const) so the truncation test can shrink it without a multi-megabyte
// fixture. Bodies at or above the cap are rejected as possibly truncated
// because colly's MaxBodySize silently truncates rather than erroring.
var maxDownloadBytes = 50 * 1024 * 1024

// retryBackoff is the fixed base for the inter-attempt sleep. It is a package
// var so tests can shrink it (the production value of 2 s would make the
// retry-exhaustion test take 6 real seconds). Backoff grows linearly:
// (attempt-1) * retryBackoff.
var retryBackoff = 2 * time.Second

const (
	// maxFetchAttempts bounds the per-fetch retry loop.
	maxFetchAttempts = 3
	// maxRedirectHops is the hop cap the custom redirect handler enforces,
	// matching the built-in default that SetRedirectHandler replaces.
	maxRedirectHops = 10
)

// FetchImageFromURL downloads an http(s) image into memory and returns the raw
// body plus the observed Content-Type. It enforces the SSRF policy: an
// http/https scheme allowlist, rejection of userinfo-bearing URLs, blocking of
// metadata hosts and blocked IP ranges, fail-closed DNS resolution, and
// per-redirect revalidation. It applies a 50 MiB download cap, uses timeout for
// each attempt, and retries retryable failures (HTTP 429, 5xx, and transport
// errors) up to three attempts. Errors name the host, never the full URL, and
// are self-contained and actionable.
func FetchImageFromURL(rawURL, userAgent string, timeout time.Duration) ([]byte, string, error) {
	return fetchImageFromURL(rawURL, userAgent, timeout)
}

// fetchImageFromURL downloads an http(s) image into memory and returns the
// raw body plus the observed Content-Type. It is a package-level function
// var so pipeline tests (the Call branch) never perform network calls.
// userAgent and timeout are per-attempt values; the timeout applies to each
// attempt independently via colly's SetRequestTimeout.
var fetchImageFromURL = func(rawURL, userAgent string, timeout time.Duration) ([]byte, string, error) {
	host := fetchURLHost(rawURL)

	// Pre-flight SSRF validation. Fail-fast: never retried.
	if guardErr := checkURLSafety(rawURL); guardErr != nil {
		logging.GetLogger().
			WithString("component", "vision_analyze").
			WithString("host", host).
			WithString("reason", guardErr.Error()).
			Warn("ssrf block")
		return nil, "", guardErr
	}

	var lastErr *fetchError
	for attempt := 1; attempt <= maxFetchAttempts; attempt++ {
		if attempt > 1 {
			time.Sleep(time.Duration(attempt-1) * retryBackoff)
		}

		body, contentType, onErrorStatus, visitErr := runCollyFetch(rawURL, userAgent, timeout)

		if visitErr == nil {
			// Post-read truncation gate. colly's MaxBodySize silently
			// truncates at the cap, so a body at or above the cap cannot be
			// trusted as complete. Acknowledged false positive: a legitimate
			// image of exactly cap size is rejected.
			if len(body) >= maxDownloadBytes {
				truncErr := fmt.Errorf(
					"the image at %q reached the %d MB download cap and may be truncated. Use a smaller image", host, maxDownloadBytes/(1024*1024),
				)
				logging.GetLogger().
					WithString("component", "vision_analyze").
					WithString("host", host).
					WithInt("bytes", len(body)).
					Warn("download reached the cap and may be truncated")
				return nil, "", truncErr
			}
			return body, contentType, nil
		}

		classified := classifyVisitError(visitErr, onErrorStatus, host)
		lastErr = classified

		logging.GetLogger().
			WithString("component", "vision_analyze").
			WithString("host", host).
			WithInt("status", onErrorStatus).
			WithBool("retryable", classified.retryable).
			WithError(classified.err).
			Warn("fetch attempt failed")

		if !classified.retryable {
			break
		}
	}

	if lastErr == nil {
		// Defensive: the loop should only exit without success when lastErr is set.
		return nil, "", fmt.Errorf("image fetch from %q failed with no classified error", host)
	}

	// Retryable exhaustion: wrap with attempts made and an actionable suggestion.
	// Fail-fast errors: return the classified error directly (it is already
	// actionable and names the specific problem).
	if lastErr.retryable {
		return nil, "", fmt.Errorf(
			"image fetch from %q failed after %d attempts (per-attempt timeout: %s; last error: %s). Try again later or use a different image URL", host, maxFetchAttempts, timeout, lastErr.err.Error(),
		)
	}
	return nil, "", lastErr.err
}

// fetchError classifies a single attempt outcome. retryable outcomes (HTTP
// 429, 5xx, transport/timeout) are retried; everything else fails fast.
type fetchError struct {
	retryable bool
	err       error
}

func (e *fetchError) Error() string { return e.err.Error() }

// newFetchTransport is a test-only seam: when non-nil, the collector builder
// installs the returned RoundTripper instead of colly's own transport.
// Production leaves it nil. Tests use it to prove the SSRF pre-flight was
// consulted WITHOUT a real dial (a sentinel RoundTripper returns an error
// immediately, so no socket is opened and no DNS lookup occurs).
var newFetchTransport func() http.RoundTripper

// errRedirectHopCap is the sentinel returned by the custom redirect handler
// when the hop count exceeds the cap. It arrives at classification wrapped in
// *url.Error by net/http.
var errRedirectHopCap = errors.New("redirect hop limit exceeded")

// redirectBlockError is returned by the custom redirect handler when a
// redirect target fails SSRF validation. net/http wraps it in *url.Error
// before it reaches the classifier, which unwraps the *url.Error to find it
// and avoid misclassifying the block as a retryable transport error.
type redirectBlockError struct {
	host   string
	reason string
}

func (e *redirectBlockError) Error() string {
	return fmt.Sprintf("redirect to %q blocked: %s", e.host, e.reason)
}

// runCollyFetch builds a fresh colly collector for a single attempt and
// executes the visit synchronously. A fresh collector per call is required:
// colly defaults to AllowURLRevisit=false, so a reused collector fails repeat
// fetches of the same URL.
func runCollyFetch(rawURL, userAgent string, timeout time.Duration) (body []byte, contentType string, onErrorStatus int, visitErr error) {
	c := colly.NewCollector(
		colly.UserAgent(userAgent),
		colly.IgnoreRobotsTxt(),
		colly.MaxBodySize(maxDownloadBytes),
	)
	c.SetRequestTimeout(timeout)

	if newFetchTransport != nil {
		c.WithTransport(newFetchTransport())
	}

	// Disable compression so the cap always applies to the exact bytes handed
	// downstream: with no decompression layer between MaxBodySize and the
	// consumer, there is no gzip-bomb amplification path.
	c.OnRequest(func(r *colly.Request) {
		r.Headers.Set("Accept-Encoding", "identity")
	})

	// Pre-body size gate: reject an oversize Content-Length before the body
	// is read. This is the only way to abort before downloading.
	c.OnResponseHeaders(func(r *colly.Response) {
		cl := r.Headers.Get("Content-Length")
		if cl == "" {
			return
		}
		size, parseErr := strconv.ParseInt(cl, 10, 64)
		if parseErr != nil {
			return
		}
		if size > int64(maxDownloadBytes) {
			r.Request.Abort()
		}
	})

	c.OnResponse(func(r *colly.Response) {
		body = r.Body
		contentType = r.Headers.Get("Content-Type")
	})

	c.OnError(func(r *colly.Response, err error) {
		onErrorStatus = r.StatusCode
	})

	// Installing a custom redirect handler REPLACES colly's entire default
	// policy: the built-in 10-hop cap and cross-domain Authorization strip
	// are lost. The handler below re-implements both plus per-hop SSRF
	// revalidation.
	c.SetRedirectHandler(func(req *http.Request, via []*http.Request) error {
		if len(via) >= maxRedirectHops {
			return errRedirectHopCap
		}

		hopURL := req.URL.String()
		if guardErr := checkURLSafety(hopURL); guardErr != nil {
			hopHost := req.URL.Hostname()
			logging.GetLogger().
				WithString("component", "vision_analyze").
				WithString("host", hopHost).
				WithString("reason", guardErr.Error()).
				Warn("ssrf redirect block")
			return &redirectBlockError{host: hopHost, reason: guardErr.Error()}
		}

		// Strip sensitive headers on cross-domain redirects, matching the
		// built-in policy that SetRedirectHandler replaces.
		if len(via) > 0 {
			lastReq := via[len(via)-1]
			if req.URL.Host != lastReq.URL.Host {
				req.Header.Del("Authorization")
				req.Header.Del("Cookie")
			}
		}
		return nil
	})

	visitErr = c.Visit(rawURL)
	return body, contentType, onErrorStatus, visitErr
}

// classifyVisitError maps a colly visit error plus the OnError-captured status
// code into a fetchError with a retry/fail-fast verdict and an actionable
// message. The ordering is critical: redirect-handler aborts arrive wrapped
// in *url.Error (as do transport errors), so the inner error must be checked
// BEFORE falling through to the retryable transport branch.
func classifyVisitError(visitErr error, onErrorStatus int, host string) *fetchError {
	// Cap abort via OnResponseHeaders -> ErrAbortedAfterHeaders.
	if errors.Is(visitErr, colly.ErrAbortedAfterHeaders) {
		return &fetchError{
			retryable: false,
			err: fmt.Errorf(
				"the image at %q exceeds the %d MB download cap and was aborted before download. Use a smaller image",
				host, maxDownloadBytes/(1024*1024),
			),
		}
	}

	// Both redirect-handler aborts and transport errors arrive wrapped in
	// *url.Error (net/http wraps all Client.Do errors). Unwrap the inner error
	// to distinguish a redirect-policy block (fail-fast) from a transport
	// error (retryable).
	if urlErr, ok := errors.AsType[*url.Error](visitErr); ok {
		if rbErr, ok := errors.AsType[*redirectBlockError](urlErr.Err); ok {
			return &fetchError{
				retryable: false,
				err: fmt.Errorf(
					"the image URL redirected to %q which is blocked: %s. Use a direct image URL instead",
					rbErr.host, rbErr.reason,
				),
			}
		}
		if errors.Is(urlErr.Err, errRedirectHopCap) {
			return &fetchError{
				retryable: false,
				err: fmt.Errorf(
					"the image URL at %q exceeded the maximum of %d redirects and was not followed. Use a more direct image URL",
					host, maxRedirectHops,
				),
			}
		}
		// Other *url.Error: transport-level (timeout, connection refused).
		return &fetchError{
			retryable: true,
			err: fmt.Errorf(
				"transport error fetching %q: %s",
				host, urlErr.Err.Error(),
			),
		}
	}

	// Non-*url.Error: HTTP status error (colly creates a StatusText error for
	// status >= 300). Use the status code captured by OnError.
	if onErrorStatus == 429 {
		return &fetchError{
			retryable: true,
			err: fmt.Errorf(
				"server returned HTTP 429 (rate limited) for %q. The server is limiting requests; try again later", host,
			),
		}
	}
	if onErrorStatus >= 500 && onErrorStatus < 600 {
		return &fetchError{
			retryable: true,
			err: fmt.Errorf(
				"server returned HTTP %d for %q. The server had an error; try again later or use a different image URL", onErrorStatus, host,
			),
		}
	}
	if onErrorStatus >= 400 && onErrorStatus < 500 {
		return &fetchError{
			retryable: false,
			err: fmt.Errorf(
				"server returned HTTP %d for %q. The image was not found or access was denied; check the URL or use a different image", onErrorStatus, host,
			),
		}
	}

	// Catch-all: any outcome not matched above (e.g. a non-followed 3xx with
	// no Location, or status 0 with a non-*url.Error error). Fail-fast so an
	// unclassified outcome is never retried by accident.
	return &fetchError{
		retryable: false,
		err: fmt.Errorf(
			"unexpected response (HTTP %d) fetching %q: %s. Try a different image URL", onErrorStatus, host, visitErr.Error(),
		),
	}
}

// fetchURLHost extracts the hostname from a URL string for logging. Returns
// an empty string if the URL cannot be parsed.
func fetchURLHost(rawURL string) string {
	u, err := url.Parse(rawURL)
	if err != nil || u == nil {
		return ""
	}
	return u.Hostname()
}
