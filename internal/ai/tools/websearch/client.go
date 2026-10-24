// Package websearch provides a LangChainTool that performs web searches
// via DuckDuckGo's HTML endpoint (html.duckduckgo.com).
package websearch

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/PuerkitoBio/goquery"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// SearchResult represents a single search result from DuckDuckGo.
type SearchResult struct {
	Title       string // Title of the search result
	Description string // Snippet/summary text
	URL         string // The result URL
}

// Searcher is the interface for executing web searches.
// This interface enables mocking in tests.
type Searcher interface {
	Search(ctx context.Context, query string, maxResults int) ([]SearchResult, error)
}

const (
	// ddgLiteURL is the DuckDuckGo HTML search endpoint.
	//
	// Originally planned to use lite.duckduckgo.com, but both the Lite and HTML
	// endpoints serve CAPTCHAs from server environments. The HTML endpoint
	// (html.duckduckgo.com/html/) is the same one used by the langchaingo fork's
	// DuckDuckGo tool, which has proven selectors tested in production.
	ddgLiteURL = "https://html.duckduckgo.com/html/"

	// defaultMaxResults is the default number of search results.
	defaultMaxResults = 5

	// maxAllowedResults is the upper limit for max_results.
	maxAllowedResults = 20

	// responseSizeLimit is the maximum bytes to read from the response body (2MB).
	responseSizeLimit = 2 * 1024 * 1024

	// httpTimeout is the HTTP client timeout for search requests.
	httpTimeout = 10 * time.Second
)

// CSS selectors for DuckDuckGo HTML endpoint parsing.
// These selectors target html.duckduckgo.com/html/ and are the same ones
// used in the langchaingo fork's DuckDuckGo tool (tools/duckduckgo/internal/client.go).
const (
	// selectorResult - CSS selector for result container elements.
	selectorResult = ".web-result"

	// selectorTitle - CSS selector for the title link within a result.
	selectorTitle = ".result__a"

	// selectorSnippet - CSS selector for the description/snippet text.
	selectorSnippet = ".result__snippet"
)

// DDGClient performs web searches via DuckDuckGo's HTML endpoint.
// It implements the Searcher interface.
type DDGClient struct {
	httpClient *http.Client
	baseURL    string
	log        *logging.Logger
}

// ClientOption is a functional option for configuring DDGClient.
type ClientOption func(*DDGClient)

// WithHTTPClient sets a custom HTTP client (for testing).
func WithHTTPClient(httpClient *http.Client) ClientOption {
	return func(c *DDGClient) {
		c.httpClient = httpClient
	}
}

// WithBaseURL sets a custom base URL (for testing with httptest.NewServer).
func WithBaseURL(u string) ClientOption {
	return func(c *DDGClient) {
		c.baseURL = u
	}
}

// NewDDGClient creates a new DuckDuckGo search client.
// Accepts optional functional options for testability (e.g., WithHTTPClient).
func NewDDGClient(opts ...ClientOption) *DDGClient {
	c := &DDGClient{
		httpClient: &http.Client{
			Timeout: httpTimeout,
		},
		baseURL: ddgLiteURL,
		log:     logging.GetLogger().WithString("component", "websearch"),
	}
	for _, opt := range opts {
		opt(c)
	}
	return c
}

// Search performs a web search via DuckDuckGo and returns parsed results.
// It implements the Searcher interface.
func (c *DDGClient) Search(ctx context.Context, query string, maxResults int) ([]SearchResult, error) {
	// Construct URL with query parameter.
	u, err := url.Parse(c.baseURL)
	if err != nil {
		return nil, fmt.Errorf("failed to parse base URL: %w", err)
	}
	q := u.Query()
	q.Set("q", query)
	u.RawQuery = q.Encode()

	// Create request with context.
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (compatible; WebSearchTool/1.0)")
	req.Header.Set("Accept", "text/html")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			c.log.WithString("query", query).Debug("search canceled")
			return nil, fmt.Errorf("search canceled")
		}
		var netErr net.Error
		if errors.As(err, &netErr) && netErr.Timeout() {
			c.log.WithString("query", query).Warn("search request timed out")
			return nil, fmt.Errorf("search request timed out")
		}
		c.log.WithString("query", query).WithError(err).Error("unable to reach search service")
		return nil, fmt.Errorf("unable to reach search service")
	}
	defer func() { _ = resp.Body.Close() }()

	// Check HTTP status before reading body.
	switch {
	case resp.StatusCode == http.StatusTooManyRequests:
		c.log.WithString("query", query).WithInt("status", resp.StatusCode).Warn("search rate limit reached")
		return nil, fmt.Errorf("search rate limit reached, please try again later")
	case resp.StatusCode != http.StatusOK:
		c.log.WithString("query", query).WithInt("status", resp.StatusCode).Error("search failed")
		return nil, fmt.Errorf("search failed with status %d", resp.StatusCode)
	}

	// Read response body with 2MB size limit.
	limitedReader := io.LimitReader(resp.Body, responseSizeLimit+1)
	body, err := io.ReadAll(limitedReader)
	if err != nil {
		c.log.WithString("query", query).WithError(err).Error("failed to read response body")
		return nil, fmt.Errorf("failed to parse search results")
	}
	if len(body) > responseSizeLimit {
		c.log.WithString("query", query).Warn("search response too large")
		return nil, fmt.Errorf("search response too large")
	}

	// Parse HTML with goquery.
	doc, err := goquery.NewDocumentFromReader(bytes.NewReader(body))
	if err != nil {
		c.log.WithString("query", query).WithError(err).Error("failed to parse HTML")
		return nil, fmt.Errorf("failed to parse search results")
	}

	// Extract results using CSS selectors.
	var results []SearchResult
	doc.Find(selectorResult).Each(func(i int, s *goquery.Selection) {
		if len(results) >= maxResults {
			return
		}

		titleNode := s.Find(selectorTitle)
		title := strings.TrimSpace(titleNode.Text())
		description := strings.TrimSpace(s.Find(selectorSnippet).Text())

		href, _ := titleNode.Attr("href")
		resultURL := extractURL(href)

		if title == "" && resultURL == "" {
			return
		}

		results = append(results, SearchResult{
			Title:       title,
			Description: description,
			URL:         resultURL,
		})
	})

	c.log.WithString("query", query).WithInt("results", len(results)).Info("search completed")
	return results, nil
}

// extractURL extracts the actual URL from a DuckDuckGo redirect link.
// DDG wraps result URLs in redirect format: /l/?kh=-1&uddg=<encoded-url>
func extractURL(href string) string {
	if href == "" {
		return ""
	}

	// Handle DDG redirect URLs.
	if strings.Contains(href, "uddg=") {
		// Extract uddg parameter value.
		if idx := strings.Index(href, "uddg="); idx != -1 {
			encoded := href[idx+5:]
			// Strip any trailing parameters.
			if ampIdx := strings.Index(encoded, "&"); ampIdx != -1 {
				encoded = encoded[:ampIdx]
			}
			decoded, err := url.QueryUnescape(encoded)
			if err == nil && isValidURL(decoded) {
				return decoded
			}
		}
	}

	// Return href as-is if it's a valid URL.
	if isValidURL(href) {
		return href
	}

	return ""
}

// isValidURL validates that a URL uses an HTTP or HTTPS scheme only.
// Rejects javascript:, data:, and other non-HTTP schemes.
func isValidURL(u string) bool {
	return strings.HasPrefix(u, "http://") || strings.HasPrefix(u, "https://")
}
