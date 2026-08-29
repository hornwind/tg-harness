package websearch

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockSearcher implements the Searcher interface for testing.
type mockSearcher struct {
	results    []SearchResult
	err        error
	panicMsg   string
	calledWith struct {
		query      string
		maxResults int
	}
}

func (m *mockSearcher) Search(ctx context.Context, query string, maxResults int) ([]SearchResult, error) {
	if m.panicMsg != "" {
		panic(m.panicMsg)
	}
	m.calledWith.query = query
	m.calledWith.maxResults = maxResults
	return m.results, m.err
}

// newTestTool creates a WebSearchTool with a mock searcher and a test logger.
func newTestTool(mock *mockSearcher) *WebSearchTool {
	return &WebSearchTool{
		client: mock,
		log:    logging.GetLogger().WithString("component", "websearch-test"),
	}
}

// --- Tool Interface Tests ---

func TestWebSearchTool_Name(t *testing.T) {
	tool := NewWebSearchTool()
	if got := tool.Name(); got != "websearch" {
		t.Errorf("Name() = %q, want %q", got, "websearch")
	}
}

func TestWebSearchTool_Description(t *testing.T) {
	tool := NewWebSearchTool()
	if got := tool.Description(); got == "" {
		t.Error("Description() returned empty string")
	}
}

func TestWebSearchTool_HasRequestScopedState(t *testing.T) {
	tool := NewWebSearchTool()
	if got := tool.HasRequestScopedState(); got != false {
		t.Errorf("HasRequestScopedState() = %v, want false", got)
	}
}

func TestWebSearchTool_GetOpenAISchema(t *testing.T) {
	tool := NewWebSearchTool()
	schema := tool.GetOpenAISchema()

	if schema.Type != "function" {
		t.Errorf("schema.Type = %q, want %q", schema.Type, "function")
	}
	if schema.Function == nil {
		t.Fatal("schema.Function is nil")
	}
	if schema.Function.Name != "websearch" {
		t.Errorf("Function.Name = %q, want %q", schema.Function.Name, "websearch")
	}
	if schema.Function.Description == "" {
		t.Error("Function.Description is empty")
	}

	params, ok := schema.Function.Parameters.(map[string]interface{})
	if !ok {
		t.Fatal("Parameters is not a map")
	}
	if params["type"] != "object" {
		t.Errorf("params type = %q, want %q", params["type"], "object")
	}

	required, ok := params["required"].([]string)
	if !ok {
		t.Fatal("required is not []string")
	}
	if len(required) != 1 || required[0] != "query" {
		t.Errorf("required = %v, want [query]", required)
	}
}

func TestWebSearchTool_ValidateParameters(t *testing.T) {
	tool := NewWebSearchTool()

	tests := []struct {
		name    string
		params  map[string]interface{}
		wantErr bool
	}{
		{"valid query only", map[string]interface{}{"query": "golang"}, false},
		{"valid query and max_results int", map[string]interface{}{"query": "golang", "max_results": 10}, false},
		{"valid query and max_results float", map[string]interface{}{"query": "golang", "max_results": float64(10)}, false},
		{"nil params", nil, true},
		{"missing query", map[string]interface{}{"max_results": 5}, true},
		{"empty query", map[string]interface{}{"query": ""}, true},
		{"non-string query", map[string]interface{}{"query": 123}, true},
		{"fractional max_results", map[string]interface{}{"query": "test", "max_results": 3.5}, true},
		{"non-numeric max_results", map[string]interface{}{"query": "test", "max_results": "abc"}, true},
		{"negative max_results (accepted, clamped in Call)", map[string]interface{}{"query": "test", "max_results": -1}, false},
		{"zero max_results (accepted, clamped in Call)", map[string]interface{}{"query": "test", "max_results": 0}, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tool.ValidateParameters(tt.params)
			if (err != nil) != tt.wantErr {
				t.Errorf("ValidateParameters() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestWebSearchTool_Call(t *testing.T) {
	tests := []struct {
		name         string
		input        string
		mockResult   []SearchResult
		mockErr      error
		wantContains string
		wantErr      bool
	}{
		{
			"successful search",
			`{"query": "golang"}`,
			[]SearchResult{
				{Title: "Go Programming", Description: "The Go language", URL: "https://go.dev"},
			},
			nil,
			"Title: Go Programming",
			false,
		},
		{
			"search with max_results",
			`{"query": "golang", "max_results": 3}`,
			[]SearchResult{
				{Title: "Result 1", Description: "Desc 1", URL: "https://example.com/1"},
				{Title: "Result 2", Description: "Desc 2", URL: "https://example.com/2"},
				{Title: "Result 3", Description: "Desc 3", URL: "https://example.com/3"},
			},
			nil,
			"Title: Result 2",
			false,
		},
		{
			"no results",
			`{"query": "obscurequery12345"}`,
			[]SearchResult{},
			nil,
			"No results found for query: obscurequery12345",
			false,
		},
		{
			"client error timeout",
			`{"query": "test"}`,
			nil,
			fmt.Errorf("search request timed out"),
			"search request timed out",
			true,
		},
		{
			"malformed JSON",
			`{invalid json`,
			nil,
			nil,
			"",
			true,
		},
		{
			"empty query",
			`{"query": ""}`,
			nil,
			nil,
			"",
			true,
		},
		{
			"max_results clamped high",
			`{"query": "test", "max_results": 50}`,
			[]SearchResult{
				{Title: "test", Description: "test", URL: "https://example.com"},
			},
			nil,
			"Title: test",
			false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mock := &mockSearcher{results: tt.mockResult, err: tt.mockErr}
			tool := newTestTool(mock)
			got, err := tool.Call(context.Background(), tt.input)
			if (err != nil) != tt.wantErr {
				t.Errorf("Call() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if tt.wantErr && err != nil {
				if tt.wantContains != "" && !strings.Contains(err.Error(), tt.wantContains) {
					t.Errorf("Call() error = %q, want to contain %q", err.Error(), tt.wantContains)
				}
				return
			}
			if tt.wantContains != "" && !strings.Contains(got, tt.wantContains) {
				t.Errorf("Call() result = %q, want to contain %q", got, tt.wantContains)
			}
		})
	}
}

func TestWebSearchTool_Call_MaxResultsClamping(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		wantMax int
	}{
		{"default when omitted", `{"query": "test"}`, defaultMaxResults},
		{"clamped to 1 from 0", `{"query": "test", "max_results": 0}`, 1},
		{"clamped to 1 from negative", `{"query": "test", "max_results": -5}`, 1},
		{"clamped to 20 from 100", `{"query": "test", "max_results": 100}`, maxAllowedResults},
		{"keeps valid value 3", `{"query": "test", "max_results": 3}`, 3},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mock := &mockSearcher{
				results: []SearchResult{{Title: "t", Description: "d", URL: "https://example.com"}},
			}
			tool := newTestTool(mock)
			_, err := tool.Call(context.Background(), tt.input)
			if err != nil {
				t.Fatalf("Call() error = %v", err)
			}
			if mock.calledWith.maxResults != tt.wantMax {
				t.Errorf("maxResults passed to Search = %d, want %d", mock.calledWith.maxResults, tt.wantMax)
			}
		})
	}
}

func TestWebSearchTool_Call_Concurrent(t *testing.T) {
	// Use a per-goroutine mock to avoid races on calledWith fields.
	var wg sync.WaitGroup
	for i := range 10 {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			mock := &mockSearcher{
				results: []SearchResult{{Title: "test", Description: "test", URL: "https://example.com"}},
			}
			tool := newTestTool(mock)
			_, err := tool.Call(context.Background(), fmt.Sprintf(`{"query": "test%d"}`, i))
			if err != nil {
				t.Errorf("concurrent Call() error = %v", err)
			}
		}(i)
	}
	wg.Wait()
}

// --- Client Tests ---

func setupTestServer(handler http.HandlerFunc) (*DDGClient, *httptest.Server) {
	server := httptest.NewServer(handler)
	client := NewDDGClient(
		WithHTTPClient(server.Client()),
		WithBaseURL(server.URL),
	)
	return client, server
}

func loadFixture(t *testing.T, name string) string {
	t.Helper()
	data, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatalf("failed to read fixture %s: %v", name, err)
	}
	return string(data)
}

func TestDDGClient_Search_Success(t *testing.T) {
	html := loadFixture(t, "response_normal.html")
	client, server := setupTestServer(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		fmt.Fprint(w, html)
	})
	defer server.Close()

	results, err := client.Search(context.Background(), "golang", 5)
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(results) != 3 {
		t.Fatalf("got %d results, want 3", len(results))
	}

	// Verify first result.
	if results[0].Title != "The Go Programming Language" {
		t.Errorf("Title = %q, want %q", results[0].Title, "The Go Programming Language")
	}
	if results[0].URL != "https://go.dev/" {
		t.Errorf("URL = %q, want %q", results[0].URL, "https://go.dev/")
	}
	if !strings.Contains(results[0].Description, "open source") {
		t.Errorf("Description = %q, want to contain 'open source'", results[0].Description)
	}
}

func TestDDGClient_Search_EmptyResults(t *testing.T) {
	html := loadFixture(t, "response_empty.html")
	client, server := setupTestServer(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		fmt.Fprint(w, html)
	})
	defer server.Close()

	results, err := client.Search(context.Background(), "obscurequery", 5)
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(results) != 0 {
		t.Errorf("got %d results, want 0", len(results))
	}
}

func TestDDGClient_Search_HTTPError(t *testing.T) {
	client, server := setupTestServer(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	})
	defer server.Close()

	_, err := client.Search(context.Background(), "test", 5)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(err.Error(), "search failed with status 500") {
		t.Errorf("error = %q, want to contain 'search failed with status 500'", err.Error())
	}
}

func TestDDGClient_Search_RateLimit(t *testing.T) {
	client, server := setupTestServer(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
	})
	defer server.Close()

	_, err := client.Search(context.Background(), "test", 5)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(err.Error(), "search rate limit reached") {
		t.Errorf("error = %q, want to contain 'search rate limit reached'", err.Error())
	}
}

func TestDDGClient_Search_Timeout(t *testing.T) {
	client, server := setupTestServer(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(2 * time.Second)
		w.WriteHeader(http.StatusOK)
	})
	defer server.Close()

	// Override the http client with a very short timeout.
	client.httpClient.Timeout = 50 * time.Millisecond

	_, err := client.Search(context.Background(), "test", 5)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(err.Error(), "search request timed out") {
		t.Errorf("error = %q, want to contain 'search request timed out'", err.Error())
	}
}

func TestDDGClient_Search_ContextCancellation(t *testing.T) {
	client, server := setupTestServer(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(2 * time.Second)
		w.WriteHeader(http.StatusOK)
	})
	defer server.Close()

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(50 * time.Millisecond)
		cancel()
	}()

	_, err := client.Search(ctx, "test", 5)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(err.Error(), "search cancelled") {
		t.Errorf("error = %q, want to contain 'search cancelled'", err.Error())
	}
}

func TestDDGClient_Search_LargeResponse(t *testing.T) {
	client, server := setupTestServer(func(w http.ResponseWriter, r *http.Request) {
		// Send more than 2MB.
		w.Header().Set("Content-Type", "text/html")
		w.WriteHeader(http.StatusOK)
		large := strings.Repeat("x", responseSizeLimit+1024)
		fmt.Fprint(w, large)
	})
	defer server.Close()

	_, err := client.Search(context.Background(), "test", 5)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(err.Error(), "search response too large") {
		t.Errorf("error = %q, want to contain 'search response too large'", err.Error())
	}
}

func TestDDGClient_Search_InvalidHTML(t *testing.T) {
	client, server := setupTestServer(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		w.WriteHeader(http.StatusOK)
		// Not valid enough HTML for goquery to find results, but parseable.
		fmt.Fprint(w, "this is not html")
	})
	defer server.Close()

	results, err := client.Search(context.Background(), "test", 5)
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(results) != 0 {
		t.Errorf("got %d results, want 0", len(results))
	}
}

func TestDDGClient_Search_QueryParameter(t *testing.T) {
	client, server := setupTestServer(func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query().Get("q")
		if q != "golang web" {
			t.Errorf("query parameter q = %q, want %q", q, "golang web")
		}
		w.WriteHeader(http.StatusOK)
		fmt.Fprint(w, "<html><body></body></html>")
	})
	defer server.Close()

	_, _ = client.Search(context.Background(), "golang web", 5)
}

func TestDDGClient_Search_MaxResultsLimit(t *testing.T) {
	html := loadFixture(t, "response_normal.html")
	client, server := setupTestServer(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, html)
	})
	defer server.Close()

	results, err := client.Search(context.Background(), "golang", 2)
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(results) > 2 {
		t.Errorf("got %d results, want at most 2", len(results))
	}
}

func TestDDGClient_Search_NetworkError(t *testing.T) {
	// Use a server that's already closed to simulate network error.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	server.Close()

	client := NewDDGClient(
		WithHTTPClient(server.Client()),
		WithBaseURL(server.URL),
	)

	_, err := client.Search(context.Background(), "test", 5)
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if !strings.Contains(err.Error(), "unable to reach search service") {
		t.Errorf("error = %q, want to contain 'unable to reach search service'", err.Error())
	}
}

// --- URL Extraction Tests ---

func TestExtractURL(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{"direct HTTPS URL", "https://example.com", "https://example.com"},
		{"direct HTTP URL", "http://example.com", "http://example.com"},
		{"DDG redirect with uddg", "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com&rut=abc", "https://example.com"},
		{"DDG redirect prefix format", "/l/?kh=-1&uddg=https%3A%2F%2Fgo.dev%2F", "https://go.dev/"},
		{"javascript scheme rejected", "javascript:alert(1)", ""},
		{"data scheme rejected", "data:text/html,<h1>hi</h1>", ""},
		{"empty string", "", ""},
		{"ftp scheme rejected", "ftp://files.example.com", ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := extractURL(tt.input)
			if got != tt.expected {
				t.Errorf("extractURL(%q) = %q, want %q", tt.input, got, tt.expected)
			}
		})
	}
}

func TestIsValidURL(t *testing.T) {
	tests := []struct {
		input string
		want  bool
	}{
		{"https://example.com", true},
		{"http://example.com", true},
		{"javascript:alert(1)", false},
		{"data:text/html,<h1>hi</h1>", false},
		{"ftp://files.example.com", false},
		{"", false},
		{"//example.com", false},
	}

	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			if got := isValidURL(tt.input); got != tt.want {
				t.Errorf("isValidURL(%q) = %v, want %v", tt.input, got, tt.want)
			}
		})
	}
}

// --- Client Options Tests ---

func TestNewDDGClient_Defaults(t *testing.T) {
	client := NewDDGClient()
	if client.baseURL != ddgLiteURL {
		t.Errorf("default baseURL = %q, want %q", client.baseURL, ddgLiteURL)
	}
	if client.httpClient == nil {
		t.Error("httpClient is nil")
	}
	if client.httpClient.Timeout != httpTimeout {
		t.Errorf("default timeout = %v, want %v", client.httpClient.Timeout, httpTimeout)
	}
}

func TestNewDDGClient_WithOptions(t *testing.T) {
	customClient := &http.Client{Timeout: 1 * time.Second}
	client := NewDDGClient(
		WithHTTPClient(customClient),
		WithBaseURL("http://test.example.com"),
	)
	if client.httpClient != customClient {
		t.Error("WithHTTPClient did not set custom client")
	}
	if client.baseURL != "http://test.example.com" {
		t.Errorf("WithBaseURL did not set URL, got %q", client.baseURL)
	}
}

// --- metrics assertion matrix -----------------------------------------------

// chatCtx builds a context whose request ID embeds chatID, so metric tuples
// land on the numeric chat label instead of "unknown".
func chatCtx(t *testing.T, chatID int64) context.Context {
	t.Helper()
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(context.Background(), requestID)
}

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, tool, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, tool, result))
}

// sumWebSearchCalls sums every tool_calls_total sample whose tool label is
// websearch, across all chat_id and result values.
func sumWebSearchCalls(t *testing.T) float64 {
	t.Helper()
	mfs, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != "tool_calls_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "tool" && lp.GetValue() == "websearch" {
					sum += m.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

// TestWebSearchTool_MetricIncrements drives every exit of the instrumented
// Call and asserts each invocation increments metrics.ToolCallsTotal exactly
// once with the exact expected label tuple. Every subtest uses before/after
// deltas because all subtests share the process-global registry; the
// per-tool whole-vector sum guards against double counting.
func TestWebSearchTool_MetricIncrements(t *testing.T) {
	ctx := chatCtx(t, 123456)
	resultsInput := `{"query": "metric matrix query"}`
	withResults := []SearchResult{
		{Title: "Matrix Result", Description: "A result", URL: "https://example.com/matrix"},
	}

	t.Run("results", func(t *testing.T) {
		tool := newTestTool(&mockSearcher{results: withResults})

		beforeTuple := tupleValue("123456", "websearch", "results")
		beforeAll := sumWebSearchCalls(t)

		out, err := tool.Call(ctx, resultsInput)

		require.NoError(t, err)
		assert.Contains(t, out, "Matrix Result")
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "websearch", "results"))
		assert.Equal(t, beforeAll+1, sumWebSearchCalls(t), "exactly one increment per invocation")
	})

	t.Run("no results", func(t *testing.T) {
		tool := newTestTool(&mockSearcher{results: []SearchResult{}})

		beforeTuple := tupleValue("123456", "websearch", "no_results")
		beforeAll := sumWebSearchCalls(t)

		_, err := tool.Call(ctx, resultsInput)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "websearch", "no_results"))
		assert.Equal(t, beforeAll+1, sumWebSearchCalls(t), "exactly one increment per invocation")
	})

	t.Run("malformed JSON", func(t *testing.T) {
		tool := newTestTool(&mockSearcher{})

		beforeTuple := tupleValue("123456", "websearch", "error")
		beforeAll := sumWebSearchCalls(t)

		_, err := tool.Call(ctx, `{invalid json`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "websearch", "error"))
		assert.Equal(t, beforeAll+1, sumWebSearchCalls(t), "exactly one increment per invocation")
	})

	t.Run("sentinel: bare-context malformed JSON", func(t *testing.T) {
		tool := newTestTool(&mockSearcher{})

		beforeTuple := tupleValue("unknown", "websearch", "error")
		beforeAll := sumWebSearchCalls(t)

		_, err := tool.Call(context.Background(), `{invalid json`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "websearch", "error"))
		assert.Equal(t, beforeAll+1, sumWebSearchCalls(t), "exactly one increment per invocation")
	})

	t.Run("panicking searcher records error and surfaces the panic", func(t *testing.T) {
		tool := newTestTool(&mockSearcher{panicMsg: "matrix fault injection"})

		beforeTuple := tupleValue("123456", "websearch", "error")
		beforeAll := sumWebSearchCalls(t)

		// The metric defer must NOT recover the panic: assert.Panics proves
		// the panic surfaces while the deferred record still lands.
		assert.Panics(t, func() {
			_, _ = tool.Call(ctx, resultsInput)
		})
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "websearch", "error"))
		assert.Equal(t, beforeAll+1, sumWebSearchCalls(t), "exactly one increment per invocation")
	})
}
