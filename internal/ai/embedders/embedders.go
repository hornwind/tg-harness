// Package embedders is the explicitly initialized embedder registry: each
// configured entry gets a dedicated pkg/langchaingo OpenAI client built at
// registration time. The package has no init side effects and no singleton;
// every Registry instance is constructed by the caller.
package embedders

import (
	"fmt"
	"net/http"
	"net/url"
	"slices"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

// Entry is one registered embedder: configuration plus the knobs of its
// dedicated langchaingo OpenAI client. One entry = one client; every knob is
// construction-time-only on that surface.
type Entry struct {
	Name       string
	BaseURL    string
	APIKey     string
	Model      string
	Dimensions int
	// Timeout is the whole-invocation bound (parsed from
	// EmbedderConfig.RequestTimeout); also installed as the http.Client
	// timeout bounding a single round trip.
	Timeout time.Duration
}

// Registered couples the entry with its dedicated client instance.
type Registered struct {
	Entry  Entry
	Client *openai.LLM
}

// Registry is an explicitly initialized, isolated name -> embedder map.
// It is deliberately NOT a singleton: tests construct their own.
type Registry struct {
	mu      sync.RWMutex
	entries map[string]Registered
}

// NewRegistry returns an empty registry.
func NewRegistry() *Registry {
	return &Registry{entries: make(map[string]Registered)}
}

// Register validates the entry, constructs the dedicated client, and stores
// it. Duplicate names are rejected. The API key never appears in errors.
func (r *Registry) Register(e Entry) error {
	if e.Name == "" {
		return fmt.Errorf("embedder registration failed: name is empty; set a unique name so the registry and graph_memory.embedder_name can reference this entry")
	}
	if e.BaseURL == "" {
		return fmt.Errorf("embedder entry %q registration failed: baseURL is empty; set the absolute OpenAI-compatible base URL, e.g. https://api.example.com/v1", e.Name)
	}
	if u, err := url.Parse(e.BaseURL); err != nil || !u.IsAbs() {
		return fmt.Errorf("embedder entry %q registration failed: baseURL %q is not an absolute URL; pass a full URL with scheme and host, e.g. https://api.example.com/v1", e.Name, e.BaseURL)
	}
	if e.Model == "" {
		return fmt.Errorf("embedder entry %q registration failed: model is empty; set the embedding model id the endpoint serves, e.g. text-embedding-3-small", e.Name)
	}
	if e.Dimensions <= 0 {
		return fmt.Errorf("embedder entry %q registration failed: dimensions %d is not positive; pass the embedding model vector width, e.g. 1536", e.Name, e.Dimensions)
	}
	if e.Timeout <= 0 {
		return fmt.Errorf("embedder entry %q registration failed: timeout %s is not positive; pass a whole-invocation bound such as 30s", e.Name, e.Timeout)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.entries[e.Name]; exists {
		return fmt.Errorf("embedder entry %q registration failed: name is already registered; embedder names must be unique, remove or rename the duplicate entry", e.Name)
	}
	client, err := openai.New(
		openai.WithEmbeddingModel(e.Model),
		openai.WithEmbeddingDimensions(e.Dimensions),
		openai.WithBaseURL(e.BaseURL),
		openai.WithToken(e.APIKey),
		openai.WithHTTPClient(&http.Client{Timeout: e.Timeout}),
	)
	if err != nil {
		return fmt.Errorf("embedder entry %q registration failed: OpenAI client construction error: %s; check the entry fields (url, model, dimensions) and fix the config", e.Name, err)
	}
	r.entries[e.Name] = Registered{Entry: e, Client: client}
	return nil
}

// InitFromConfig builds a fresh Registry from config entries, mapping each
// EmbedderConfig to an Entry (RequestTimeout string -> Timeout duration).
// The first invalid entry aborts initialization: on error the returned
// registry is nil, so no partially populated registry escapes. An empty
// list yields an empty registry (disabled graphmemory may legitimately
// initialize nothing; the constructor decides).
func InitFromConfig(entries []config.EmbedderConfig) (*Registry, error) {
	r := NewRegistry()
	for _, cfg := range entries {
		timeout, err := time.ParseDuration(cfg.RequestTimeout)
		if err != nil {
			return nil, fmt.Errorf("embedder initialization from config failed for entry %q: request_timeout %q is not a valid duration; use a string like \"30s\" or \"1m\"", cfg.Name, cfg.RequestTimeout)
		}
		if err := r.Register(Entry{
			Name:       cfg.Name,
			BaseURL:    cfg.BaseURL,
			APIKey:     cfg.APIKey,
			Model:      cfg.Model,
			Dimensions: cfg.Dimensions,
			Timeout:    timeout,
		}); err != nil {
			return nil, fmt.Errorf("embedder initialization from config failed: %s", err)
		}
	}
	return r, nil
}

// Get returns the registered embedder by exact name. The error is
// self-contained: it lists the registered names so the caller can fix the
// reference without re-reading config.
func (r *Registry) Get(name string) (Registered, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	reg, ok := r.entries[name]
	if !ok {
		return Registered{}, fmt.Errorf("embedder %q is not registered; registered embedders: %v; fix graph_memory.embedder_name or add the entry to the embedders config section", name, r.namesLocked())
	}
	return reg, nil
}

// Names lists registered keys, sorted (for tests and logging).
func (r *Registry) Names() []string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.namesLocked()
}

// namesLocked collects the sorted keys; callers must hold mu (read or write).
func (r *Registry) namesLocked() []string {
	names := make([]string, 0, len(r.entries))
	for name := range r.entries {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}
