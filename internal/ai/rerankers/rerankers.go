// Package rerankers is the explicitly initialized cross-encoder reranker
// registry: each configured entry gets a dedicated reranker client built
// at registration time. The package has no init side effects and no
// singleton; every Registry instance is constructed by the caller.
package rerankers

import (
	"fmt"
	"net/url"
	"slices"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/pkg/config"
)

// Entry is one registered reranker: configuration plus the knobs of its
// dedicated client. One entry = one client; every knob is
// construction-time-only on that surface.
type Entry struct {
	Name    string
	BaseURL string
	APIKey  string
	Model   string
	// Protocol is the wire format: "tei" or "llamacpp"; empty means tei.
	Protocol string
	// Timeout bounds one whole rerank round trip (parsed from
	// RerankerConfig.RequestTimeout).
	Timeout time.Duration
}

// Registered couples the entry with its dedicated client instance.
type Registered struct {
	Entry  Entry
	Client crossencoder.CrossEncoder
}

// Registry is an explicitly initialized, isolated name -> reranker map.
// It is deliberately NOT a singleton: tests construct their own.
type Registry struct {
	mu      sync.RWMutex
	entries map[string]Registered
}

// NewRegistry returns an empty registry.
func NewRegistry() *Registry {
	return &Registry{entries: make(map[string]Registered)}
}

// Register validates the entry, constructs the dedicated client, and
// stores it. Duplicate names are rejected. The API key never appears in
// errors.
func (r *Registry) Register(e Entry) error {
	if e.Name == "" {
		return fmt.Errorf("reranker registration failed: name is empty; set a unique name so the registry and graph_memory.reranker_name can reference this entry")
	}
	if e.BaseURL == "" {
		return fmt.Errorf("reranker entry %q registration failed: baseURL is empty; set the absolute reranker base URL, e.g. http://192.168.66.77:8181", e.Name)
	}
	if u, err := url.Parse(e.BaseURL); err != nil || !u.IsAbs() {
		return fmt.Errorf("reranker entry %q registration failed: baseURL %q is not an absolute URL; pass a full URL with scheme and host, e.g. http://192.168.66.77:8181", e.Name, e.BaseURL)
	}
	if e.Model == "" {
		return fmt.Errorf("reranker entry %q registration failed: model is empty; set the reranker model id the endpoint serves, e.g. bge-reranker-v2-m3-q8_0", e.Name)
	}
	if e.Protocol != "" && !slices.Contains([]string{config.RerankerProtocolTEI, config.RerankerProtocolLlamaCpp}, e.Protocol) {
		return fmt.Errorf("reranker entry %q registration failed: protocol %q is not supported; use exactly \"tei\" or \"llamacpp\", or leave it empty for \"tei\"", e.Name, e.Protocol)
	}
	if e.Timeout <= 0 {
		return fmt.Errorf("reranker entry %q registration failed: timeout %s is not positive; pass a whole-invocation bound such as 30s", e.Name, e.Timeout)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.entries[e.Name]; exists {
		return fmt.Errorf("reranker entry %q registration failed: name is already registered; reranker names must be unique, remove or rename the duplicate entry", e.Name)
	}
	client, err := crossencoder.New(crossencoder.Config{
		BaseURL:  e.BaseURL,
		APIKey:   e.APIKey,
		Model:    e.Model,
		Protocol: e.Protocol,
		Timeout:  e.Timeout,
	})
	if err != nil {
		return fmt.Errorf("reranker entry %q registration failed: client construction error: %s; check the entry fields (url, model, protocol, timeout) and fix the config", e.Name, err)
	}
	r.entries[e.Name] = Registered{Entry: e, Client: client}
	return nil
}

// InitFromConfig builds a fresh Registry from config entries, mapping each
// RerankerConfig to an Entry (RequestTimeout string -> Timeout duration).
// The first invalid entry aborts initialization: on error the returned
// registry is nil, so no partially populated registry escapes. An empty
// list yields an empty registry (a disabled reranker may legitimately
// initialize nothing; the constructor decides).
func InitFromConfig(entries []config.RerankerConfig) (*Registry, error) {
	r := NewRegistry()
	for _, cfg := range entries {
		timeout, err := time.ParseDuration(cfg.RequestTimeout)
		if err != nil {
			return nil, fmt.Errorf("reranker initialization from config failed for entry %q: request_timeout %q is not a valid duration; use a string like \"30s\" or \"1m\"", cfg.Name, cfg.RequestTimeout)
		}
		if err := r.Register(Entry{
			Name:     cfg.Name,
			BaseURL:  cfg.BaseURL,
			APIKey:   cfg.APIKey,
			Model:    cfg.Model,
			Protocol: cfg.Protocol,
			Timeout:  timeout,
		}); err != nil {
			return nil, fmt.Errorf("reranker initialization from config failed: %s", err)
		}
	}
	return r, nil
}

// Get returns the registered reranker by exact name. The error is
// self-contained: it lists the registered names so the caller can fix the
// reference without re-reading config.
func (r *Registry) Get(name string) (Registered, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	reg, ok := r.entries[name]
	if !ok {
		return Registered{}, fmt.Errorf("reranker %q is not registered; registered rerankers: %v; fix graph_memory.reranker_name or add the entry to the rerankers config section", name, r.namesLocked())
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
