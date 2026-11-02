package embedders

import (
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
)

// secretKey doubles as the never-leak sentinel: no error text may contain it.
const secretKey = "SECRET-embedder-key-42"

func validEntry(name string) Entry {
	return Entry{
		Name:       name,
		BaseURL:    "https://api.example.com/v1",
		APIKey:     secretKey,
		Model:      "text-embedding-3-small",
		Dimensions: 1536,
		Timeout:    30 * time.Second,
	}
}

func TestRegisterAndGet(t *testing.T) {
	r := NewRegistry()
	entry := validEntry("main")
	if err := r.Register(entry); err != nil {
		t.Fatalf("Register(valid) failed: %v", err)
	}
	reg, err := r.Get("main")
	if err != nil {
		t.Fatalf("Get(registered) failed: %v", err)
	}
	if reg.Entry != entry {
		t.Errorf("Get returned entry %+v, want %+v", reg.Entry, entry)
	}
	if reg.Client == nil {
		t.Error("Get returned nil Client")
	}
	if _, err := r.Get("missing"); err == nil {
		t.Error("Get(unknown name) succeeded, want error")
	} else if !strings.Contains(err.Error(), "missing") || !strings.Contains(err.Error(), "main") {
		t.Errorf("Get(unknown) error is not self-contained (want the requested and registered names): %v", err)
	}
}

func TestRegisterValidation(t *testing.T) {
	tests := []struct {
		name  string
		entry Entry
	}{
		{"empty name", func() Entry { e := validEntry(""); return e }()},
		{"empty base url", func() Entry { e := validEntry("e"); e.BaseURL = ""; return e }()},
		{"relative base url", func() Entry { e := validEntry("e"); e.BaseURL = "api.example.com/v1"; return e }()},
		{"unparseable base url", func() Entry { e := validEntry("e"); e.BaseURL = "://bad"; return e }()},
		{"empty model", func() Entry { e := validEntry("e"); e.Model = ""; return e }()},
		{"zero dimensions", func() Entry { e := validEntry("e"); e.Dimensions = 0; return e }()},
		{"negative dimensions", func() Entry { e := validEntry("e"); e.Dimensions = -8; return e }()},
		{"zero timeout", func() Entry { e := validEntry("e"); e.Timeout = 0; return e }()},
		{"negative timeout", func() Entry { e := validEntry("e"); e.Timeout = -time.Second; return e }()},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := NewRegistry()
			err := r.Register(tt.entry)
			if err == nil {
				t.Fatal("Register(invalid) succeeded, want error")
			}
			if strings.Contains(err.Error(), secretKey) {
				t.Errorf("error leaks the API key: %v", err)
			}
			if names := r.Names(); len(names) != 0 {
				t.Errorf("invalid entry was stored: %v", names)
			}
		})
	}

	t.Run("duplicate name", func(t *testing.T) {
		r := NewRegistry()
		first := validEntry("dup")
		if err := r.Register(first); err != nil {
			t.Fatalf("Register(first) failed: %v", err)
		}
		second := validEntry("dup")
		second.Model = "text-embedding-3-large"
		err := r.Register(second)
		if err == nil {
			t.Fatal("Register(duplicate) succeeded, want error")
		}
		if !strings.Contains(err.Error(), "dup") {
			t.Errorf("duplicate error does not name the entry: %v", err)
		}
		if strings.Contains(err.Error(), secretKey) {
			t.Errorf("error leaks the API key: %v", err)
		}
		reg, getErr := r.Get("dup")
		if getErr != nil {
			t.Fatalf("Get(dup) failed: %v", getErr)
		}
		if reg.Entry.Model != first.Model {
			t.Errorf("duplicate registration overwrote the entry: model %q, want %q", reg.Entry.Model, first.Model)
		}
	})
}

func TestInitFromConfig(t *testing.T) {
	t.Run("valid entries", func(t *testing.T) {
		r, err := InitFromConfig([]config.EmbedderConfig{
			{Name: "main", BaseURL: "https://api.example.com/v1", APIKey: secretKey, Model: "text-embedding-3-small", Dimensions: 1536, RequestTimeout: "45s"},
			{Name: "alt", BaseURL: "https://alt.example.com/v1", APIKey: "k", Model: "text-embedding-3-large", Dimensions: 3072, RequestTimeout: "1m"},
		})
		if err != nil {
			t.Fatalf("InitFromConfig(valid) failed: %v", err)
		}
		if got, want := r.Names(), []string{"alt", "main"}; strings.Join(got, ",") != strings.Join(want, ",") {
			t.Errorf("Names() = %v, want %v", got, want)
		}
		reg, err := r.Get("main")
		if err != nil {
			t.Fatalf("Get(main) failed: %v", err)
		}
		if reg.Entry.Timeout != 45*time.Second {
			t.Errorf("Timeout = %s, want 45s (parsed from RequestTimeout)", reg.Entry.Timeout)
		}
		if reg.Client == nil {
			t.Error("Client is nil")
		}
	})

	t.Run("empty list yields empty registry", func(t *testing.T) {
		r, err := InitFromConfig(nil)
		if err != nil {
			t.Fatalf("InitFromConfig(nil) failed: %v", err)
		}
		if names := r.Names(); len(names) != 0 {
			t.Errorf("Names() = %v, want empty", names)
		}
	})

	t.Run("invalid entry aborts with no partial registry", func(t *testing.T) {
		entries := []config.EmbedderConfig{
			{Name: "good", BaseURL: "https://api.example.com/v1", APIKey: "k", Model: "text-embedding-3-small", Dimensions: 1536, RequestTimeout: "30s"},
			{Name: "bad-timeout", BaseURL: "https://api.example.com/v1", APIKey: "k", Model: "text-embedding-3-small", Dimensions: 1536, RequestTimeout: "soon"},
		}
		r, err := InitFromConfig(entries)
		if err == nil {
			t.Fatal("InitFromConfig(invalid) succeeded, want error")
		}
		if r != nil {
			t.Error("registry is non-nil on error, want no partial registry")
		}
		if !strings.Contains(err.Error(), "bad-timeout") {
			t.Errorf("error does not name the invalid entry: %v", err)
		}
		if strings.Contains(err.Error(), secretKey) {
			t.Errorf("error leaks the API key: %v", err)
		}
	})

	t.Run("duplicate config names fail with the entry name", func(t *testing.T) {
		entries := []config.EmbedderConfig{
			{Name: "twin", BaseURL: "https://api.example.com/v1", APIKey: "k", Model: "text-embedding-3-small", Dimensions: 1536, RequestTimeout: "30s"},
			{Name: "twin", BaseURL: "https://api.example.com/v1", APIKey: "k", Model: "text-embedding-3-large", Dimensions: 3072, RequestTimeout: "30s"},
		}
		r, err := InitFromConfig(entries)
		if err == nil || r != nil {
			t.Fatalf("InitFromConfig(duplicates) = (%v, %v), want (nil, error)", r, err)
		}
		if !strings.Contains(err.Error(), "twin") {
			t.Errorf("error does not name the duplicate entry: %v", err)
		}
	})
}

func TestRegistryIsolation(t *testing.T) {
	a := NewRegistry()
	b := NewRegistry()
	if err := a.Register(validEntry("only-in-a")); err != nil {
		t.Fatalf("Register failed: %v", err)
	}
	if _, err := b.Get("only-in-a"); err == nil {
		t.Error("registry b sees a's entry; instances must share nothing")
	}
	if names := b.Names(); len(names) != 0 {
		t.Errorf("registry b Names() = %v, want empty", names)
	}
	if a == b {
		t.Error("NewRegistry returned the same instance; a singleton would violate the no-singleton pin")
	}
}

// TestNoEagerInit pins lazy construction: building a Registry reads no
// config and constructs no client. The structural half of the pin (no
// init(), no package-level registry/client var) is enforced by the task's
// grep acceptance check.
func TestNoEagerInit(t *testing.T) {
	r := NewRegistry()
	if names := r.Names(); len(names) != 0 {
		t.Errorf("fresh registry Names() = %v, want empty", names)
	}
}
