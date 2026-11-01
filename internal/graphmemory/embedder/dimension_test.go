package embedder_test

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
)

// The production embedder exposes its configured width through the
// optional Dimension method composition asserts; the Embedder interface
// itself deliberately does not carry it. Dimension 0 means the shared
// default width.
func TestClientExposesConfiguredDimension(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		configured int
		want       int
	}{
		{configured: 0, want: embedder.DefaultDimension},
		{configured: 768, want: 768},
	} {
		client, err := embedder.New(embedder.Config{
			BaseURL:   "https://embed.example.com/v1",
			Model:     "text-embedding-test",
			Dimension: tc.configured,
		})
		if err != nil {
			t.Fatalf("New(dim=%d): %v", tc.configured, err)
		}
		sized, ok := client.(interface{ Dimension() int })
		if !ok {
			t.Fatalf("the production embedder must expose the optional Dimension method (dim=%d)", tc.configured)
		}
		if got := sized.Dimension(); got != tc.want {
			t.Errorf("Dimension() = %d, want %d", got, tc.want)
		}
	}
}
