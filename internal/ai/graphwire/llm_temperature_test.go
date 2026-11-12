package graphwire

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestGeneratePassesBackendTemperature pins that generation requests
// carry the backend's configured temperature unchanged: an unset
// backend sends 0, and a configured value is widened from float32 to
// float64 with no default substituted.
func TestGeneratePassesBackendTemperature(t *testing.T) {
	testCases := []struct {
		name        string
		configured  bool
		temperature float32
	}{
		{name: "unset backend sends zero"},
		{name: "explicit zero sends zero", configured: true, temperature: 0},
		{name: "configured value passes through", configured: true, temperature: 0.7},
	}
	for i, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var captured bodyCapture
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				captured.set(body)
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(chatBody(`{"answer": "ok"}`))
			}))
			t.Cleanup(srv.Close)

			backendName := fmt.Sprintf("graphwire-temperature-%d", i)
			registerBackend(t, backendName, true, srv.URL)
			if tc.configured {
				backend, err := core.GetBackendRegistry().GetBackend(backendName)
				require.NoError(t, err)
				backend.SetTemperature(tc.temperature)
			}

			adapter := newTestAdapter(t, &fakePool{}, backendName, backendName,
				func(context.Context, time.Duration) error { return nil },
				func() float64 { return 0 })

			raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
			require.NoError(t, err)
			assert.Equal(t, `{"answer": "ok"}`, raw)

			var req struct {
				Temperature float64 `json:"temperature"`
			}
			require.NoError(t, json.Unmarshal(captured.get(), &req))
			// The backend stores float32; the expected wire value is
			// that same float32 widened, not the decimal literal.
			assert.Equal(t, float64(tc.temperature), req.Temperature)
		})
	}
}
