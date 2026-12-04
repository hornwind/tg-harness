// TASK-007 offline tests: the pure decision halves of the preflight gates —
// the unified emptiness predicate, the Memgraph catalog decoder, the
// embedder-vector sanity evaluation, and the config-side tier check.
// Everything here is offline: no container, no credentials, no model, no
// network.
package main

import (
	"math"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
)

// TestEvaluateEmptiness proves the predicate's two halves: zero nodes and no
// graph-memory text indexes passes; a nonzero node count fails; zero nodes
// with ANY ONE of the four indexes fails (the emptied-deployed-base case); an
// unrelated index name alone does not fail. Error cases must name the
// OBSERVABLE (the node count, or the surviving index names) and stay
// cause-neutral: the diagnosis "emptied deployed base" belongs to the
// preflight call site, never to the predicate, because TASK-006's post-wipe
// call site supplies a different cause for the same observable.
func TestEvaluateEmptiness(t *testing.T) {
	tests := []struct {
		name    string
		state   graphState
		wantErr bool
		// wantIn are substrings the error message must carry: the observable.
		wantIn []string
	}{
		{name: "fresh throwaway container", state: graphState{NodeCount: 0}},
		{name: "populated base", state: graphState{NodeCount: 7}, wantErr: true, wantIn: []string{"7"}},
		{name: "emptied deployed base: ent_ft", state: graphState{TextIndexes: []string{"ent_ft"}}, wantErr: true, wantIn: []string{"ent_ft"}},
		{name: "emptied deployed base: epi_ft", state: graphState{TextIndexes: []string{"epi_ft"}}, wantErr: true, wantIn: []string{"epi_ft"}},
		{name: "emptied deployed base: com_ft", state: graphState{TextIndexes: []string{"com_ft"}}, wantErr: true, wantIn: []string{"com_ft"}},
		{name: "emptied deployed base: fact_ft", state: graphState{TextIndexes: []string{"fact_ft"}}, wantErr: true, wantIn: []string{"fact_ft"}},
		{name: "unrelated index is not discriminating", state: graphState{TextIndexes: []string{"backfill_ft"}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := evaluateEmptiness(tt.state)
			if !tt.wantErr {
				if err != nil {
					t.Fatalf("evaluateEmptiness failed, want a pass: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("evaluateEmptiness passed, want a refusal")
			}
			msg := err.Error()
			for _, want := range tt.wantIn {
				if !strings.Contains(msg, want) {
					t.Errorf("error message %q does not name the observable %q", msg, want)
				}
			}
			if strings.Contains(strings.ToLower(msg), "emptied deployed base") {
				t.Errorf("error message %q carries a diagnosis; the predicate must report the observable only, the call site adds the cause", msg)
			}
		})
	}
}

// TestTextIndexNames decodes synthetic catalog rows using the pinned server's
// verified literals ("label_text (name: ent_ft)", columns "index type" /
// "label" / "property") and proves a non-text index row is skipped.
func TestTextIndexNames(t *testing.T) {
	rows := []map[string]any{
		{"index type": "label_text (name: ent_ft)", "label": "Entity", "property": []any{"name"}},
		{"index type": "label_text (name: fact_ft)", "label": "GraphMemoryFact", "property": []any{"fact"}},
		{"index type": "label (name: other)", "label": "Entity", "property": []any{"uuid"}},
	}
	got := textIndexNames(rows)
	want := []string{"ent_ft", "fact_ft"}
	if len(got) != len(want) {
		t.Fatalf("textIndexNames returned %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("textIndexNames[%d] = %q, want %q (row order preserved, non-text row skipped)", i, got[i], want[i])
		}
	}
}

// unit returns n components of 1/sqrt(n): a unit-norm vector of dimension n.
// For power-of-two n the component is exact in float32.
func unitVector(n int) []float32 {
	v := make([]float32, n)
	c := float32(1 / math.Sqrt(float64(n)))
	for i := range v {
		v[i] = c
	}
	return v
}

// TestEvaluateEmbedderVectors proves the sanity gate's pure half: correct
// dimension and unit norms pass; a wrong dimension fails with BOTH numbers in
// the message; an all-zero vector fails; a norm outside normTolerance fails
// with the observed norm in the message. No test may depend on vector
// contents beyond their shape.
func TestEvaluateEmbedderVectors(t *testing.T) {
	t.Run("correct dimension and unit norm passes", func(t *testing.T) {
		if err := evaluateEmbedderVectors([][]float32{unitVector(1024)}, 1024); err != nil {
			t.Fatalf("evaluateEmbedderVectors failed on a 1024-dim unit vector, want a pass: %v", err)
		}
	})
	t.Run("wrong dimension fails naming both numbers", func(t *testing.T) {
		err := evaluateEmbedderVectors([][]float32{unitVector(3)}, 4)
		if err == nil {
			t.Fatalf("evaluateEmbedderVectors passed on a 3-dim vector with wantDim 4, want a failure")
		}
		msg := err.Error()
		if !strings.Contains(msg, "3") || !strings.Contains(msg, "4") {
			t.Errorf("error message %q must carry BOTH the returned dimension (3) and graph_memory.vector_dimension (4)", msg)
		}
	})
	t.Run("all-zero vector fails", func(t *testing.T) {
		err := evaluateEmbedderVectors([][]float32{make([]float32, 8)}, 8)
		if err == nil {
			t.Fatalf("evaluateEmbedderVectors passed on an all-zero vector, want a failure")
		}
	})
	t.Run("norm outside tolerance fails naming the observed norm", func(t *testing.T) {
		err := evaluateEmbedderVectors([][]float32{{1.5}}, 1)
		if err == nil {
			t.Fatalf("evaluateEmbedderVectors passed on a norm-1.5 vector, want a failure")
		}
		if !strings.Contains(err.Error(), "1.5") {
			t.Errorf("error message %q must report the observed norm 1.5", err)
		}
	})
}

// TestCheckTierConfiguration proves the config-side tier check against a
// config whose models[] holds exactly one entry "m": both tiers naming it
// passes; the default tier naming an absent entry fails naming the tier field
// and the configured model name; an empty small tier fails naming its field.
func TestCheckTierConfiguration(t *testing.T) {
	cfg := &config.Config{Models: []config.ModelConfig{{Name: "m"}}}
	t.Run("both tiers resolve passes", func(t *testing.T) {
		g := &config.GraphMemoryConfig{}
		g.LLMBackends.Default = "m"
		g.LLMBackends.Small = "m"
		if err := checkTierConfiguration(cfg, g); err != nil {
			t.Fatalf("checkTierConfiguration failed on resolvable tiers, want a pass: %v", err)
		}
	})
	t.Run("absent default tier fails naming field and value", func(t *testing.T) {
		g := &config.GraphMemoryConfig{}
		g.LLMBackends.Default = "absent"
		g.LLMBackends.Small = "m"
		err := checkTierConfiguration(cfg, g)
		if err == nil {
			t.Fatalf("checkTierConfiguration passed on an unresolvable default tier, want a failure")
		}
		msg := err.Error()
		if !strings.Contains(msg, "llm_backends.default") || !strings.Contains(msg, "absent") {
			t.Errorf("error message %q must name the tier field llm_backends.default and the configured value %q", msg, "absent")
		}
	})
	t.Run("empty small tier fails naming its field", func(t *testing.T) {
		g := &config.GraphMemoryConfig{}
		g.LLMBackends.Default = "m"
		err := checkTierConfiguration(cfg, g)
		if err == nil {
			t.Fatalf("checkTierConfiguration passed on an empty small tier, want a failure")
		}
		if !strings.Contains(err.Error(), "llm_backends.small") {
			t.Errorf("error message %q must name the tier field llm_backends.small", err)
		}
	})
}
