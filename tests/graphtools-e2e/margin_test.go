package main

// TASK-015: offline unit tests for traffic-derived per-document score
// margins. Every exchange is a synthetic recorded request/response body; the
// anchor vocabulary reuses verdict_test.go's testAnchors (same package,
// mirroring the corpus fixture). Standard library testing only; no container,
// credentials, model, or network.

import (
	"math"
	"strings"
	"testing"
)

// almostEqual compares floats that are not exactly representable (0.9, 0.4,
// 0.5) with a tolerance far below anything that matters on either wire scale.
func almostEqual(a, b float64) bool {
	return math.Abs(a-b) < 1e-9
}

func TestDeriveTrafficMarginTEIJoin(t *testing.T) {
	request := `{"query":"how do i service the drivetrain?","texts":["bike chain wear","chess opening","aquarium filter"],"raw_scores":false,"return_text":false,"truncate":false}`
	// The response array is deliberately SHUFFLED: the join must key on each
	// entry's index field, never on array position.
	response := `[{"index":2,"score":0.10},{"index":0,"score":0.90},{"index":1,"score":0.40}]`

	margin, err := DeriveTrafficMargin("tei", []byte(request), []byte(response), "bike", testAnchors)
	if err != nil {
		t.Fatalf("DeriveTrafficMargin(tei) failed: %v", err)
	}
	if margin.Dialect != DialectTEI {
		t.Errorf("Dialect = %q, want %q", margin.Dialect, DialectTEI)
	}
	if len(margin.Documents) != 3 {
		t.Fatalf("len(Documents) = %d, want 3", len(margin.Documents))
	}
	wantScores := []float64{0.90, 0.40, 0.10}
	wantTopics := []string{"bike", "chess", "aquarium"}
	for i, doc := range margin.Documents {
		if doc.Index != i {
			t.Errorf("Documents[%d].Index = %d, want %d", i, doc.Index, i)
		}
		if !almostEqual(doc.Score, wantScores[i]) {
			t.Errorf("Documents[%d].Score = %v, want %v (the join is by index, not array position)", i, doc.Score, wantScores[i])
		}
		if doc.Assignment.Topic != wantTopics[i] || doc.Assignment.Key != KeyAnchors {
			t.Errorf("Documents[%d].Assignment = %+v, want topic %q keyed by anchors", i, doc.Assignment, wantTopics[i])
		}
	}
	if !almostEqual(margin.BestExpectedScore, 0.90) {
		t.Errorf("BestExpectedScore = %v, want 0.90", margin.BestExpectedScore)
	}
	if !almostEqual(margin.BestWrongScore, 0.40) {
		t.Errorf("BestWrongScore = %v, want 0.40 (chess beats aquarium 0.10)", margin.BestWrongScore)
	}
	if !almostEqual(margin.Gap, 0.50) {
		t.Errorf("Gap = %v, want 0.50", margin.Gap)
	}
	if !margin.Defined {
		t.Error("Defined = false, want true")
	}
}

func TestDeriveTrafficMarginLlamaCppNativeScale(t *testing.T) {
	// The optional model/object/usage metadata is present on purpose: it
	// must be ignored, not rejected.
	request := `{"model":"bge-reranker","query":"как обслуживать трансмиссию?","documents":["bike chain wear","chess opening"]}`
	// relevance_score values are RAW LOGITS on the wire. 2.5 and -1.0 are
	// dyadic, so exact equality is meaningful: sigmoid(2.5) is ~0.924, and an
	// exact 2.5 proves no sigmoid was applied.
	response := `{"results":[{"index":1,"relevance_score":-1.0},{"index":0,"relevance_score":2.5}],"model":"bge-reranker","object":"list","usage":{}}`

	margin, err := DeriveTrafficMargin("llamacpp", []byte(request), []byte(response), "bike", testAnchors)
	if err != nil {
		t.Fatalf("DeriveTrafficMargin(llamacpp) failed: %v", err)
	}
	if margin.Dialect != DialectLlamaCpp {
		t.Errorf("Dialect = %q, want %q", margin.Dialect, DialectLlamaCpp)
	}
	if len(margin.Documents) != 2 {
		t.Fatalf("len(Documents) = %d, want 2", len(margin.Documents))
	}
	if margin.Documents[0].Score != 2.5 {
		t.Errorf("Documents[0].Score = %v, want exactly 2.5 (raw logit, no sigmoid)", margin.Documents[0].Score)
	}
	if margin.Documents[1].Score != -1.0 {
		t.Errorf("Documents[1].Score = %v, want exactly -1.0 (raw logit, no sigmoid)", margin.Documents[1].Score)
	}
	if margin.BestExpectedScore != 2.5 || margin.BestWrongScore != -1.0 {
		t.Errorf("best scores = (%v, %v), want (2.5, -1.0)", margin.BestExpectedScore, margin.BestWrongScore)
	}
	if margin.Gap != 3.5 {
		t.Errorf("Gap = %v, want 3.5 (logit gap, never normalized)", margin.Gap)
	}
	if !margin.Defined {
		t.Error("Defined = false, want true")
	}
}

func TestDeriveTrafficMarginDialectMismatch(t *testing.T) {
	teiRequest := `{"query":"q","texts":["bike chain wear"],"raw_scores":false,"return_text":false,"truncate":false}`
	llamaRequest := `{"model":"m","query":"q","documents":["bike chain wear"]}`
	teiResponse := `[{"index":0,"score":0.9}]`
	llamaResponse := `{"results":[{"index":0,"relevance_score":2.5}]}`

	tests := []struct {
		name         string
		protocol     string
		request      string
		response     string
		wantShape    string // describes the offending shape
		wantRecovery string // the recovery clause
	}{
		{
			name:         "tei configured, llama.cpp-shaped response errors",
			protocol:     "tei",
			request:      teiRequest,
			response:     llamaResponse,
			wantShape:    "expects a top-level response array",
			wantRecovery: "fix the reranker protocol configuration or the endpoint",
		},
		{
			name:         "llamacpp configured, TEI-shaped response errors",
			protocol:     "llamacpp",
			request:      llamaRequest,
			response:     teiResponse,
			wantShape:    "expects a top-level response object",
			wantRecovery: "fix the reranker protocol configuration or the endpoint",
		},
		{
			name:         "tei configured, request carrying documents errors",
			protocol:     "tei",
			request:      llamaRequest,
			response:     teiResponse,
			wantShape:    "document list is the \"texts\" field",
			wantRecovery: "fix the reranker protocol configuration or the endpoint",
		},
		{
			name:         "llamacpp configured, request carrying texts errors",
			protocol:     "llamacpp",
			request:      teiRequest,
			response:     llamaResponse,
			wantShape:    "document list is the \"documents\" field",
			wantRecovery: "fix the reranker protocol configuration or the endpoint",
		},
		{
			name:         "unknown protocol errors, never guessed",
			protocol:     "cohere",
			request:      teiRequest,
			response:     teiResponse,
			wantShape:    "neither \"tei\" nor \"llamacpp\"",
			wantRecovery: "fix the reranker protocol configuration to a supported dialect",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			margin, err := DeriveTrafficMargin(tt.protocol, []byte(tt.request), []byte(tt.response), "bike", testAnchors)
			if err == nil {
				t.Fatalf("DeriveTrafficMargin(%q) succeeded with %+v; want a reported mismatch", tt.protocol, margin)
			}
			if !strings.HasPrefix(err.Error(), "reranker margin derivation failed") {
				t.Errorf("error does not name the operation: %q", err.Error())
			}
			if !strings.Contains(err.Error(), tt.protocol) {
				t.Errorf("error does not name the configured dialect %q: %q", tt.protocol, err.Error())
			}
			if !strings.Contains(err.Error(), tt.wantShape) {
				t.Errorf("error %q does not describe the offending shape (%q)", err.Error(), tt.wantShape)
			}
			if !strings.Contains(err.Error(), tt.wantRecovery) {
				t.Errorf("error %q does not carry a recovery clause (%q)", err.Error(), tt.wantRecovery)
			}
		})
	}

	// Empty protocol normalizes to tei, mirroring crossencoder.New.
	margin, err := DeriveTrafficMargin("", []byte(teiRequest), []byte(teiResponse), "bike", testAnchors)
	if err != nil {
		t.Fatalf("DeriveTrafficMargin(empty protocol) failed: %v", err)
	}
	if margin.Dialect != DialectTEI {
		t.Errorf("empty protocol parsed as dialect %q, want %q", margin.Dialect, DialectTEI)
	}
}

func TestDeriveTrafficMarginCoverage(t *testing.T) {
	request := `{"query":"q","texts":["bike chain wear","chess opening"],"raw_scores":false,"return_text":false,"truncate":false}`
	tests := []struct {
		name      string
		response  string
		wantError string
	}{
		{name: "missing index field", response: `[{"score":0.5},{"index":1,"score":0.2}]`, wantError: "omits the index field"},
		{name: "null score", response: `[{"index":0,"score":null},{"index":1,"score":0.2}]`, wantError: "omits the score field"},
		{name: "duplicate index", response: `[{"index":0,"score":0.9},{"index":0,"score":0.1}]`, wantError: "twice"},
		{name: "index out of range", response: `[{"index":0,"score":0.9},{"index":5,"score":0.1}]`, wantError: "outside the request's document range"},
		{name: "fewer entries than documents", response: `[{"index":0,"score":0.9}]`, wantError: "covering 1 of 2"},
		{
			// Three entries for two documents cannot all be in range, so an
			// extra entry surfaces as the out-of-range index it necessarily
			// carries.
			name:      "extra entry errors",
			response:  `[{"index":0,"score":0.9},{"index":1,"score":0.2},{"index":2,"score":0.1}]`,
			wantError: "outside the request's document range",
		},
		{
			// Valid JSON cannot encode a non-finite number, so a NaN literal
			// fails decode; the finiteness guard itself is exercised directly
			// below at the parsed-map seam.
			name:      "NaN literal is rejected",
			response:  `[{"index":0,"score":NaN},{"index":1,"score":0.2}]`,
			wantError: "does not decode",
		},
		{name: "unparseable response body", response: `not-json`, wantError: "does not decode as JSON"},
		{name: "scalar response body", response: `42`, wantError: "neither a JSON object nor a JSON array"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			margin, err := DeriveTrafficMargin("tei", []byte(request), []byte(tt.response), "bike", testAnchors)
			if err == nil {
				t.Fatalf("DeriveTrafficMargin succeeded with %+v; want error", margin)
			}
			if !strings.HasPrefix(err.Error(), "reranker margin derivation failed") {
				t.Errorf("error does not name the operation: %q", err.Error())
			}
			if !strings.Contains(err.Error(), tt.wantError) {
				t.Errorf("error %q does not carry the expected cause (%q)", err.Error(), tt.wantError)
			}
		})
	}

	// llama.cpp: a response object without a results array is incomplete.
	_, err := DeriveTrafficMargin(
		"llamacpp",
		[]byte(`{"model":"m","query":"q","documents":["bike chain wear","chess opening"]}`),
		[]byte(`{"model":"m","object":"list"}`),
		"bike", testAnchors,
	)
	if err == nil || !strings.Contains(err.Error(), "results") {
		t.Errorf("llama.cpp response without results: err = %v, want an error naming the results field", err)
	}

	// An unparseable request body is reported, never guessed.
	_, err = DeriveTrafficMargin("tei", []byte(`[not json`), []byte(`[{"index":0,"score":0.9}]`), "bike", testAnchors)
	if err == nil || !strings.Contains(err.Error(), "does not decode") {
		t.Errorf("unparseable request = err %v, want an error naming the decode failure", err)
	}

	// An empty document list is an invalid exchange: a real recording always
	// reranks at least one document (an empty list makes no HTTP request).
	_, err = DeriveTrafficMargin(
		"tei",
		[]byte(`{"query":"q","texts":[],"raw_scores":false,"return_text":false,"truncate":false}`),
		[]byte(`[]`),
		"bike", testAnchors,
	)
	if err == nil || !strings.Contains(err.Error(), "document list is empty") {
		t.Errorf("empty document list = err %v, want an invalid-exchange error", err)
	}

	// The finiteness guard itself, at the parsed-map seam it guards: valid
	// JSON can never produce these values, so only a direct call reaches it.
	if err := checkMarginCoverage(map[int]float64{0: math.NaN(), 1: 1}, 2, DialectTEI); err == nil || !strings.Contains(err.Error(), "non-finite") {
		t.Errorf("checkMarginCoverage(NaN) = %v, want a non-finite score error", err)
	}
	if err := checkMarginCoverage(map[int]float64{0: math.Inf(1), 1: 1}, 2, DialectTEI); err == nil || !strings.Contains(err.Error(), "non-finite") {
		t.Errorf("checkMarginCoverage(+Inf) = %v, want a non-finite score error", err)
	}
	if err := checkMarginCoverage(map[int]float64{0: 0.5, 1: -0.5}, 2, DialectTEI); err != nil {
		t.Errorf("checkMarginCoverage(full coverage) = %v, want nil", err)
	}
}

func TestDeriveTrafficMarginKeyingAndGap(t *testing.T) {
	t.Run("anchorless document joins neither side", func(t *testing.T) {
		request := `{"query":"q","texts":["bike chain wear","unknown text","chess opening"],"raw_scores":false,"return_text":false,"truncate":false}`
		// The anchorless middle document carries the highest score; it must
		// not leak into either side, so best wrong stays chess's 0.40.
		response := `[{"index":0,"score":0.80},{"index":1,"score":0.99},{"index":2,"score":0.40}]`
		margin, err := DeriveTrafficMargin("tei", []byte(request), []byte(response), "bike", testAnchors)
		if err != nil {
			t.Fatalf("DeriveTrafficMargin failed: %v", err)
		}
		if margin.Documents[1].Assignment.Key != KeyNone || margin.Documents[1].Assignment.Topic != "" {
			t.Errorf("anchorless assignment = %+v, want KeyNone with empty topic", margin.Documents[1].Assignment)
		}
		if !almostEqual(margin.BestExpectedScore, 0.80) {
			t.Errorf("BestExpectedScore = %v, want 0.80", margin.BestExpectedScore)
		}
		if !almostEqual(margin.BestWrongScore, 0.40) {
			t.Errorf("BestWrongScore = %v, want 0.40 (the 0.99 anchorless document joins neither side)", margin.BestWrongScore)
		}
		if !almostEqual(margin.Gap, 0.40) || !margin.Defined {
			t.Errorf("Gap = %v Defined = %v, want 0.40 defined", margin.Gap, margin.Defined)
		}
	})

	t.Run("multi-topic document is unclusterable", func(t *testing.T) {
		request := `{"query":"q","texts":["bike chain and chess board"],"raw_scores":false,"return_text":false,"truncate":false}`
		response := `[{"index":0,"score":0.9}]`
		margin, err := DeriveTrafficMargin("tei", []byte(request), []byte(response), "bike", testAnchors)
		if err != nil {
			t.Fatalf("DeriveTrafficMargin failed: %v", err)
		}
		if margin.Documents[0].Assignment.Key != KeyNone || margin.Documents[0].Assignment.Topic != "" {
			t.Errorf("multi-topic assignment = %+v, want KeyNone with empty topic", margin.Documents[0].Assignment)
		}
		if margin.Defined {
			t.Error("Defined = true, want false (a lone unclusterable document leaves both sides empty)")
		}
	})

	t.Run("only expected-cluster documents leave the gap undefined", func(t *testing.T) {
		request := `{"query":"q","texts":["bike chain wear","bike frame"],"raw_scores":false,"return_text":false,"truncate":false}`
		response := `[{"index":0,"score":0.9},{"index":1,"score":0.7}]`
		margin, err := DeriveTrafficMargin("tei", []byte(request), []byte(response), "bike", testAnchors)
		if err != nil {
			t.Fatalf("DeriveTrafficMargin failed: %v", err)
		}
		if !almostEqual(margin.BestExpectedScore, 0.9) {
			t.Errorf("BestExpectedScore = %v, want 0.9", margin.BestExpectedScore)
		}
		if margin.BestWrongScore != 0 {
			t.Errorf("BestWrongScore = %v, want the zero value (no wrong side)", margin.BestWrongScore)
		}
		if margin.Defined || margin.Gap != 0 {
			t.Errorf("Defined = %v Gap = %v, want undefined with zero gap", margin.Defined, margin.Gap)
		}
	})

	t.Run("only wrong-cluster documents leave the gap undefined", func(t *testing.T) {
		request := `{"query":"q","texts":["chess opening","chess endgame"],"raw_scores":false,"return_text":false,"truncate":false}`
		response := `[{"index":0,"score":0.8},{"index":1,"score":0.3}]`
		margin, err := DeriveTrafficMargin("tei", []byte(request), []byte(response), "bike", testAnchors)
		if err != nil {
			t.Fatalf("DeriveTrafficMargin failed: %v", err)
		}
		if margin.BestExpectedScore != 0 {
			t.Errorf("BestExpectedScore = %v, want the zero value (no expected side)", margin.BestExpectedScore)
		}
		if !almostEqual(margin.BestWrongScore, 0.8) {
			t.Errorf("BestWrongScore = %v, want 0.8", margin.BestWrongScore)
		}
		if margin.Defined || margin.Gap != 0 {
			t.Errorf("Defined = %v Gap = %v, want undefined with zero gap", margin.Defined, margin.Gap)
		}
	})

	t.Run("case-insensitive anchor keys the cluster", func(t *testing.T) {
		request := `{"query":"q","texts":["CHAIN wear","chess opening"],"raw_scores":false,"return_text":false,"truncate":false}`
		response := `[{"index":0,"score":0.6},{"index":1,"score":0.5}]`
		margin, err := DeriveTrafficMargin("tei", []byte(request), []byte(response), "bike", testAnchors)
		if err != nil {
			t.Fatalf("DeriveTrafficMargin failed: %v", err)
		}
		if margin.Documents[0].Assignment.Topic != "bike" || margin.Documents[0].Assignment.Key != KeyAnchors {
			t.Errorf("uppercase-anchor assignment = %+v, want topic bike keyed by anchors", margin.Documents[0].Assignment)
		}
		if !almostEqual(margin.BestExpectedScore, 0.6) || !almostEqual(margin.BestWrongScore, 0.5) || !margin.Defined {
			t.Errorf("margin = %+v, want expected 0.6 wrong 0.5 defined", margin)
		}
	})
}
