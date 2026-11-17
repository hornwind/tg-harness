package prompts

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestDedupeNodeCandidatesHaveExplicitIDs(t *testing.T) {
	t.Parallel()
	candidates := []NodeRef{{UUID: "zulu", Name: "Zulu"}, {UUID: "alpha", Name: "Alpha"}}
	for _, batch := range []bool{false, true} {
		var user string
		var err error
		if batch {
			_, user, err = RenderDedupeNodes(DedupeNodesInput{ExtractedNodes: []NodeRef{{UUID: "new", Name: "A"}}, ExistingNodes: candidates})
		} else {
			_, user, err = RenderDedupeNode(DedupeNodeInput{ExtractedNode: NodeRef{UUID: "new", Name: "A"}, ExistingNodes: candidates})
		}
		if err != nil {
			t.Fatal(err)
		}
		payload := strings.SplitN(strings.SplitN(user, "<EXISTING ENTITIES>\n", 2)[1], "\n</EXISTING ENTITIES>", 2)[0]
		var got []struct {
			CandidateID *int   `json:"candidate_id"`
			UUID        string `json:"uuid"`
		}
		if err := json.Unmarshal([]byte(payload), &got); err != nil {
			t.Fatal(err)
		}
		if len(got) != len(candidates) {
			t.Fatalf("batch=%v rendered %d candidates, want %d", batch, len(got), len(candidates))
		}
		for i, candidate := range got {
			if candidate.CandidateID == nil || *candidate.CandidateID != i || candidate.UUID != candidates[i].UUID {
				t.Errorf("batch=%v candidate %d = %+v; want displayed ID %d mapped to %q", batch, i, candidate, i, candidates[i].UUID)
			}
		}
		tag := "NEW ENTITY"
		if batch {
			tag = "ENTITIES"
		}
		extracted := strings.SplitN(strings.SplitN(user, "<"+tag+">\n", 2)[1], "\n</"+tag+">", 2)[0]
		if strings.Contains(extracted, `"candidate_id"`) {
			t.Fatalf("batch=%v assigned existing-candidate IDs to extracted nodes", batch)
		}
	}
}

func TestResolveEdgeExamplesPreserveCompatibleRefinement(t *testing.T) {
	t.Parallel()
	_, user, err := RenderResolveEdge(ResolveEdgeInput{})
	if err != nil {
		t.Fatal(err)
	}
	start := strings.Index(user, `NEW FACT: "Alice works at Acme Corp as a senior engineer"`)
	if start < 0 {
		t.Fatal("the compatible refinement counterexample is missing")
	}
	result := strings.SplitN(user[start:], "\n\n", 2)[0]
	if !strings.Contains(result, "contradicted_facts=[]") {
		t.Fatalf("compatible role refinement must not invalidate the stored fact: %s", result)
	}
	if !strings.Contains(user, "no longer works there") {
		t.Fatal("the explicit cessation example is missing")
	}
}

func TestTimestampBatchRendersMissingAndDistinctReferences(t *testing.T) {
	t.Parallel()
	_, user, err := RenderEdgeTimestampsBatch(EdgeTimestampsBatchInput{Facts: []TimestampFact{
		{Fact: "Mira joined yesterday", ReferenceTime: "2026-11-17T09:30:00Z"},
		{Fact: "Mira joined yesterday", ReferenceTime: "2026-11-24T09:30:00Z"},
		{Fact: "Mira joined on November 1, 2026"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	payload := strings.SplitN(strings.SplitN(user, "<FACTS>\n", 2)[1], "\n</FACTS>", 2)[0]
	var got []struct {
		Fact          string  `json:"fact"`
		ReferenceTime *string `json:"reference_time"`
	}
	if err := json.Unmarshal([]byte(payload), &got); err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 || got[0].ReferenceTime == nil || *got[0].ReferenceTime != "2026-11-17T09:30:00Z" ||
		got[1].ReferenceTime == nil || *got[1].ReferenceTime != "2026-11-24T09:30:00Z" || got[2].ReferenceTime != nil {
		t.Fatalf("timestamp input lost per-fact anchors: %+v", got)
	}
	if !strings.Contains(user, "preserving absolute dates stated in the fact") ||
		!strings.Contains(user, "bounds that depend on that anchor null") {
		t.Fatal("missing-reference instructions must distinguish absolute dates from anchor-dependent bounds")
	}
}

func TestCombinedExtractionWithoutReferenceDoesNotInventAnchor(t *testing.T) {
	t.Parallel()
	_, user, err := RenderCombinedExtract(CombinedExtractInput{EpisodeContent: "Mira joined yesterday"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(user, "<REFERENCE TIME>\nnull\n</REFERENCE TIME>") ||
		!strings.Contains(user, "preserve unresolved relative wording instead of guessing dates") {
		t.Fatal("an absent episode reference must be explicit and must not encourage a guessed date")
	}
}
