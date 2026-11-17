package graphmemory

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

func TestCombinedExtractionReceivesEpisodeReferenceTime(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[],"edges":[]}`
	reference := time.Date(2026, 11, 17, 9, 30, 0, 0, time.UTC)
	_, err := env.g.combinedExtraction(t.Context(), models.EpisodicNode{
		UUID: "episode", GroupID: testGroupID, Content: "Mira joined Acme yesterday.", ValidAt: reference,
	}, nil, "", &extractionStats{})
	requireNoError(t, err)
	calls := env.llm.callList()
	if len(calls) != 1 || !strings.Contains(calls[0].User, utils.FormatPythonISO(reference)) {
		t.Fatalf("combined extraction did not receive its episode reference: %+v", calls)
	}
}

func TestNodeResolutionUsesDisplayedCandidateIDs(t *testing.T) {
	t.Parallel()
	for _, reversed := range []bool{false, true} {
		t.Run(fmt.Sprintf("reversed=%v", reversed), func(t *testing.T) {
			env := newScriptedEnv(t)
			candidates := []models.EntityNode{{UUID: "zulu", Name: "Zulu"}, {UUID: "alpha", Name: "Alpha"}}
			if reversed {
				candidates[0], candidates[1] = candidates[1], candidates[0]
			}
			env.llm.respond = func(call llmCall) (string, bool) {
				if call.Schema != "NodeResolutions" {
					return "", false
				}
				payload := strings.SplitN(strings.SplitN(call.User, "<EXISTING ENTITIES>\n", 2)[1], "\n</EXISTING ENTITIES>", 2)[0]
				var displayed []struct {
					CandidateID *int   `json:"candidate_id"`
					UUID        string `json:"uuid"`
				}
				if err := json.Unmarshal([]byte(payload), &displayed); err != nil {
					t.Fatal(err)
				}
				for _, candidate := range displayed {
					if candidate.UUID == "alpha" {
						if candidate.CandidateID == nil {
							t.Fatal("the actual resolver request has no displayed candidate_id")
						}
						return fmt.Sprintf(`{"entity_resolutions":[{"id":0,"name":"Alpha","duplicate_candidate_id":%d}]}`, *candidate.CandidateID), true
					}
				}
				t.Fatal("the intended candidate is absent from the actual resolver request")
				return "", false
			}
			extracted := []models.EntityNode{{UUID: "new", Name: "A"}}
			resolved := make([]models.EntityNode, 1)
			uuidMap := make(map[string]string)
			requireNoError(t, env.g.resolveNodesWithLLM(t.Context(), "test-dedupe", extracted,
				[][]models.EntityNode{candidates}, resolved, uuidMap, []int{0}, models.EpisodicNode{}, nil))
			if resolved[0].UUID != "alpha" || uuidMap["new"] != "alpha" {
				t.Fatalf("displayed ID mapped to wrong stored entity: %+v, %v", resolved, uuidMap)
			}
		})
	}
}

func TestBatchTimestampReferenceFallbackAndUnknownTime(t *testing.T) {
	t.Parallel()
	for _, known := range []bool{false, true} {
		t.Run(fmt.Sprintf("known_episode_reference=%v", known), func(t *testing.T) {
			env := newScriptedEnv(t)
			env.llm.responses["BatchEdgeTimestamps"] = `{"timestamps":[{"valid_at":null,"invalid_at":null}]}`
			var reference time.Time
			if known {
				reference = time.Date(2026, 11, 17, 11, 30, 0, 0, time.FixedZone("UTC+2", 2*60*60))
			}
			out := bulkExtraction{edges: []models.EntityEdge{{UUID: "fact", Fact: "Mira joined yesterday"}}}
			requireNoError(t, env.g.extractCombinedTimestamps(t.Context(), "test-timestamps", models.EpisodicNode{ValidAt: reference}, &out))
			calls := env.llm.callList()
			payload := strings.SplitN(strings.SplitN(calls[0].User, "<FACTS>\n", 2)[1], "\n</FACTS>", 2)[0]
			var facts []struct {
				ReferenceTime *string `json:"reference_time"`
			}
			if err := json.Unmarshal([]byte(payload), &facts); err != nil {
				t.Fatal(err)
			}
			if known {
				if facts[0].ReferenceTime == nil || *facts[0].ReferenceTime != utils.FormatPythonISO(reference.UTC()) {
					t.Fatalf("episode reference did not reach timestamp input as UTC: %+v", facts)
				}
			} else if facts[0].ReferenceTime != nil {
				t.Fatalf("unknown reference became a fabricated anchor: %+v", facts)
			}
		})
	}
}

func TestBatchTimestampFactsReceiveOwnReferences(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["BatchEdgeTimestamps"] = `{"timestamps":[{"valid_at":null,"invalid_at":null},{"valid_at":null,"invalid_at":null}]}`
	first := time.Date(2026, 11, 17, 9, 30, 0, 0, time.UTC)
	second := first.AddDate(0, 0, 7)
	out := bulkExtraction{edges: []models.EntityEdge{
		{UUID: "first", Fact: "Mira joined Acme yesterday.", ReferenceTime: &first},
		{UUID: "second", Fact: "Mira joined Acme yesterday.", ReferenceTime: &second},
	}}
	requireNoError(t, env.g.extractCombinedTimestamps(t.Context(), "test-timestamps", models.EpisodicNode{}, &out))
	calls := env.llm.callList()
	if len(calls) != 1 {
		t.Fatalf("timestamp calls = %d, want one", len(calls))
	}
	for _, reference := range []time.Time{first, second} {
		if !strings.Contains(calls[0].User, utils.FormatPythonISO(reference)) {
			t.Errorf("per-fact reference %s is absent from actual timestamp request", reference)
		}
	}
}
