package llm_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const (
	testBaseURL      = "https://llm.test/v1"
	testAPIKey       = "test-key"
	testDefaultModel = "default-m"
	testSmallModel   = "small-m"
	testInstruction  = "\n\nRespond in the same language the input was written in; otherwise output English."
	schemaMarker     = "SCHEMAMARKER-7842"
	validContent     = `{"name": "Rijksmuseum", "count": 2}`
)

// recordingDoer is the fake transport: it records every request body
// and answers each call with the same canned chat-completion body.
type recordingDoer struct {
	mu      sync.Mutex
	bodies  []string
	respond string
}

func (d *recordingDoer) Do(req *http.Request) (*http.Response, error) {
	data, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, fmt.Errorf("reading the request body failed: %w", err)
	}
	d.mu.Lock()
	d.bodies = append(d.bodies, string(data))
	d.mu.Unlock()
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     make(http.Header),
		Body:       io.NopCloser(strings.NewReader(d.respond)),
	}, nil
}

func (d *recordingDoer) lastBody(t *testing.T) string {
	t.Helper()
	d.mu.Lock()
	defer d.mu.Unlock()
	if len(d.bodies) == 0 {
		t.Fatal("no request body was recorded; the adapter never reached the transport")
	}
	return d.bodies[len(d.bodies)-1]
}

func (d *recordingDoer) calls() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.bodies)
}

type wireMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type wireRequest struct {
	Model          string        `json:"model"`
	Messages       []wireMessage `json:"messages"`
	Temperature    *float64      `json:"temperature"`
	ResponseFormat *struct {
		Type string `json:"type"`
	} `json:"response_format"`
}

func decodeWire(t *testing.T, body string) wireRequest {
	t.Helper()
	var req wireRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatalf("the recorded request body is not JSON: %v (%q)", err, body)
	}
	return req
}

func wantKind(t *testing.T, err error, want grapherr.Kind) *grapherr.Error {
	t.Helper()
	gerr, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("the error is not a grapherr.Error: %v", err)
	}
	if gerr.Kind != want {
		t.Fatalf("kind = %v, want %v, err: %v", gerr.Kind, want, err)
	}
	return gerr
}

// chatBody builds one canned chat-completion response carrying content.
func chatBody(t *testing.T, content string) string {
	t.Helper()
	encoded, err := json.Marshal(content)
	if err != nil {
		t.Fatalf("marshaling the canned content failed: %v", err)
	}
	return fmt.Sprintf(`{"choices":[{"message":{"content":%s}}]}`, encoded)
}

func mustAdapter(t *testing.T, cfg llm.AdapterConfig) llm.LLMClient {
	t.Helper()
	if cfg.BaseURL == "" {
		cfg.BaseURL = testBaseURL
	}
	if cfg.APIKey == "" {
		cfg.APIKey = testAPIKey
	}
	if cfg.DefaultModel == "" {
		cfg.DefaultModel = testDefaultModel
	}
	if cfg.SmallModel == "" {
		cfg.SmallModel = testSmallModel
	}
	cl, err := llm.NewAdapter(cfg)
	if err != nil {
		t.Fatalf("NewAdapter failed: %v", err)
	}
	return cl
}

func recordingAdapter(t *testing.T, respondContent string) (llm.LLMClient, *recordingDoer) {
	t.Helper()
	rec := &recordingDoer{respond: chatBody(t, respondContent)}
	return mustAdapter(t, llm.AdapterConfig{Doer: rec}), rec
}

// testSchema carries a unique marker in one description plus non-ASCII
// text, so wire assertions can count appends and check escaping.
func testSchema() *llm.Schema {
	return &llm.Schema{
		Name: "TestResponse",
		Properties: []llm.Property{
			{
				Name:        "name",
				Type:        "string",
				Description: fmt.Sprintf("%s: extracted name «café»", schemaMarker),
				Required:    true,
				Title:       "Name",
			},
			{Name: "count", Type: "integer", Title: "Count"},
		},
	}
}

func mustGenerate(t *testing.T, cl llm.LLMClient, tier llm.Tier, msgs []llm.Message) string {
	t.Helper()
	raw, err := cl.Generate(t.Context(), tier, msgs, testSchema())
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	return raw
}

func oneUserMessage() []llm.Message {
	return []llm.Message{{Role: llm.RoleUser, Text: "extract"}}
}

func TestGenerateAppendsSchemaExactlyOnce(t *testing.T) {
	t.Parallel()
	cl, rec := recordingAdapter(t, validContent)
	msgs := []llm.Message{
		{Role: llm.RoleSystem, Text: "You extract entities."},
		{Role: llm.RoleUser, Text: "Extract from: the museum opened in 1885."},
	}
	mustGenerate(t, cl, llm.TierDefault, msgs)
	body := rec.lastBody(t)
	if n := strings.Count(body, schemaMarker); n != 1 {
		t.Fatalf("schema marker appears %d times in the wire body, want exactly 1", n)
	}
	wire := decodeWire(t, body)
	if len(wire.Messages) != 2 {
		t.Fatalf("wire carries %d messages, want 2", len(wire.Messages))
	}
	final := wire.Messages[1]
	if final.Role != "user" {
		t.Fatalf("final message role = %q, want user", final.Role)
	}
	if !strings.Contains(final.Content, schemaMarker) {
		t.Fatalf("schema text missing from the final message: %q", final.Content)
	}
	if strings.Contains(wire.Messages[0].Content, schemaMarker) {
		t.Fatalf("schema text leaked into message 0: %q", wire.Messages[0].Content)
	}
}

func TestGenerateSchemaUsesASCIIEscapeMode(t *testing.T) {
	t.Parallel()
	cl, rec := recordingAdapter(t, validContent)
	mustGenerate(t, cl, llm.TierDefault, oneUserMessage())
	content := decodeWire(t, rec.lastBody(t)).Messages[0].Content
	if !strings.Contains(content, `\u00abcaf\u00e9\u00bb`) {
		t.Fatalf("the schema description is not ASCII-escaped: %q", content)
	}
	if strings.Contains(content, "café") {
		t.Fatalf("raw non-ASCII leaked into the schema append: %q", content)
	}
}

func TestGenerateJSONModeTrue(t *testing.T) {
	t.Parallel()
	cl, rec := recordingAdapter(t, validContent)
	mustGenerate(t, cl, llm.TierDefault, oneUserMessage())
	wire := decodeWire(t, rec.lastBody(t))
	if wire.ResponseFormat == nil || wire.ResponseFormat.Type != "json_object" {
		t.Fatalf("response_format = %+v, want {type: json_object}", wire.ResponseFormat)
	}
}

func TestGenerateStripsCodeFences(t *testing.T) {
	t.Parallel()
	fenced := fmt.Sprintf("```json\n%s\n```", validContent)
	cl, _ := recordingAdapter(t, fenced)
	raw := mustGenerate(t, cl, llm.TierDefault, oneUserMessage())
	if raw != validContent {
		t.Fatalf("fence-stripped content = %q, want %q", raw, validContent)
	}
}

func TestTrailingProseIsDecodeFailureNotValidation(t *testing.T) {
	t.Parallel()
	cl, _ := recordingAdapter(t, fmt.Sprintf("%s and that is all", validContent))
	_, err := cl.Generate(t.Context(), llm.TierDefault, oneUserMessage(), testSchema())
	// Undecodable content is the retryable decode class, never a schema
	// violation.
	_ = wantKind(t, err, grapherr.KindTransport)
}

func TestGenerateValidatesLocally(t *testing.T) {
	t.Parallel()
	t.Run("missing required property is named", func(t *testing.T) {
		t.Parallel()
		cl, _ := recordingAdapter(t, `{"count": 1}`)
		_, err := cl.Generate(t.Context(), llm.TierDefault, oneUserMessage(), testSchema())
		_ = wantKind(t, err, grapherr.KindValidation)
		if !strings.Contains(err.Error(), `"name"`) {
			t.Fatalf("the error does not name the missing property: %v", err)
		}
	})
	t.Run("wrong type rejected", func(t *testing.T) {
		t.Parallel()
		cl, _ := recordingAdapter(t, `{"name": 42}`)
		_, err := cl.Generate(t.Context(), llm.TierDefault, oneUserMessage(), testSchema())
		_ = wantKind(t, err, grapherr.KindValidation)
		if !strings.Contains(err.Error(), `"name"`) {
			t.Fatalf("the error does not name the mistyped property: %v", err)
		}
	})
	t.Run("null rejected when not nullable", func(t *testing.T) {
		t.Parallel()
		cl, _ := recordingAdapter(t, `{"name": null}`)
		_, err := cl.Generate(t.Context(), llm.TierDefault, oneUserMessage(), testSchema())
		_ = wantKind(t, err, grapherr.KindValidation)
	})
	t.Run("null accepted when nullable", func(t *testing.T) {
		t.Parallel()
		schema := &llm.Schema{
			Name:       "NullOk",
			Properties: []llm.Property{{Name: "note", Type: "string", Nullable: true, Title: "Note"}},
		}
		cl, _ := recordingAdapter(t, `{"note": null}`)
		if _, err := cl.Generate(t.Context(), llm.TierDefault, oneUserMessage(), schema); err != nil {
			t.Fatalf("nullable null must validate: %v", err)
		}
	})
	t.Run("non object response rejected", func(t *testing.T) {
		t.Parallel()
		cl, _ := recordingAdapter(t, `["name"]`)
		_, err := cl.Generate(t.Context(), llm.TierDefault, oneUserMessage(), testSchema())
		_ = wantKind(t, err, grapherr.KindValidation)
	})
}

func TestTierRoutingSmallModelClasses(t *testing.T) {
	t.Parallel()
	classes := []string{
		"node attributes",
		"node batch summaries",
		"edge attributes",
		"edge dedupe",
		"edge timestamps",
		"batch timestamps",
	}
	for _, class := range classes {
		t.Run(class, func(t *testing.T) {
			t.Parallel()
			cl, rec := recordingAdapter(t, validContent)
			mustGenerate(t, cl, llm.TierSmall, oneUserMessage())
			wire := decodeWire(t, rec.lastBody(t))
			if wire.Model != testSmallModel {
				t.Fatalf("%s: model = %q, want small-tier %q", class, wire.Model, testSmallModel)
			}
		})
	}
}

func TestTierRoutingDefaultOtherwise(t *testing.T) {
	t.Parallel()
	classes := []string{
		"combined node and edge extraction",
		"node extraction",
		"edge extraction",
		"node resolution",
		"entity summarization",
	}
	for _, class := range classes {
		t.Run(class, func(t *testing.T) {
			t.Parallel()
			cl, rec := recordingAdapter(t, validContent)
			mustGenerate(t, cl, llm.TierDefault, oneUserMessage())
			wire := decodeWire(t, rec.lastBody(t))
			if wire.Model != testDefaultModel {
				t.Fatalf("%s: model = %q, want default-tier %q", class, wire.Model, testDefaultModel)
			}
		})
	}
	t.Run("unknown tier value resolves to default", func(t *testing.T) {
		t.Parallel()
		cl, rec := recordingAdapter(t, validContent)
		mustGenerate(t, cl, llm.Tier(2), oneUserMessage())
		wire := decodeWire(t, rec.lastBody(t))
		if wire.Model != testDefaultModel {
			t.Fatalf("model = %q, want default-tier %q for an unknown tier", wire.Model, testDefaultModel)
		}
	})
}

func TestTemperatureOmittedForReasoningFamilies(t *testing.T) {
	t.Parallel()
	for _, model := range []string{"gpt-5-mini", "o3-mini"} {
		t.Run(model, func(t *testing.T) {
			t.Parallel()
			rec := &recordingDoer{respond: chatBody(t, validContent)}
			cl := mustAdapter(t, llm.AdapterConfig{DefaultModel: model, Doer: rec})
			mustGenerate(t, cl, llm.TierDefault, oneUserMessage())
			wire := decodeWire(t, rec.lastBody(t))
			if wire.Temperature != nil {
				t.Fatalf("temperature = %v on the wire for %q, want the field omitted", *wire.Temperature, model)
			}
		})
	}
}

func TestTemperaturePresentExactlyOneForNonReasoningModels(t *testing.T) {
	t.Parallel()
	rec := &recordingDoer{respond: chatBody(t, validContent)}
	cl := mustAdapter(t, llm.AdapterConfig{DefaultModel: "gpt-4o-mini", Doer: rec})
	mustGenerate(t, cl, llm.TierDefault, oneUserMessage())
	wire := decodeWire(t, rec.lastBody(t))
	if wire.Temperature == nil {
		t.Fatal("temperature is absent from the wire for a non-reasoning model, want exactly 1")
	}
	if *wire.Temperature != 1 {
		t.Fatalf("temperature = %v, want exactly 1", *wire.Temperature)
	}
}

func TestExtractionLanguageAppendedToMessageZero(t *testing.T) {
	t.Parallel()
	t.Run("single message follows schema text", func(t *testing.T) {
		t.Parallel()
		rec := &recordingDoer{respond: chatBody(t, validContent)}
		cl := mustAdapter(t, llm.AdapterConfig{LanguageInstruction: testInstruction, Doer: rec})
		mustGenerate(t, cl, llm.TierDefault, oneUserMessage())
		content := decodeWire(t, rec.lastBody(t)).Messages[0].Content
		if !strings.HasSuffix(content, testInstruction) {
			t.Fatalf("message 0 does not end with the language instruction: %q", content)
		}
		schemaAt := strings.Index(content, schemaMarker)
		instrAt := strings.LastIndex(content, testInstruction)
		if schemaAt < 0 || instrAt < 0 || schemaAt > instrAt {
			t.Fatalf("on single-message calls the instruction must follow the schema text: %q", content)
		}
	})
	t.Run("multi message", func(t *testing.T) {
		t.Parallel()
		rec := &recordingDoer{respond: chatBody(t, validContent)}
		cl := mustAdapter(t, llm.AdapterConfig{LanguageInstruction: testInstruction, Doer: rec})
		msgs := []llm.Message{
			{Role: llm.RoleSystem, Text: "You extract entities."},
			{Role: llm.RoleUser, Text: "Extract from: the museum opened in 1885."},
		}
		mustGenerate(t, cl, llm.TierDefault, msgs)
		wire := decodeWire(t, rec.lastBody(t))
		if !strings.HasSuffix(wire.Messages[0].Content, testInstruction) {
			t.Fatalf("message 0 does not end with the language instruction: %q", wire.Messages[0].Content)
		}
		if strings.Contains(wire.Messages[0].Content, schemaMarker) {
			t.Fatalf("schema text leaked into message 0: %q", wire.Messages[0].Content)
		}
		if !strings.Contains(wire.Messages[1].Content, schemaMarker) {
			t.Fatalf("schema text missing from the final message: %q", wire.Messages[1].Content)
		}
	})
}

func TestInputCleanupOnWire(t *testing.T) {
	t.Parallel()
	cl, rec := recordingAdapter(t, validContent)
	unclean := "A\u200bB\x00C\nD\tE\ufeffF\xffGZ\x7fW"
	mustGenerate(t, cl, llm.TierDefault, []llm.Message{{Role: llm.RoleUser, Text: unclean}})
	content := decodeWire(t, rec.lastBody(t)).Messages[0].Content
	// Zero-width marks, the BOM, NUL and the invalid byte are gone;
	// newline, tab and DEL survive (DEL is >= 32).
	if !strings.Contains(content, "ABC\nD\tEFGZ\x7fW") {
		t.Fatalf("the cleaned text is missing from the wire content: %q", content)
	}
	for _, bad := range []string{"\u200b", "\x00", "\ufeff", "\ufffd"} {
		if strings.Contains(content, bad) {
			t.Fatalf("the wire content still carries removed noise %q: %q", bad, content)
		}
	}
}

func TestGenerateEmptyContentIsRetryableClass(t *testing.T) {
	t.Parallel()
	cl, _ := recordingAdapter(t, "")
	_, err := cl.Generate(t.Context(), llm.TierDefault, oneUserMessage(), testSchema())
	// An empty body is a transient server class, not a schema violation.
	_ = wantKind(t, err, grapherr.KindTransport)
}

func TestGenerateRejectsSchemalessCall(t *testing.T) {
	t.Parallel()
	t.Run("nil schema", func(t *testing.T) {
		t.Parallel()
		cl, rec := recordingAdapter(t, validContent)
		_, err := cl.Generate(t.Context(), llm.TierDefault, oneUserMessage(), nil)
		_ = wantKind(t, err, grapherr.KindValidation)
		if rec.calls() != 0 {
			t.Fatalf("a schemaless call must not reach the transport, got %d requests", rec.calls())
		}
	})
	t.Run("zero properties", func(t *testing.T) {
		t.Parallel()
		cl, rec := recordingAdapter(t, validContent)
		_, err := cl.Generate(t.Context(), llm.TierDefault, oneUserMessage(), &llm.Schema{Name: "Empty"})
		_ = wantKind(t, err, grapherr.KindValidation)
		if rec.calls() != 0 {
			t.Fatalf("a zero-property call must not reach the transport, got %d requests", rec.calls())
		}
	})
}

func TestGenerateCancelledContextSurfaces(t *testing.T) {
	t.Parallel()
	cl, rec := recordingAdapter(t, validContent)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err := cl.Generate(ctx, llm.TierDefault, oneUserMessage(), testSchema())
	_ = wantKind(t, err, grapherr.KindCancelled)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("the returned error does not match context.Canceled: %v", err)
	}
	if rec.calls() != 0 {
		t.Fatalf("a canceled call must not reach the transport, got %d requests", rec.calls())
	}
}

func TestNewAdapterValidatesConfig(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		cfg  llm.AdapterConfig
		want string
	}{
		{"missing default model", llm.AdapterConfig{SmallModel: "s", APIKey: "k", BaseURL: testBaseURL}, "DefaultModel"},
		{"missing small model", llm.AdapterConfig{DefaultModel: "d", APIKey: "k", BaseURL: testBaseURL}, "SmallModel"},
		{"missing api key", llm.AdapterConfig{DefaultModel: "d", SmallModel: "s", BaseURL: testBaseURL}, "APIKey"},
		{"relative base url", llm.AdapterConfig{DefaultModel: "d", SmallModel: "s", APIKey: "k", BaseURL: "llm.test/v1"}, "BaseURL"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			_, err := llm.NewAdapter(c.cfg)
			gerr := wantKind(t, err, grapherr.KindValidation)
			if !strings.Contains(gerr.Error(), c.want) {
				t.Fatalf("the error does not name %q: %v", c.want, err)
			}
		})
	}
}

func TestSchemaSerializePinnedShapes(t *testing.T) {
	t.Parallel()
	t.Run("EdgeTimestamps", func(t *testing.T) {
		t.Parallel()
		s := &llm.Schema{
			Name:        "EdgeTimestamps",
			Description: "Temporal bounds extracted from a fact.",
			Properties: []llm.Property{
				{
					Name:        "valid_at",
					Type:        "string",
					Title:       "Valid At",
					Description: "When the fact became true. Future-tense plans/promises use the reference time, not the future occurrence date. ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z)",
					Nullable:    true,
					HasDefault:  true,
				},
				{
					Name:        "invalid_at",
					Type:        "string",
					Title:       "Invalid At",
					Description: "When the fact stopped being true. Soft deadlines are not invalid_at values. ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z)",
					Nullable:    true,
					HasDefault:  true,
				},
			},
		}
		got, err := s.Serialize()
		if err != nil {
			t.Fatalf("Serialize failed: %v", err)
		}
		want := `{"description": "Temporal bounds extracted from a fact.", "properties": {"valid_at": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "description": "When the fact became true. Future-tense plans/promises use the reference time, not the future occurrence date. ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z)", "title": "Valid At"}, "invalid_at": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "description": "When the fact stopped being true. Soft deadlines are not invalid_at values. ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z)", "title": "Invalid At"}}, "title": "EdgeTimestamps", "type": "object"}`
		if got != want {
			t.Fatalf("serialized schema mismatch:\ngot  %s\nwant %s", got, want)
		}
	})
	t.Run("SummarizedEntities", func(t *testing.T) {
		t.Parallel()
		s := &llm.Schema{
			Name: "SummarizedEntities",
			Properties: []llm.Property{
				{
					Name:        "summaries",
					Type:        "array",
					Title:       "Summaries",
					Description: "List of entity summaries. Only include entities that need summary updates.",
					Required:    true,
					Items:       &llm.Items{Ref: "SummarizedEntity"},
				},
			},
			Defs: []llm.Def{
				{
					Name: "SummarizedEntity",
					Properties: []llm.Property{
						{Name: "name", Type: "string", Title: "Name", Description: "Name of the entity being summarized", Required: true},
						{Name: "summary", Type: "string", Title: "Summary", Description: "Updated summary for the entity", Required: true},
					},
				},
			},
		}
		got, err := s.Serialize()
		if err != nil {
			t.Fatalf("Serialize failed: %v", err)
		}
		want := `{"$defs": {"SummarizedEntity": {"properties": {"name": {"description": "Name of the entity being summarized", "title": "Name", "type": "string"}, "summary": {"description": "Updated summary for the entity", "title": "Summary", "type": "string"}}, "required": ["name", "summary"], "title": "SummarizedEntity", "type": "object"}}, "properties": {"summaries": {"description": "List of entity summaries. Only include entities that need summary updates.", "items": {"$ref": "#/$defs/SummarizedEntity"}, "title": "Summaries", "type": "array"}}, "required": ["summaries"], "title": "SummarizedEntities", "type": "object"}`
		if got != want {
			t.Fatalf("serialized schema mismatch:\ngot  %s\nwant %s", got, want)
		}
	})
}

func TestNewDynamicSchemaPinnedShape(t *testing.T) {
	t.Parallel()
	entries := []models.SchemaEntry{
		{Name: "lieu", Type: "string", Description: "Endroit principal, par exemple «café»", Nullable: true, HasDefault: true}, //nolint:misspell // deliberate French sample text
		{Name: "annees", Type: "string[]", Description: "Années couvertes par la fiche", Nullable: true, HasDefault: true},
	}
	s := llm.NewDynamicSchema("NonAsciiDescriptionModel", entries)
	s.Description = "A custom descriptor carrying non-ASCII text in field descriptions."
	got, err := s.Serialize()
	if err != nil {
		t.Fatalf("Serialize failed: %v", err)
	}
	want := `{"description": "A custom descriptor carrying non-ASCII text in field descriptions.", "properties": {"lieu": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "description": "Endroit principal, par exemple \u00abcaf\u00e9\u00bb", "title": "Lieu"}, "annees": {"anyOf": [{"items": {"type": "string"}, "type": "array"}, {"type": "null"}], "default": null, "description": "Ann\u00e9es couvertes par la fiche", "title": "Annees"}}, "title": "NonAsciiDescriptionModel", "type": "object"}` //nolint:misspell // deliberate French sample text
	if got != want {
		t.Fatalf("serialized dynamic schema mismatch:\ngot  %s\nwant %s", got, want)
	}
}

func TestCleanInputRemovesPinnedNoise(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		in   string
		want string
	}{
		{"keeps newlines returns tabs", "a\nb\rc\td", "a\nb\rc\td"},
		{"keeps del", "a\x7fb", "a\x7fb"},
		{"drops zero width", "a\u200bb\u200cc\u200dd", "abcd"},
		{"drops bom and word joiner", "a\ufeffb\u2060c", "abc"},
		{"drops other control", "a\x01b\x1fc", "abc"},
		{"drops invalid utf8 bytes", "a\xffb\xcdc", "abc"},
		{"keeps an encoded replacement char", "a\ufffdb", "a\ufffdb"},
		{"empty", "", ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			if got := llm.CleanInput(c.in); got != c.want {
				t.Fatalf("CleanInput(%q) = %q, want %q", c.in, got, c.want)
			}
		})
	}
}

// TestDynamicSchemaDefaultsSerializeAsValues pins default serialization:
// a carried default renders as its real value (zero, false and empty
// included), typed array defaults widen to JSON arrays, and only a nil
// Default renders the pinned explicit-null form. Expected bytes follow
// Python json.dumps of the equivalent pydantic model_json_schema.
func TestDynamicSchemaDefaultsSerializeAsValues(t *testing.T) {
	t.Parallel()
	entries := []models.SchemaEntry{
		{Name: "count", Type: "integer", HasDefault: true, Default: int64(5)},
		{Name: "zero", Type: "integer", HasDefault: true, Default: int64(0)},
		{Name: "ratio", Type: "number", HasDefault: true, Default: float64(0.5)},
		{Name: "origin", Type: "number", HasDefault: true, Default: float64(0)},
		{Name: "active", Type: "boolean", HasDefault: true, Default: false},
		{Name: "tags", Type: "string[]", HasDefault: true, Default: []string{"none"}},
		{Name: "empty", Type: "string[]", HasDefault: true, Default: []string{}},
		{Name: "plain", Type: "string"},
		{Name: "note", Type: "string", Nullable: true, HasDefault: true, Default: "n/a"},
	}
	s := llm.NewDynamicSchema("DefaultsModel", entries)
	got, err := s.Serialize()
	if err != nil {
		t.Fatalf("Serialize failed: %v", err)
	}
	want := `{"properties": {"count": {"default": 5, "title": "Count", "type": "integer"}, "zero": {"default": 0, "title": "Zero", "type": "integer"}, "ratio": {"default": 0.5, "title": "Ratio", "type": "number"}, "origin": {"default": 0.0, "title": "Origin", "type": "number"}, "active": {"default": false, "title": "Active", "type": "boolean"}, "tags": {"default": ["none"], "items": {"type": "string"}, "title": "Tags", "type": "array"}, "empty": {"default": [], "items": {"type": "string"}, "title": "Empty", "type": "array"}, "plain": {"title": "Plain", "type": "string"}, "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": "n/a", "title": "Note"}}, "title": "DefaultsModel", "type": "object"}`
	if got != want {
		t.Fatalf("serialized defaults mismatch:\ngot  %s\nwant %s", got, want)
	}
}
