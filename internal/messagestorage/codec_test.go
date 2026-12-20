package messagestorage

import (
	"bytes"
	"encoding/json"
	"errors"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"testing"
)

func TestRecordContract(t *testing.T) {
	for _, row := range []string{`{"v":null}`, `{"v":1.0}`, `{"role":"user","text":"x","role":"assistant"}`, `{"role":"user","text":"x","data":{}}`, `{"role":"user","text":null}`} {
		if _, err := Decode([]byte(row)); !errors.Is(err, ErrInvalidRecord) {
			t.Fatalf("accepted %s: %v", row, err)
		}
	}
	row := []byte(`{"role":"user","text":"verbatim","unknown":9007199254740993,"instructions":"private"}`)
	m, err := Decode(row)
	if err != nil {
		t.Fatal(err)
	}
	row[0] = 'x'
	encoded, err := Encode(m)
	if err != nil || encoded[0] != '{' {
		t.Fatal(err)
	}
	patched, err := SetTimestamp(encoded, "now")
	if err != nil || !bytes.Contains(patched, []byte("9007199254740993")) {
		t.Fatal(err)
	}
	local, err := Encode(models.Message{Role: "user", Text: "x", ReplyContext: "context"})
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := Decode(local)
	if err != nil || decoded.ReplyContext != "context" {
		t.Fatal(err)
	}
}

func TestNativeAndForeignRecords(t *testing.T) {
	native := []byte(`{"role":"assistant","content":null,"reasoning_content":"private","extra":{"n":9007199254740993},"tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"broken{"}}]}`)
	m, err := NewGeneration(models.Message{}, Origin{API: "openai_chat", Backend: "stable", Model: "m"}, []json.RawMessage{native}, nil)
	if err != nil {
		t.Fatal(err)
	}
	p, err := Project(m)
	if err != nil || len(p.Parts) != 1 {
		t.Fatal(err)
	}
	call := p.Parts[0].(llms.ToolCall)
	if call.FunctionCall.Arguments != "broken{" {
		t.Fatal("arguments changed")
	}
	tool, err := NewToolResult(models.Message{}, "a", "f", "fact", nil)
	if err != nil {
		t.Fatal(err)
	}
	split, err := ValidateAndAdjustSplit([]models.Message{m, tool}, 1)
	if err != nil || split != 2 {
		t.Fatalf("%d %v", split, err)
	}
	if _, err = ValidateAndAdjustSplit([]models.Message{m}, 0); err == nil {
		t.Fatal("unfinished accepted")
	}
	foreign, err := NewGeneration(models.Message{}, Origin{API: "anthropic_messages", Backend: "b", Model: "m"}, []json.RawMessage{json.RawMessage(`{"type":"thinking","signature":"secret"}`)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := Encode(foreign)
	if err != nil || !bytes.Contains(raw, []byte("secret")) {
		t.Fatal(err)
	}
	if _, err = Project(foreign); !errors.Is(err, ErrUnsupportedProjection) {
		t.Fatal(err)
	}
}

func TestParallelSplitAndResultValidation(t *testing.T) {
	generation, err := NewGeneration(models.Message{}, Origin{API: "openai_chat", Backend: "b", Model: "m"}, []json.RawMessage{json.RawMessage(`{"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"b","type":"function","function":{"name":"f","arguments":"{}"}}]}`)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	a, _ := NewToolResult(models.Message{}, "a", "f", "a", nil)
	b, _ := NewToolResult(models.Message{}, "b", "f", "b", nil)
	rows := []models.Message{{Role: "user", Text: "x"}, generation, a, b, {Role: "assistant", Text: "done"}}
	for split, want := range []int{0, 1, 4, 4, 4, 5} {
		got, err := ValidateAndAdjustSplit(rows, split)
		if err != nil || got != want {
			t.Fatalf("cut %d = %d, want %d, error %v", split, got, want, err)
		}
	}
	for _, invalidRows := range [][]models.Message{{generation, b, a}, {generation, a, a}, {generation, a}, {a}, {generation, a, b, b}} {
		if _, err := ValidateAndAdjustSplit(invalidRows, 0); err == nil {
			t.Fatal("accepted broken group")
		}
	}
	if _, err := ValidateAndAdjustSplit([]models.Message{generation, a, b, generation, a, b}, 0); err != nil {
		t.Fatal(err)
	}
}

func TestRejectCaseFoldedSchemaFields(t *testing.T) {
	rows := []string{
		`{"role":"user","ROLE":"assistant","text":"x"}`,
		`{"role":"user","text":"x","V":1}`,
		`{"role":"user","text":"x","TEXT":"changed"}`,
		`{"role":"user","text":"x","Provider_Content":{}}`,
		`{"v":1,"role":"assistant","data":{"origin":{"api":"openai_chat","API":"anthropic_messages","backend":"b","model":"m"},"items":[{"role":"assistant","content":"x"}]}}`,
		`{"v":1,"role":"assistant","data":{"origin":{"api":"openai_chat","backend":"b","model":"m"},"items":[{"role":"assistant","ROLE":"user","content":"x"}]}}`,
		`{"v":1,"role":"assistant","data":{"origin":{"api":"openai_chat","backend":"b","model":"m"},"items":[{"role":"assistant","content":"x"}],"synthetic_calls":[{"call_id":"a","CALL_ID":"b","name":"f","arguments":"{}","source":"steering"}]}}`,
	}
	for _, row := range rows {
		if _, err := Decode([]byte(row)); !errors.Is(err, ErrInvalidRecord) {
			t.Fatalf("accepted ambiguous row %s: %v", row, err)
		}
	}
	row := []byte(`{"role":"user","text":"x","Unrecognized":{"ROLE":"opaque"}}`)
	m, err := Decode(row)
	if err != nil {
		t.Fatal(err)
	}
	encoded, err := Encode(m)
	if err != nil || !bytes.Equal(row, encoded) {
		t.Fatal("unknown metadata changed", err)
	}
}

func TestGenerationRejectsDuplicateCallIDsBeforeAcceptance(t *testing.T) {
	call := `{"id":"a","type":"function","function":{"name":"f","arguments":"broken{"}}`
	for _, tc := range []struct {
		name      string
		calls     string
		synthetic []SyntheticCall
	}{
		{name: "duplicate native", calls: call + "," + call},
		{name: "native synthetic collision", calls: call, synthetic: []SyntheticCall{{CallID: "a", Name: "incoming_message", Arguments: "{}", Source: "steering"}}},
		{name: "duplicate synthetic", synthetic: []SyntheticCall{{CallID: "a", Name: "incoming_message", Arguments: "{}", Source: "steering"}, {CallID: "a", Name: "incoming_message", Arguments: "{}", Source: "steering"}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			native := json.RawMessage(`{"role":"assistant","content":null,"tool_calls":[` + tc.calls + `]}`)
			if _, err := NewGeneration(models.Message{}, Origin{API: "openai_chat", Backend: "b", Model: "m"}, []json.RawMessage{native}, tc.synthetic); !errors.Is(err, ErrInvalidRecord) {
				t.Fatalf("accepted duplicate ID: %v", err)
			}
		})
	}
}

func TestChatNullableReasoning(t *testing.T) {
	for _, fields := range []string{`"reasoning_content":null`, `"reasoning":null`, `"reasoning_content":null,"reasoning":"fallback"`, `"reasoning_content":"primary","reasoning":null`} {
		raw := []byte(`{"v":1,"role":"assistant","data":{"origin":{"api":"openai_chat","backend":"test","model":"m"},"items":[{"role":"assistant","content":"answer",` + fields + `}]}}`)
		m, err := Decode(raw)
		if err != nil {
			t.Fatalf("%s: %v", fields, err)
		}
		got, err := Encode(m)
		if err != nil || !bytes.Equal(raw, got) {
			t.Fatalf("capture changed: %s %v", got, err)
		}
		p, err := Project(m)
		if err != nil {
			t.Fatal(err)
		}
		want := ""
		if bytes.Contains(raw, []byte(`"fallback"`)) {
			want = "fallback"
		}
		if bytes.Contains(raw, []byte(`"primary"`)) {
			want = "primary"
		}
		if p.ReasoningContent != want {
			t.Fatalf("got %q want %q", p.ReasoningContent, want)
		}
	}
	for _, value := range []string{`123`, `{}`, `[]`, `true`} {
		raw := []byte(`{"v":1,"role":"assistant","data":{"origin":{"api":"openai_chat","backend":"test","model":"m"},"items":[{"role":"assistant","content":"answer","reasoning_content":` + value + `}]}}`)
		if _, err := Decode(raw); !errors.Is(err, ErrInvalidRecord) {
			t.Fatalf("accepted %s", value)
		}
	}
	if _, err := Decode([]byte(`{"role":"assistant","text":"x","reasoning_content":null}`)); !errors.Is(err, ErrInvalidRecord) {
		t.Fatal("legacy null accepted")
	}
}
