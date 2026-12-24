package messagestorage

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

var ErrInvalidRecord = errors.New("invalid message record")
var ErrUnsupportedProjection = errors.New("unsupported message projection")

type Origin struct {
	API     string `json:"api"`
	Backend string `json:"backend"`
	Model   string `json:"model"`
}
type SyntheticCall struct {
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	Source    string `json:"source"`
}
type object map[string]json.RawMessage

func invalid(reason string) error { return fmt.Errorf("%w: %s", ErrInvalidRecord, reason) }

// objectAt rejects duplicate keys so dispatch and validation have one interpretation.
func objectAt(raw []byte) (object, error) {
	d := json.NewDecoder(bytes.NewReader(raw))
	token, err := d.Token()
	if err != nil || token != json.Delim('{') {
		return nil, invalid("expected object")
	}
	out := object{}
	for d.More() {
		key, err := d.Token()
		if err != nil {
			return nil, invalid("object key")
		}
		name := key.(string)
		if _, exists := out[name]; exists {
			return nil, invalid("duplicate field")
		}
		var value json.RawMessage
		if err = d.Decode(&value); err != nil {
			return nil, invalid("object value")
		}
		out[name] = value
	}
	if _, err = d.Token(); err != nil {
		return nil, invalid("object end")
	}
	if _, err = d.Token(); err != io.EOF {
		return nil, invalid("trailing JSON")
	}
	return out, nil
}
func rejectAliases(o object, fields ...string) error {
	for key := range o {
		for _, field := range fields {
			if key != field && strings.EqualFold(key, field) {
				return invalid("ambiguous " + field)
			}
		}
	}
	return nil
}

func str(o object, key string, required bool) (string, error) {
	raw, ok := o[key]
	if !ok && !required {
		return "", nil
	}
	var s string
	if !ok || bytes.Equal(raw, []byte("null")) || json.Unmarshal(raw, &s) != nil {
		return "", invalid("invalid " + key)
	}
	return s, nil
}
func stringFields(o object, keys ...string) error {
	for _, key := range keys {
		if _, err := str(o, key, false); err != nil {
			return err
		}
	}
	return nil
}
func array(raw []byte) ([]json.RawMessage, error) {
	var a []json.RawMessage
	if len(raw) == 0 || raw[0] != '[' || json.Unmarshal(raw, &a) != nil {
		return nil, invalid("expected array")
	}
	return a, nil
}

func Decode(raw []byte) (models.Message, error) {
	o, err := objectAt(raw)
	if err != nil {
		return models.Message{}, err
	}
	if err = rejectAliases(o, "v", "role", "data", "telegram", "id", "username", "text", "instructions", "related_message", "timestamp", "tool_calls", "reasoning_content", "reply_context", "provider_content"); err != nil {
		return models.Message{}, err
	}
	if _, ok := o["provider_content"]; ok {
		return models.Message{}, invalid("unsupported provider_content")
	}
	role, err := str(o, "role", true)
	if err != nil {
		return models.Message{}, err
	}
	switch role {
	case "user", "assistant", "system", "tool", "function":
	default:
		return models.Message{}, invalid("unknown role")
	}
	var m models.Message
	if version, present := o["v"]; present {
		if string(version) != "1" {
			return m, invalid("unsupported version")
		}
		m.Role = role
		if err = decodeV1(o, &m); err != nil {
			return models.Message{}, err
		}
	} else {
		if _, ok := o["data"]; ok {
			return m, invalid("unversioned envelope")
		}
		if _, err = str(o, "text", true); err != nil {
			return m, err
		}
		if err = stringFields(o, "username", "timestamp", "related_message", "instructions", "reasoning_content"); err != nil {
			return m, err
		}
		if id, ok := o["id"]; ok {
			if string(id) == "null" || json.Unmarshal(id, &m.ID) != nil {
				return m, invalid("invalid id")
			}
		}
		m.Role = role
		m.Text, _ = str(o, "text", true)
		m.Username, _ = str(o, "username", false)
		m.Timestamp, _ = str(o, "timestamp", false)
		m.RelatedMsg, _ = str(o, "related_message", false)
		m.Instructions, _ = str(o, "instructions", false)
		m.ReasoningContent, _ = str(o, "reasoning_content", false)
		m.ToolCalls = bytes.Clone(o["tool_calls"])
		if _, err = legacyParts(m); err != nil {
			return models.Message{}, err
		}
	}
	m.StorageRecord = bytes.Clone(raw)
	return m, nil
}

func decodeV1(o object, m *models.Message) error {
	if m.Role == "function" {
		return invalid("v1 function role")
	}
	if m.Role != "user" {
		if _, ok := o["instructions"]; ok {
			return invalid("instructions role")
		}
		if _, ok := o["reply_context"]; ok {
			return invalid("reply context role")
		}
	}
	var err error
	if m.Instructions, err = str(o, "instructions", false); err != nil {
		return err
	}
	if m.ReplyContext, err = str(o, "reply_context", false); err != nil {
		return err
	}
	if raw, ok := o["telegram"]; ok {
		meta, err := objectAt(raw)
		if err != nil {
			return err
		}
		if err = rejectAliases(meta, "message_id", "username", "timestamp", "related_message"); err != nil {
			return err
		}
		if err = stringFields(meta, "username", "timestamp", "related_message"); err != nil {
			return err
		}
		if id, ok := meta["message_id"]; ok {
			if string(id) == "null" || json.Unmarshal(id, &m.ID) != nil {
				return invalid("message id")
			}
		}
		m.Username, _ = str(meta, "username", false)
		m.Timestamp, _ = str(meta, "timestamp", false)
		m.RelatedMsg, _ = str(meta, "related_message", false)
	}
	data, err := objectAt(o["data"])
	if err != nil {
		return err
	}
	if err = rejectAliases(data, "parts", "origin", "items", "synthetic_calls", "call_id", "output", "name", "is_error"); err != nil {
		return err
	}
	if m.Role == "tool" {
		id, err := str(data, "call_id", true)
		if err != nil || id == "" {
			return invalid("call id")
		}
		name, err := str(data, "name", false)
		if err != nil {
			return err
		}
		if raw, ok := data["is_error"]; ok {
			var b bool
			if string(raw) == "null" || json.Unmarshal(raw, &b) != nil {
				return invalid("is_error")
			}
		}
		out, err := objectAt(data["output"])
		if err != nil {
			return err
		}
		kind, err := str(out, "kind", true)
		if err != nil || kind == "" {
			return invalid("output kind")
		}
		if kind == "text" {
			m.Text, err = str(out, "text", true)
			if err != nil {
				return err
			}
		}
		m.ToolCalls, _ = json.Marshal([]llms.ToolCallResponse{{ToolCallID: id, Name: name, Content: m.Text}}) //nolint:errchkjson // ToolCallResponse marshals only strings; encoding cannot fail
		return nil
	}
	if _, generated := data["origin"]; generated {
		if m.Role != "assistant" {
			return invalid("origin role")
		}
		if _, ok := data["parts"]; ok {
			return invalid("hybrid assistant")
		}
		origin, err := parseOrigin(data["origin"])
		if err != nil {
			return err
		}
		items, err := array(data["items"])
		if err != nil || len(items) == 0 {
			return invalid("empty items")
		}
		for _, item := range items {
			if _, err = objectAt(item); err != nil {
				return err
			}
		}
		seenCalls := make(map[string]bool)
		if origin.API == "openai_chat" {
			if len(items) != 1 {
				return invalid("Chat items")
			}
			native, err := objectAt(items[0])
			if err != nil {
				return err
			}
			if err = rejectAliases(native, "role", "content", "reasoning_content", "reasoning", "tool_calls", "function_call"); err != nil {
				return err
			}
			role, err := str(native, "role", true)
			if err != nil || role != "assistant" {
				return invalid("native role")
			}
			for _, key := range []string{"reasoning_content", "reasoning"} {
				if raw, present := native[key]; present && !bytes.Equal(raw, []byte("null")) {
					if _, err = str(native, key, true); err != nil {
						return err
					}
				}
			}
			m.ReasoningContent, _ = str(native, "reasoning_content", false)
			if m.ReasoningContent == "" {
				m.ReasoningContent, _ = str(native, "reasoning", false)
			}
			if c := native["content"]; len(c) > 0 && string(c) != "null" {
				if json.Unmarshal(c, &m.Text) != nil {
					blocks, err := array(c)
					if err != nil {
						return invalid("invalid Chat content")
					}
					for _, block := range blocks {
						if _, err = objectAt(block); err != nil {
							return err
						}
					}
				}
			}
			calls, err := nativeCalls(native)
			if err != nil {
				return err
			}
			for _, part := range calls {
				call := part.(llms.ToolCall)
				if seenCalls[call.ID] {
					return invalid("duplicate generated call id")
				}
				seenCalls[call.ID] = true
			}
			m.ToolCalls, _ = json.Marshal(calls) //nolint:errchkjson // calls holds llms.ToolCall values whose marshaler encodes strings and a pre-marshaled function call; cannot fail
		}
		if raw, ok := data["synthetic_calls"]; ok {
			entries, err := array(raw)
			if err != nil {
				return err
			}
			parts, err := legacyParts(*m)
			if err != nil {
				return err
			}
			for _, entry := range entries {
				s, err := objectAt(entry)
				if err != nil {
					return err
				}
				for _, key := range []string{"call_id", "name", "arguments", "source"} {
					v, e := str(s, key, true)
					if e != nil || (key != "arguments" && v == "") {
						return invalid("synthetic " + key)
					}
				}
				if err = rejectAliases(s, "call_id", "name", "arguments", "source"); err != nil {
					return err
				}
				var call SyntheticCall
				call.CallID, _ = str(s, "call_id", true)
				call.Name, _ = str(s, "name", true)
				call.Arguments, _ = str(s, "arguments", true)
				call.Source, _ = str(s, "source", true)
				if seenCalls[call.CallID] {
					return invalid("duplicate generated call id")
				}
				seenCalls[call.CallID] = true
				parts = append(parts, llms.ToolCall{ID: call.CallID, Type: "function", FunctionCall: &llms.FunctionCall{Name: call.Name, Arguments: call.Arguments}})
			}
			m.ToolCalls, _ = json.Marshal(parts) //nolint:errchkjson // parts holds llms.ToolCall/ToolCallResponse values whose marshalers encode only strings; cannot fail
		}
		return nil
	}
	if _, ok := data["items"]; ok {
		return invalid("items without origin")
	}
	if _, ok := data["synthetic_calls"]; ok {
		return invalid("synthetic without origin")
	}
	parts, err := array(data["parts"])
	if err != nil || len(parts) == 0 {
		return invalid("empty parts")
	}
	for _, raw := range parts {
		p, err := objectAt(raw)
		if err != nil {
			return err
		}
		kind, err := str(p, "type", true)
		if err != nil || kind == "" {
			return invalid("part type")
		}
		if kind == "text" {
			text, err := str(p, "text", true)
			if err != nil {
				return err
			}
			m.Text += text
		}
	}
	return nil
}
func parseOrigin(raw []byte) (*Origin, error) {
	o, err := objectAt(raw)
	if err != nil {
		return nil, err
	}
	for _, key := range []string{"api", "backend", "model"} {
		s, err := str(o, key, true)
		if err != nil || s == "" {
			return nil, invalid("origin " + key)
		}
	}
	if err = rejectAliases(o, "api", "backend", "model"); err != nil {
		return nil, err
	}
	var origin Origin
	origin.API, _ = str(o, "api", true)
	origin.Backend, _ = str(o, "backend", true)
	origin.Model, _ = str(o, "model", true)
	switch origin.API {
	case "openai_chat", "anthropic_messages", "openai_responses":
	default:
		return nil, invalid("unknown api")
	}
	return &origin, nil
}
func nativeCalls(native object) ([]llms.ContentPart, error) {
	raw, ok := native["tool_calls"]
	if !ok || string(raw) == "null" {
		return nil, nil
	}
	entries, err := array(raw)
	if err != nil {
		return nil, err
	}
	var parts []llms.ContentPart
	for _, entry := range entries {
		call, err := objectAt(entry)
		if err != nil {
			return nil, err
		}
		if err = rejectAliases(call, "id", "type", "function"); err != nil {
			return nil, err
		}
		id, err := str(call, "id", true)
		if err != nil || id == "" {
			return nil, invalid("tool id")
		}
		kind, err := str(call, "type", true)
		if err != nil || kind != "function" {
			return nil, invalid("tool type")
		}
		f, err := objectAt(call["function"])
		if err != nil {
			return nil, err
		}
		if err = rejectAliases(f, "name", "arguments"); err != nil {
			return nil, err
		}
		name, err := str(f, "name", true)
		if err != nil || name == "" {
			return nil, invalid("function name")
		}
		args, err := str(f, "arguments", true)
		if err != nil {
			return nil, err
		}
		parts = append(parts, llms.ToolCall{ID: id, Type: kind, FunctionCall: &llms.FunctionCall{Name: name, Arguments: args}})
	}
	return parts, nil
}
func legacyParts(m models.Message) ([]llms.ContentPart, error) {
	if len(m.ToolCalls) == 0 || string(m.ToolCalls) == "null" {
		return nil, nil
	}
	entries, err := array(m.ToolCalls)
	if err != nil {
		return nil, err
	}
	var parts []llms.ContentPart
	for _, entry := range entries {
		o, err := objectAt(entry)
		if err != nil {
			return nil, err
		}
		kind, err := str(o, "type", true)
		if err != nil {
			return nil, err
		}
		switch kind {
		case "tool_call":
			if m.Role != "assistant" {
				return nil, invalid("call role")
			}
			calls, err := nativeCalls(object{"tool_calls": append(append([]byte("["), o["tool_call"]...), ']')})
			if err != nil {
				return nil, err
			}
			parts = append(parts, calls...)
		case "tool_response":
			if m.Role != "tool" {
				return nil, invalid("result role")
			}
			r, err := objectAt(o["tool_response"])
			if err != nil {
				return nil, err
			}
			id, err := str(r, "tool_call_id", true)
			if err != nil || id == "" {
				return nil, invalid("result id")
			}
			name, err := str(r, "name", true)
			if err != nil {
				return nil, err
			}
			text, err := str(r, "content", true)
			if err != nil {
				return nil, err
			}
			parts = append(parts, llms.ToolCallResponse{ToolCallID: id, Name: name, Content: text})
		default:
			return nil, invalid("wrapper type")
		}
	}
	return parts, nil
}

func Encode(m models.Message) ([]byte, error) {
	if len(m.StorageRecord) > 0 {
		if _, err := Decode(m.StorageRecord); err != nil {
			return nil, err
		}
		return bytes.Clone(m.StorageRecord), nil
	}
	if m.Role == "tool" || len(m.ToolCalls) > 0 || m.ReasoningContent != "" {
		return nil, invalid("capture or linked tool record required")
	}
	data := map[string]any{"parts": []map[string]string{{"type": "text", "text": m.Text}}}
	return makeRecord(m, data)
}
func makeRecord(m models.Message, data any) ([]byte, error) {
	o := map[string]any{"v": 1, "role": m.Role, "data": data}
	meta := map[string]any{}
	if m.ID != 0 {
		meta["message_id"] = m.ID
	}
	if m.Username != "" {
		meta["username"] = m.Username
	}
	if m.Timestamp != "" {
		meta["timestamp"] = m.Timestamp
	}
	if m.RelatedMsg != "" {
		meta["related_message"] = m.RelatedMsg
	}
	if len(meta) > 0 {
		o["telegram"] = meta
	}
	if m.Instructions != "" {
		o["instructions"] = m.Instructions
	}
	if m.ReplyContext != "" {
		o["reply_context"] = m.ReplyContext
	}
	raw, err := json.Marshal(o)
	if err != nil {
		return nil, err
	}
	if _, err = Decode(raw); err != nil {
		return nil, err
	}
	return raw, nil
}
func NewGeneration(metadata models.Message, origin Origin, items []json.RawMessage, synthetic []SyntheticCall) (models.Message, error) {
	metadata.Role = "assistant"
	data := map[string]any{"origin": origin, "items": items}
	if len(synthetic) > 0 {
		data["synthetic_calls"] = synthetic
	}
	raw, err := makeRecord(metadata, data)
	if err != nil {
		return models.Message{}, err
	}
	return Decode(raw)
}
func NewToolResult(metadata models.Message, callID, name, output string, isError *bool) (models.Message, error) {
	metadata.Role = "tool"
	data := map[string]any{"call_id": callID, "output": map[string]string{"kind": "text", "text": output}}
	if name != "" {
		data["name"] = name
	}
	if isError != nil {
		data["is_error"] = *isError
	}
	raw, err := makeRecord(metadata, data)
	if err != nil {
		return models.Message{}, err
	}
	return Decode(raw)
}
func SetTimestamp(raw []byte, timestamp string) ([]byte, error) {
	if _, err := Decode(raw); err != nil {
		return nil, err
	}
	o, _ := objectAt(raw)
	value, _ := json.Marshal(timestamp) //nolint:errchkjson // string encoding cannot fail
	if _, v1 := o["v"]; v1 {
		meta := object{}
		if original, ok := o["telegram"]; ok {
			meta, _ = objectAt(original)
		}
		meta["timestamp"] = value
		o["telegram"], _ = json.Marshal(meta) //nolint:errchkjson // meta values are validated RawMessage from objectAt plus a marshaled string; marshal cannot fail
	} else {
		o["timestamp"] = value
	}
	return json.Marshal(o)
}
func RecordOrigin(m models.Message) (*Origin, error) {
	if len(m.StorageRecord) == 0 {
		return nil, nil
	}
	o, err := objectAt(m.StorageRecord)
	if err != nil {
		return nil, err
	}
	if _, v1 := o["v"]; !v1 {
		return nil, nil
	}
	data, err := objectAt(o["data"])
	if err != nil {
		return nil, err
	}
	if raw, ok := data["origin"]; ok {
		return parseOrigin(raw)
	}
	return nil, nil
}
func Project(m models.Message) (llms.MessageContent, error) {
	if len(m.StorageRecord) > 0 {
		decoded, err := Decode(m.StorageRecord)
		if err != nil {
			return llms.MessageContent{}, err
		}
		m = decoded
		origin, err := RecordOrigin(m)
		if err != nil {
			return llms.MessageContent{}, err
		}
		if origin != nil && origin.API != "openai_chat" {
			return llms.MessageContent{}, ErrUnsupportedProjection
		}
		if origin != nil && origin.API == "openai_chat" {
			envelope, _ := objectAt(m.StorageRecord)
			data, _ := objectAt(envelope["data"])
			items, _ := array(data["items"])
			native, _ := objectAt(items[0])
			if value, ok := native["function_call"]; ok && string(value) != "null" {
				return llms.MessageContent{}, ErrUnsupportedProjection
			}
			if content := native["content"]; len(content) > 0 && content[0] == '[' {
				return llms.MessageContent{}, ErrUnsupportedProjection
			}
		}
		o, _ := objectAt(m.StorageRecord)
		if _, ok := o["v"]; ok {
			data, _ := objectAt(o["data"])
			if raw, ok := data["parts"]; ok {
				parts, _ := array(raw)
				for _, part := range parts {
					p, _ := objectAt(part)
					kind, _ := str(p, "type", true)
					if kind != "text" {
						return llms.MessageContent{}, ErrUnsupportedProjection
					}
				}
			}
			if m.Role == "tool" {
				out, _ := objectAt(data["output"])
				kind, _ := str(out, "kind", true)
				if kind != "text" {
					return llms.MessageContent{}, ErrUnsupportedProjection
				}
			}
		}
	}
	if m.Role == "function" {
		return llms.MessageContent{}, ErrUnsupportedProjection
	}
	parts, err := legacyParts(m)
	if err != nil {
		return llms.MessageContent{}, err
	}
	if m.Role == "tool" && len(parts) != 1 {
		return llms.MessageContent{}, ErrUnsupportedProjection
	}
	if m.Role != "tool" {
		text := m.Text
		if m.RelatedMsg != "" {
			text += "\n" + m.RelatedMsg
		}
		if m.ReplyContext != "" {
			text += "\n" + m.ReplyContext
		}
		if text != "" {
			parts = append([]llms.ContentPart{llms.TextContent{Text: text}}, parts...)
		}
		if len(m.StorageRecord) > 0 {
			envelope, _ := objectAt(m.StorageRecord)
			if _, v1 := envelope["v"]; v1 {
				data, _ := objectAt(envelope["data"])
				if raw, local := data["parts"]; local {
					native, _ := array(raw)
					parts = nil
					for _, part := range native {
						value, _ := objectAt(part)
						valueText, _ := str(value, "text", true)
						parts = append(parts, llms.TextContent{Text: valueText})
					}
					if m.RelatedMsg != "" {
						parts = append(parts, llms.TextContent{Text: m.RelatedMsg})
					}
					if m.ReplyContext != "" {
						parts = append(parts, llms.TextContent{Text: m.ReplyContext})
					}
				}
			}
		}
	}
	role := llms.ChatMessageType(m.Role)
	if m.Role == "assistant" {
		role = llms.ChatMessageTypeAI
	}
	if m.Role == "user" {
		role = llms.ChatMessageTypeHuman
	}
	return llms.MessageContent{Role: role, Parts: parts, ReasoningContent: m.ReasoningContent}, nil
}
func VisibleText(m models.Message) (string, error) {
	p, err := Project(m)
	if err != nil {
		return "", err
	}
	var text []string
	for _, part := range p.Parts {
		switch v := part.(type) {
		case llms.TextContent:
			text = append(text, v.Text)
		case llms.ToolCallResponse:
			text = append(text, v.Content)
		case llms.ToolCall:
			if v.FunctionCall != nil {
				text = append(text, v.FunctionCall.Name+" "+v.FunctionCall.Arguments)
			}
		}
	}
	return strings.Join(text, "\n"), nil
}
