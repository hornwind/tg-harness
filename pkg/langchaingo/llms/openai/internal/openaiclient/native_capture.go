package openaiclient

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
)

// Unknown stream fields are complete values. Conflicting repeats have no safe assembly rule.
type nativeStreamCapture struct {
	message  map[string]json.RawMessage
	tools    map[int]map[string]json.RawMessage
	err      error
	finished bool
}

func (c *nativeStreamCapture) add(payload StreamedChatResponsePayload) {
	if c.err != nil {
		return
	}
	if payload.NativeCaptureError != nil {
		c.err = payload.NativeCaptureError
		return
	}
	if len(payload.NativePayload) == 0 {
		return
	}
	var raw struct {
		Choices []struct {
			Index  json.RawMessage `json:"index"`
			Delta  json.RawMessage `json:"delta"`
			Finish json.RawMessage `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(payload.NativePayload, &raw); err != nil {
		c.err = errors.New("malformed native stream chunk")
		return
	}
	for _, choice := range raw.Choices {
		var choiceIndex int
		if len(choice.Index) == 0 || bytes.Equal(choice.Index, []byte("null")) || json.Unmarshal(choice.Index, &choiceIndex) != nil || choiceIndex < 0 {
			c.err = errors.New("invalid native choice index")
			return
		}
		if choiceIndex != 0 {
			continue
		}
		if c.finished {
			c.err = errors.New("native stream choice changed after finish")
			return
		}
		if c.message == nil {
			c.message = make(map[string]json.RawMessage)
		}
		if len(choice.Finish) > 0 && !bytes.Equal(choice.Finish, []byte("null")) {
			var reason string
			if json.Unmarshal(choice.Finish, &reason) != nil || reason == "" {
				c.err = errors.New("invalid native finish reason")
				return
			}
			c.finished = true
		}
		var delta map[string]json.RawMessage
		if err := json.Unmarshal(choice.Delta, &delta); err != nil {
			c.err = errors.New("malformed native stream delta")
			return
		}
		calls := delta["tool_calls"]
		delete(delta, "tool_calls")
		if err := mergeNativeFields(c.message, delta, "message"); err != nil {
			c.err = err
			return
		}
		if len(calls) == 0 {
			continue
		}
		if bytes.Equal(calls, []byte("null")) {
			if _, exists := c.message["tool_calls"]; !exists {
				c.message["tool_calls"] = bytes.Clone(calls)
			}
			continue
		}
		var tools []map[string]json.RawMessage
		if err := json.Unmarshal(calls, &tools); err != nil {
			c.err = errors.New("malformed native tool deltas")
			return
		}
		if len(tools) == 0 {
			c.message["tool_calls"] = bytes.Clone(calls)
			continue
		}
		if c.tools == nil {
			c.tools = make(map[int]map[string]json.RawMessage)
		}
		for _, tool := range tools {
			if tool == nil {
				c.err = errors.New("null native tool delta")
				return
			}
			var index int
			if len(tool["index"]) == 0 || bytes.Equal(tool["index"], []byte("null")) || json.Unmarshal(tool["index"], &index) != nil || index < 0 {
				c.err = errors.New("missing native tool delta index")
				return
			}
			delete(tool, "index")
			if c.tools[index] == nil {
				c.tools[index] = make(map[string]json.RawMessage)
			}
			if err := mergeNativeFields(c.tools[index], tool, "tool"); err != nil {
				c.err = err
				return
			}
		}
	}
}

func mergeNativeFields(dst, src map[string]json.RawMessage, scope string) error {
	for key, value := range src {
		previous, exists := dst[key]
		if bytes.Equal(value, []byte("null")) {
			if !exists {
				dst[key] = bytes.Clone(value)
			}
			continue
		}
		fragment := scope == "message" && (key == "content" || key == "reasoning_content" || key == "reasoning") || scope == "function" && (key == "name" || key == "arguments")
		if fragment && !bytes.Equal(value, []byte("null")) {
			var before, next string
			if err := json.Unmarshal(value, &next); err != nil {
				return fmt.Errorf("unsupported native stream %s", key)
			}
			if exists && !bytes.Equal(previous, []byte("null")) {
				if err := json.Unmarshal(previous, &before); err != nil {
					return fmt.Errorf("unsupported native stream %s", key)
				}
			}
			dst[key], _ = json.Marshal(before + next)
			continue
		}
		if (scope == "tool" && key == "function") || (scope == "message" && key == "function_call") {
			var before, next map[string]json.RawMessage
			if exists && json.Unmarshal(previous, &before) != nil {
				return errors.New("invalid native function state")
			}
			if before == nil {
				before = make(map[string]json.RawMessage)
			}
			if err := json.Unmarshal(value, &next); err != nil {
				return errors.New("invalid native function delta")
			}
			if err := mergeNativeFields(before, next, "function"); err != nil {
				return err
			}
			dst[key], _ = json.Marshal(before)
			continue
		}
		if exists && !bytes.Equal(previous, []byte("null")) {
			var a, b bytes.Buffer
			if json.Compact(&a, previous) != nil || json.Compact(&b, value) != nil || !bytes.Equal(a.Bytes(), b.Bytes()) {
				return fmt.Errorf("conflicting native stream field %s", key)
			}
		}
		dst[key] = bytes.Clone(value)
	}
	return nil
}

func (c *nativeStreamCapture) finish() (json.RawMessage, error) {
	if c.err != nil {
		return nil, c.err
	}
	if c.message == nil || !c.finished {
		return nil, errors.New("incomplete native stream generation")
	}
	if _, ok := c.message["role"]; !ok {
		c.message["role"] = json.RawMessage(`"assistant"`)
	}
	if len(c.tools) > 0 {
		tools := make([]map[string]json.RawMessage, len(c.tools))
		for index, tool := range c.tools {
			if index >= len(tools) {
				return nil, errors.New("noncontiguous native tool indices")
			}
			tools[index] = tool
		}
		c.message["tool_calls"], _ = json.Marshal(tools)
	}
	raw, err := json.Marshal(c.message)
	return raw, err
}
