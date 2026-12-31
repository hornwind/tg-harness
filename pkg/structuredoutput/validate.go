package structuredoutput

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"math/big"
	"strings"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// Check decoded member names before decoding into maps loses duplicates.
// Never include the untrusted token or its JSON pointer in a syntax error.
func parseObject(raw []byte) (map[string]any, error) {
	dec := jsontext.NewDecoder(bytes.NewReader(raw))
	for {
		token, err := dec.ReadToken()
		if err != nil {
			if errors.Is(err, jsontext.ErrDuplicateName) {
				return nil, errors.New("duplicate JSON object member name")
			}
			offset := dec.InputOffset()
			if syntax, ok := errors.AsType[*jsontext.SyntacticError](err); ok {
				offset = syntax.ByteOffset
			}
			return nil, fmt.Errorf("invalid JSON at byte offset %d", offset)
		}
		// Tekuri v6.0.3 dereferences a nil Rat for unsupported decimal exponents.
		if token.Kind() == jsontext.KindNumber && strings.ContainsAny(token.String(), ".eE") {
			if _, ok := new(big.Rat).SetString(token.String()); !ok {
				return nil, errors.New("JSON number exceeds the supported exponent range")
			}
		}
		if dec.StackDepth() == 0 {
			break
		}
	}
	if _, err := dec.ReadToken(); err != io.EOF {
		return nil, errors.New("unexpected data after the JSON value")
	}
	// The validator's decoder preserves numeric literals as json.Number.
	value, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		return nil, errors.New("invalid JSON document")
	}
	obj, ok := value.(map[string]any)
	if !ok {
		return nil, errors.New("expected a JSON object at the root")
	}
	return obj, nil
}

// Validate checks a complete response. A ValidationError can be sent for correction.
func (s *Schema) Validate(raw string) error {
	if s == nil || s.validator == nil {
		return errUninitialized
	}
	obj, err := parseObject([]byte(raw))
	if err != nil {
		return NewValidationError(err.Error())
	}
	if err := s.validator.Validate(obj); err != nil {
		if failure, ok := errors.AsType[*jsonschema.ValidationError](err); ok {
			return NewValidationError(s.diagnostic(failure, obj))
		}
		return errors.New("structuredoutput: unexpected schema validator failure")
	}
	return nil
}

// Decode validates raw and then uses encoding/json to decode a fresh T.
// A target incompatible with a valid response is an integration error.
func Decode[T any](schema *Schema, raw string) (T, error) {
	var zero, result T
	if err := schema.Validate(raw); err != nil {
		return zero, err
	}
	if err := json.Unmarshal([]byte(raw), &result); err != nil {
		// A custom unmarshaler may itself return a ValidationError. Keep it out of the chain.
		return zero, fmt.Errorf("structuredoutput: cannot decode validated object into %T", result)
	}
	return result, nil
}
