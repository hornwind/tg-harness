package structuredoutput_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

func Example() {
	schema, err := structuredoutput.Compile("verification", json.RawMessage(`{
		"type":"object",
		"properties":{
			"decision":{"enum":["approve","revise","restart","inconclusive"]},
			"content":{"type":"string","minLength":1}
		},
		"required":["decision","content"],
		"additionalProperties":false
	}`))
	if err != nil {
		fmt.Println(err)
		return
	}

	// Select one mode for the configured backend. This example inspects both.
	for _, mode := range []structuredoutput.Mode{structuredoutput.JSONObject, structuredoutput.JSONSchema} {
		format, err := schema.Format(mode)
		if err != nil {
			fmt.Println(err)
			return
		}
		var options llms.CallOptions
		format.Option(&options)
		var wire struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(options.RawResponseFormat, &wire); err != nil {
			fmt.Println(err)
			return
		}
		fmt.Println(wire.Type, format.Instructions != "")
	}

	type verification struct {
		Verdict  string `json:"decision"`
		Feedback string `json:"content"`
	}
	const feedbackRequired = "/content must contain a non-whitespace explanation"
	readVerification := func(raw string) (verification, error) {
		result, err := structuredoutput.Decode[verification](schema, raw)
		if err != nil {
			return verification{}, err
		}
		if strings.TrimSpace(result.Feedback) == "" {
			return verification{}, structuredoutput.NewValidationError(feedbackRequired)
		}
		return result, nil
	}

	const raw = `{"decision":"approve","content":"The candidate meets the requirements."}`
	result, err := readVerification(raw)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(result.Verdict, result.Feedback)

	if _, err := readVerification(`{"decision":"revise","content":"  "}`); err != nil {
		if invalid, ok := errors.AsType[*structuredoutput.ValidationError](err); ok {
			correction := invalid.CorrectionMessage()
			fmt.Println("correction includes domain rule:", strings.Contains(correction, feedbackRequired))
		}
	}

	_, err = structuredoutput.Decode[[]string](schema, raw)
	_, correctable := errors.AsType[*structuredoutput.ValidationError](err)
	fmt.Println("integration error:", err != nil && !correctable)

	// Output:
	// json_object true
	// json_schema false
	// approve The candidate meets the requirements.
	// correction includes domain rule: true
	// integration error: true
}

func ExampleSchema_Validate() {
	schema, err := structuredoutput.Compile("score", json.RawMessage(`{
		"type":"object","properties":{"score":{"type":"integer","minimum":0}},"required":["score"]
	}`))
	if err != nil {
		fmt.Println(err)
		return
	}

	const raw = `{"score":7}`
	if err := schema.Validate(raw); err != nil {
		fmt.Println(err)
		return
	}
	// The application can now pass raw to its existing parser unchanged.
	fmt.Println(raw)

	// Output: {"score":7}
}
