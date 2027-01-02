package aletheia

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

const roleProtocolWhitespaceMessage = "/content must contain non-whitespace text"

func protocolTestBackend(t *testing.T, name string, supportsJSONSchema bool) *core.Backend {
	t.Helper()
	registry := &core.BackendRegistry{}
	model, err := openai.New(
		openai.WithToken("test-token"),
		openai.WithModel("test-model"),
		openai.WithBaseURL("http://127.0.0.1:0/v1"),
	)
	require.NoError(t, err)
	require.NoError(t, registry.RegisterBackend(
		name,
		config.ModelConfig{Name: name, JSONSchemaResponseFormat: supportsJSONSchema},
		true,
		models.ModelPurposeChat,
		model,
	))
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend
}

func mustRoleProtocol(t *testing.T, common string, prompts map[roleID]RolePrompt) *roleProtocol {
	t.Helper()
	protocol, err := newRoleProtocol(common, prompts)
	require.NoError(t, err)
	return protocol
}

func roleProtocolExpectedDecisions() map[roleID][]string {
	return map[roleID][]string{
		roleGenerator: {"propose", "unsolved"},
		roleVerifier:  {"approve", "revise", "restart", "inconclusive"},
		roleReviser:   {"propose", "restart"},
	}
}

func roleProtocolPrepareSample(t *testing.T, protocol *roleProtocol, role roleID, backend *core.Backend) preparedRole {
	t.Helper()
	var (
		prepared preparedRole
		err      error
	)
	switch role {
	case roleGenerator:
		prepared, err = protocol.prepareGenerator(backend, generatorInput{
			Problem:  "sample problem",
			Context:  "sample context",
			Criteria: "sample criteria",
		})
	case roleVerifier:
		prepared, err = protocol.prepareVerifier(backend, verifierInput{
			Problem:   "sample problem",
			Context:   "sample context",
			Criteria:  "sample criteria",
			Candidate: "sample candidate",
		})
	case roleReviser:
		prepared, err = protocol.prepareReviser(backend, reviserInput{
			Problem:   "sample problem",
			Context:   "sample context",
			Criteria:  "sample criteria",
			Candidate: "sample candidate",
			Feedback:  "sample feedback",
		})
	default:
		t.Fatalf("unknown role %q", role)
	}
	require.NoError(t, err)
	return prepared
}

func roleProtocolMessageText(t *testing.T, message llms.MessageContent) string {
	t.Helper()
	require.Len(t, message.Parts, 1)
	text, ok := message.Parts[0].(llms.TextContent)
	require.True(t, ok, "message part is %T, want llms.TextContent", message.Parts[0])
	return text.Text
}

func roleProtocolMarshalReply(decision, content string) (string, error) {
	type pair struct {
		Decision string `json:"decision"`
		Content  string `json:"content"`
	}
	raw, err := json.Marshal(pair{Decision: decision, Content: content})
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

func roleProtocolRawJSON(t *testing.T, decision, content string) string {
	t.Helper()
	raw, err := roleProtocolMarshalReply(decision, content)
	require.NoError(t, err)
	return raw
}

func roleProtocolRawMap(t *testing.T, raw []byte) map[string]json.RawMessage {
	t.Helper()
	var out map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(raw, &out))
	return out
}

func roleProtocolAppliedFormat(t *testing.T, option llms.CallOption) llms.CallOptions {
	t.Helper()
	require.NotNil(t, option)
	var options llms.CallOptions
	option(&options)
	require.NotEmpty(t, options.RawResponseFormat)
	return options
}

func TestRoleProtocol_SchemasAndSeam(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)
	fromEmptyMap := mustRoleProtocol(t, "", map[roleID]RolePrompt{})
	require.NotNil(t, protocol)
	require.NotNil(t, fromEmptyMap)

	require.Equal(t, "generator", string(roleGenerator))
	require.Equal(t, "verifier", string(roleVerifier))
	require.Equal(t, "reviser", string(roleReviser))
	require.Equal(t, "aletheia_generator", generatorSchemaName)
	require.Equal(t, "aletheia_verifier", verifierSchemaName)
	require.Equal(t, "aletheia_reviser", reviserSchemaName)

	for _, role := range protocolRoleOrder {
		require.Same(t, protocol.schemaFor(role), protocol.schemaFor(role))
		require.NotSame(t, protocol.schemaFor(role), fromEmptyMap.schemaFor(role))
	}
	require.Nil(t, protocol.schemaFor(roleID("unknown")))

	t.Run("decision constants and verdict seam", func(t *testing.T) {
		for _, tc := range []struct {
			decision verifierDecision
			verdict  Verdict
		}{
			{verifierApprove, Approve},
			{verifierRevise, Revise},
			{verifierRestart, Restart},
			{verifierInconclusive, InconclusiveVerdict},
		} {
			require.Equal(t, string(tc.verdict), string(tc.decision))
		}
		require.Equal(t, "propose", string(generatorPropose))
		require.Equal(t, "unsolved", string(generatorUnsolved))
		require.Equal(t, "propose", string(reviserPropose))
		require.Equal(t, "restart", string(reviserRestart))
	})

	wantEnums := roleProtocolExpectedDecisions()
	wantNames := map[roleID]string{
		roleGenerator: generatorSchemaName,
		roleVerifier:  verifierSchemaName,
		roleReviser:   reviserSchemaName,
	}

	t.Run("JSONSchema payload shape", func(t *testing.T) {
		backend := protocolTestBackend(t, "schema-shape", true)
		for _, role := range protocolRoleOrder {
			mode, format, err := protocol.formatFor(role, backend)
			require.NoError(t, err)
			require.Equal(t, structuredoutput.JSONSchema, mode)
			require.Empty(t, format.Instructions)

			prepared := roleProtocolPrepareSample(t, protocol, role, backend)
			require.Equal(t, structuredoutput.JSONSchema, prepared.Mode)
			applied := roleProtocolAppliedFormat(t, prepared.Format.Option)

			root := roleProtocolRawMap(t, applied.RawResponseFormat)
			require.Len(t, root, 2)
			var rootType string
			require.NoError(t, json.Unmarshal(root["type"], &rootType))
			require.Equal(t, "json_schema", rootType)

			native := roleProtocolRawMap(t, root["json_schema"])
			require.Len(t, native, 3)
			var name string
			require.NoError(t, json.Unmarshal(native["name"], &name))
			require.Equal(t, wantNames[role], name)
			require.Equal(t, "false", string(native["strict"]))

			schema := roleProtocolRawMap(t, native["schema"])
			require.Len(t, schema, 4)
			var schemaType string
			require.NoError(t, json.Unmarshal(schema["type"], &schemaType))
			require.Equal(t, "object", schemaType)
			require.Equal(t, "false", string(schema["additionalProperties"]))

			var required []string
			require.NoError(t, json.Unmarshal(schema["required"], &required))
			require.Equal(t, []string{"decision", "content"}, required)

			properties := roleProtocolRawMap(t, schema["properties"])
			require.Len(t, properties, 2)

			decision := roleProtocolRawMap(t, properties["decision"])
			require.Len(t, decision, 2)
			var decisionType string
			require.NoError(t, json.Unmarshal(decision["type"], &decisionType))
			require.Equal(t, "string", decisionType)
			var enum []string
			require.NoError(t, json.Unmarshal(decision["enum"], &enum))
			require.Equal(t, wantEnums[role], enum)

			content := roleProtocolRawMap(t, properties["content"])
			require.Len(t, content, 2)
			var contentType string
			require.NoError(t, json.Unmarshal(content["type"], &contentType))
			require.Equal(t, "string", contentType)
			require.Equal(t, "1", string(content["minLength"]))
		}
	})

	t.Run("JSONObject payload shape", func(t *testing.T) {
		backend := protocolTestBackend(t, "object-shape", false)
		for _, role := range protocolRoleOrder {
			mode, format, err := protocol.formatFor(role, backend)
			require.NoError(t, err)
			require.Equal(t, structuredoutput.JSONObject, mode)
			require.NotEmpty(t, format.Instructions)

			name, raw := protocolSchema(role)
			require.Equal(t, wantNames[role], name)
			require.Contains(t, format.Instructions, raw)

			applied := roleProtocolAppliedFormat(t, format.Option)
			payload := roleProtocolRawMap(t, applied.RawResponseFormat)
			require.Len(t, payload, 1)
			var payloadType string
			require.NoError(t, json.Unmarshal(payload["type"], &payloadType))
			require.Equal(t, "json_object", payloadType)
			require.NotContains(t, string(applied.RawResponseFormat), "json_schema")
		}
	})
}

type roleProtocolDecodeResult struct {
	decision string
	content  string
	err      error
	zero     bool
}

func roleProtocolDecodeWithMethod(protocol *roleProtocol, role roleID, raw string) roleProtocolDecodeResult {
	switch role {
	case roleGenerator:
		reply, err := protocol.decodeGenerator(raw)
		return roleProtocolDecodeResult{
			decision: string(reply.Decision),
			content:  reply.Content,
			err:      err,
			zero:     reply == (generatorReply{}),
		}
	case roleVerifier:
		reply, err := protocol.decodeVerifier(raw)
		return roleProtocolDecodeResult{
			decision: string(reply.Decision),
			content:  reply.Content,
			err:      err,
			zero:     reply == (verifierReply{}),
		}
	case roleReviser:
		reply, err := protocol.decodeReviser(raw)
		return roleProtocolDecodeResult{
			decision: string(reply.Decision),
			content:  reply.Content,
			err:      err,
			zero:     reply == (reviserReply{}),
		}
	default:
		panic(fmt.Sprintf("unknown role %q", role))
	}
}

func roleProtocolDecodeWithDirect(protocol *roleProtocol, role roleID, raw string) roleProtocolDecodeResult {
	switch role {
	case roleGenerator:
		reply, err := decodeReply[generatorDecision](protocol.schemaFor(roleGenerator), raw)
		return roleProtocolDecodeResult{
			decision: string(reply.Decision),
			content:  reply.Content,
			err:      err,
			zero:     reply == (generatorReply{}),
		}
	case roleVerifier:
		reply, err := decodeReply[verifierDecision](protocol.schemaFor(roleVerifier), raw)
		return roleProtocolDecodeResult{
			decision: string(reply.Decision),
			content:  reply.Content,
			err:      err,
			zero:     reply == (verifierReply{}),
		}
	case roleReviser:
		reply, err := decodeReply[reviserDecision](protocol.schemaFor(roleReviser), raw)
		return roleProtocolDecodeResult{
			decision: string(reply.Decision),
			content:  reply.Content,
			err:      err,
			zero:     reply == (reviserReply{}),
		}
	default:
		panic(fmt.Sprintf("unknown role %q", role))
	}
}

type roleProtocolFailingString string

func (*roleProtocolFailingString) UnmarshalJSON([]byte) error {
	return errors.New("forced unmarshal failure")
}

func TestRoleProtocol_DecodeTable(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)

	type decodeCase struct {
		name      string
		role      roleID
		raw       string
		valid     bool
		decision  string
		content   string
		domainErr bool
	}
	var cases []decodeCase

	const validContent = "  content \n with x < y, {\"a\":1} and func f() { return 1 }  "
	for _, role := range protocolRoleOrder {
		for _, decision := range roleProtocolExpectedDecisions()[role] {
			cases = append(cases, decodeCase{
				name:     fmt.Sprintf("%s valid %s", role, decision),
				role:     role,
				raw:      roleProtocolRawJSON(t, decision, validContent),
				valid:    true,
				decision: decision,
				content:  validContent,
			})
		}
	}

	contentVariants := []struct {
		name    string
		content string
	}{
		{"single character", "x"},
		{"leading and trailing spaces", "  padded  "},
		{"internal newlines", "line one\nline two"},
		{"math expression", "x < y && z > 0"},
		{"json text", `{"a":1}`},
		{"code-like text", "func f() {\n\treturn 1\n}"},
	}
	for _, role := range protocolRoleOrder {
		decision := roleProtocolExpectedDecisions()[role][0]
		for _, variant := range contentVariants {
			cases = append(cases, decodeCase{
				name:     fmt.Sprintf("%s preserves %s", role, variant.name),
				role:     role,
				raw:      roleProtocolRawJSON(t, decision, variant.content),
				valid:    true,
				decision: decision,
				content:  variant.content,
			})
		}
	}

	for _, role := range protocolRoleOrder {
		decision := roleProtocolExpectedDecisions()[role][0]
		for _, variant := range []struct {
			name    string
			content string
		}{
			{"space", " "},
			{"tabs and newlines", "\t\n"},
			{"nonbreaking space", "\u00a0"},
		} {
			cases = append(cases, decodeCase{
				name:      fmt.Sprintf("%s rejects whitespace-only content %s", role, variant.name),
				role:      role,
				raw:       roleProtocolRawJSON(t, decision, variant.content),
				domainErr: true,
			})
		}
		cases = append(cases, decodeCase{
			name: fmt.Sprintf("%s rejects schema-level empty content", role),
			role: role,
			raw:  roleProtocolRawJSON(t, decision, ""),
		})
	}

	allDecisions := []string{"propose", "unsolved", "approve", "revise", "restart", "inconclusive"}
	for _, role := range protocolRoleOrder {
		allowed := roleProtocolExpectedDecisions()[role]
		for _, decision := range allDecisions {
			if slices.Contains(allowed, decision) {
				continue
			}
			cases = append(cases, decodeCase{
				name: fmt.Sprintf("%s rejects wrong role decision %s", role, decision),
				role: role,
				raw:  roleProtocolRawJSON(t, decision, "content"),
			})
		}
	}

	for _, tc := range []struct {
		role     roleID
		decision string
	}{
		{roleVerifier, "Approve"},
		{roleVerifier, "APPROVE"},
		{roleVerifier, " approve"},
		{roleVerifier, "approve "},
		{roleGenerator, "PROPOSE"},
		{roleGenerator, " propose"},
		{roleReviser, "Restart"},
	} {
		cases = append(cases, decodeCase{
			name: fmt.Sprintf("%s rejects case or padding %q", tc.role, tc.decision),
			role: tc.role,
			raw:  roleProtocolRawJSON(t, tc.decision, "content"),
		})
	}

	for _, row := range []struct {
		name string
		role roleID
		raw  string
	}{
		{"verifier score", roleVerifier, `{"decision":"approve","content":"ok","score":1}`},
		{"verifier issues", roleVerifier, `{"decision":"approve","content":"ok","issues":[]}`},
		{"verifier reasoning", roleVerifier, `{"decision":"approve","content":"ok","reasoning":"secret"}`},
		{"verifier reasoning content", roleVerifier, `{"decision":"approve","content":"ok","reasoning_content":"secret"}`},
		{"verifier nested answer", roleVerifier, `{"decision":"approve","content":"ok","answer":{"content":"ok"}}`},
		{"verifier unknown field", roleVerifier, `{"decision":"approve","content":"ok","unknown":"x"}`},
		{"generator score", roleGenerator, `{"decision":"propose","content":"ok","score":1}`},
		{"reviser issues", roleReviser, `{"decision":"propose","content":"ok","issues":["x"]}`},
		{"verifier missing decision", roleVerifier, `{"content":"ok"}`},
		{"verifier missing content", roleVerifier, `{"decision":"approve"}`},
		{"verifier missing both", roleVerifier, `{}`},
		{"generator missing decision", roleGenerator, `{"content":"ok"}`},
		{"reviser missing feedback", roleReviser, `{"decision":"propose"}`},
		{"duplicate decision", roleVerifier, `{"decision":"approve","decision":"revise","content":"ok"}`},
		{"duplicate content", roleVerifier, `{"decision":"approve","content":"first","content":"second"}`},
		{"escaped duplicate decision", roleVerifier, `{"decision":"approve","\u0064ecision":"revise","content":"ok"}`},
		{"escaped duplicate content", roleVerifier, `{"decision":"approve","content":"first","\u0063ontent":"second"}`},
		{"decision number", roleVerifier, `{"decision":1,"content":"ok"}`},
		{"decision object", roleVerifier, `{"decision":{},"content":"ok"}`},
		{"decision array", roleVerifier, `{"decision":[],"content":"ok"}`},
		{"decision bool", roleVerifier, `{"decision":true,"content":"ok"}`},
		{"decision null", roleVerifier, `{"decision":null,"content":"ok"}`},
		{"content number", roleVerifier, `{"decision":"approve","content":1}`},
		{"content array", roleVerifier, `{"decision":"approve","content":[]}`},
		{"content object", roleVerifier, `{"decision":"approve","content":{}}`},
		{"content bool", roleVerifier, `{"decision":"approve","content":true}`},
		{"content null", roleVerifier, `{"decision":"approve","content":null}`},
		{"truncated json", roleVerifier, `{"decision":"approve","content":"o`},
		{"invalid token", roleVerifier, `{"decision":approve,"content":"ok"}`},
		{"empty string", roleVerifier, ``},
		{"root array", roleVerifier, `[{"decision":"approve","content":"ok"}]`},
		{"root null", roleVerifier, `null`},
		{"root string", roleVerifier, `"approve"`},
		{"root number", roleVerifier, `42`},
		{"root bool", roleVerifier, `true`},
		{"markdown fence", roleVerifier, "```json\n{\"decision\":\"approve\",\"content\":\"ok\"}\n```"},
		{"trailing text", roleVerifier, `{"decision":"approve","content":"ok"} trailing`},
		{"concatenated objects", roleVerifier, `{"decision":"approve","content":"ok"}{"decision":"revise","content":"no"}`},
	} {
		cases = append(cases, decodeCase{name: row.name, role: row.role, raw: row.raw})
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			results := []roleProtocolDecodeResult{
				roleProtocolDecodeWithMethod(protocol, tc.role, tc.raw),
				roleProtocolDecodeWithDirect(protocol, tc.role, tc.raw),
			}
			for _, got := range results {
				if tc.valid {
					require.NoError(t, got.err)
					require.Equal(t, tc.decision, got.decision)
					require.Equal(t, tc.content, got.content)
					require.False(t, got.zero)
					continue
				}
				require.Error(t, got.err)
				require.True(t, got.zero, "failed decode returned a partially decoded reply")
				require.Empty(t, got.decision)
				require.Empty(t, got.content)
				validation, correctable := errors.AsType[*structuredoutput.ValidationError](got.err)
				require.True(t, correctable, "expected a validation error, got %v", got.err)
				if tc.domainErr {
					require.Equal(t, roleProtocolWhitespaceMessage, validation.Error())
					continue
				}
				require.NotEqual(t, roleProtocolWhitespaceMessage, validation.Error())
			}
		})
	}

	t.Run("integration error is not correctable", func(t *testing.T) {
		raw := roleProtocolRawJSON(t, string(verifierApprove), "ok")
		reply, err := decodeReply[roleProtocolFailingString](protocol.schemaFor(roleVerifier), raw)
		require.Error(t, err)
		_, correctable := errors.AsType[*structuredoutput.ValidationError](err)
		require.False(t, correctable, "integration error classified as correctable: %v", err)
		require.Equal(t, roleReply[roleProtocolFailingString]{}, reply)
	})

	t.Run("unprepared schema is not correctable", func(t *testing.T) {
		raw := roleProtocolRawJSON(t, string(verifierApprove), "ok")
		for _, schema := range []*structuredoutput.Schema{nil, {}} {
			reply, err := decodeReply[verifierDecision](schema, raw)
			require.Error(t, err)
			_, correctable := errors.AsType[*structuredoutput.ValidationError](err)
			require.False(t, correctable, "schema setup error classified as correctable: %v", err)
			require.Equal(t, verifierReply{}, reply)
		}
	})
}

func TestRoleProtocol_WireSelectionAndIsolation(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)
	objectBackend := protocolTestBackend(t, "wire-object", false)
	schemaBackend := protocolTestBackend(t, "wire-schema", true)

	t.Run("JSONObject mode", func(t *testing.T) {
		for _, role := range protocolRoleOrder {
			mode, format, err := protocol.formatFor(role, objectBackend)
			require.NoError(t, err)
			require.Equal(t, structuredoutput.JSONObject, mode)
			require.NotEmpty(t, format.Instructions)
			require.NotNil(t, format.Option)

			prepared := roleProtocolPrepareSample(t, protocol, role, objectBackend)
			require.Equal(t, structuredoutput.JSONObject, prepared.Mode)
			require.Equal(t, format.Instructions, prepared.Format.Instructions)
			system := roleProtocolMessageText(t, prepared.History[0])
			require.Equal(t, 1, strings.Count(system, format.Instructions))
			_, raw := protocolSchema(role)
			require.Equal(t, 1, strings.Count(system, raw))
			require.Greater(t, strings.Index(system, format.Instructions), strings.Index(system, "Response contract:"))

			applied := roleProtocolAppliedFormat(t, prepared.Format.Option)
			require.JSONEq(t, `{"type":"json_object"}`, string(applied.RawResponseFormat))
		}
	})

	t.Run("JSONSchema mode", func(t *testing.T) {
		for _, role := range protocolRoleOrder {
			mode, format, err := protocol.formatFor(role, schemaBackend)
			require.NoError(t, err)
			require.Equal(t, structuredoutput.JSONSchema, mode)
			require.Empty(t, format.Instructions)
			require.NotNil(t, format.Option)

			prepared := roleProtocolPrepareSample(t, protocol, role, schemaBackend)
			require.Equal(t, structuredoutput.JSONSchema, prepared.Mode)
			require.Empty(t, prepared.Format.Instructions)
			system := roleProtocolMessageText(t, prepared.History[0])
			require.Equal(t, protocol.staticPrompts[role], system)
			_, raw := protocolSchema(role)
			require.NotContains(t, system, raw)
			require.NotContains(t, system, "json_schema")

			applied := roleProtocolAppliedFormat(t, prepared.Format.Option)
			name, _ := protocolSchema(role)
			var root struct {
				Type       string `json:"type"`
				JSONSchema struct {
					Name   string `json:"name"`
					Strict *bool  `json:"strict"`
				} `json:"json_schema"`
			}
			require.NoError(t, json.Unmarshal(applied.RawResponseFormat, &root))
			require.Equal(t, "json_schema", root.Type)
			require.Equal(t, name, root.JSONSchema.Name)
			require.NotNil(t, root.JSONSchema.Strict)
			require.False(t, *root.JSONSchema.Strict)
		}
	})

	t.Run("nil backend", func(t *testing.T) {
		for _, role := range protocolRoleOrder {
			mode, format, err := protocol.formatFor(role, nil)
			require.Error(t, err)
			require.Equal(t, structuredoutput.Mode(0), mode)
			require.Equal(t, structuredoutput.Format{}, format)
			require.Nil(t, format.Option)
		}
		prepared, err := protocol.prepareGenerator(nil, generatorInput{Problem: "problem"})
		require.Error(t, err)
		require.Equal(t, preparedRole{}, prepared)
		prepared, err = protocol.prepareVerifier(nil, verifierInput{Problem: "problem", Candidate: "candidate"})
		require.Error(t, err)
		require.Equal(t, preparedRole{}, prepared)
		prepared, err = protocol.prepareReviser(nil, reviserInput{Problem: "problem", Candidate: "candidate", Feedback: "feedback"})
		require.Error(t, err)
		require.Equal(t, preparedRole{}, prepared)
	})

	t.Run("unknown role", func(t *testing.T) {
		mode, format, err := protocol.formatFor(roleID("unknown"), schemaBackend)
		require.Error(t, err)
		require.Equal(t, structuredoutput.Mode(0), mode)
		require.Equal(t, structuredoutput.Format{}, format)
		require.Nil(t, format.Option)
	})

	t.Run("format option payload isolation", func(t *testing.T) {
		preparations := make(map[roleID]preparedRole, len(protocolRoleOrder))
		for _, role := range protocolRoleOrder {
			preparations[role] = roleProtocolPrepareSample(t, protocol, role, objectBackend)
		}
		originals := make(map[roleID]string, len(protocolRoleOrder))
		for _, role := range protocolRoleOrder {
			originals[role] = string(roleProtocolAppliedFormat(t, preparations[role].Format.Option).RawResponseFormat)
		}

		first := roleProtocolAppliedFormat(t, preparations[roleGenerator].Format.Option)
		second := roleProtocolAppliedFormat(t, preparations[roleGenerator].Format.Option)
		require.Equal(t, originals[roleGenerator], string(second.RawResponseFormat))
		first.RawResponseFormat[0] = 'X'
		require.Equal(t, originals[roleGenerator], string(second.RawResponseFormat))

		third := roleProtocolAppliedFormat(t, preparations[roleGenerator].Format.Option)
		require.Equal(t, originals[roleGenerator], string(third.RawResponseFormat))

		for _, role := range protocolRoleOrder {
			other := roleProtocolAppliedFormat(t, preparations[role].Format.Option)
			require.Equal(t, originals[role], string(other.RawResponseFormat))
			namedSchema := protocol.schemaFor(role)
			require.Same(t, namedSchema, protocol.schemaFor(role))
			decision := roleProtocolExpectedDecisions()[role][0]
			decoded := roleProtocolDecodeWithMethod(protocol, role, roleProtocolRawJSON(t, decision, "still valid"))
			require.NoError(t, decoded.err)
			require.Equal(t, decision, decoded.decision)
			require.Equal(t, "still valid", decoded.content)
		}
	})

	t.Run("prepare history isolation", func(t *testing.T) {
		first := roleProtocolPrepareSample(t, protocol, roleGenerator, schemaBackend)
		firstSystem := roleProtocolMessageText(t, first.History[0])
		firstHuman := roleProtocolMessageText(t, first.History[1])
		first.History[0].Parts[0] = llms.TextPart("MUTATED-SYSTEM")
		first.History[1].Parts[0] = llms.TextPart("MUTATED-HUMAN")
		first.History = append(first.History, llms.TextParts(llms.ChatMessageTypeHuman, "MUTATED-EXTRA"))

		second := roleProtocolPrepareSample(t, protocol, roleGenerator, schemaBackend)
		require.Len(t, second.History, 2)
		require.Equal(t, firstSystem, roleProtocolMessageText(t, second.History[0]))
		require.Equal(t, firstHuman, roleProtocolMessageText(t, second.History[1]))
	})

	t.Run("callOptions", func(t *testing.T) {
		prepared := roleProtocolPrepareSample(t, protocol, roleVerifier, objectBackend)
		original := string(roleProtocolAppliedFormat(t, prepared.Format.Option).RawResponseFormat)

		t.Run("nil base", func(t *testing.T) {
			options := prepared.callOptions(nil)
			require.Len(t, options, 1)
			var applied llms.CallOptions
			options[0](&applied)
			require.JSONEq(t, `{"type":"json_object"}`, string(applied.RawResponseFormat))
		})

		t.Run("base options preserved in order", func(t *testing.T) {
			var order []string
			base := []llms.CallOption{
				func(options *llms.CallOptions) {
					order = append(order, "first")
					options.Model = "base-model"
					options.Temperature = 0.25
				},
				func(options *llms.CallOptions) {
					order = append(order, "second")
					options.TopP = 0.5
					llms.WithRawResponseFormat(json.RawMessage(`{"type":"text"}`))(options)
				},
			}
			options := prepared.callOptions(base)
			require.Len(t, options, 3)
			require.Len(t, base, 2)
			if &base[0] == &options[0] {
				t.Fatal("callOptions reused the caller's backing slice")
			}

			var applied llms.CallOptions
			for _, option := range options {
				option(&applied)
			}
			require.Equal(t, []string{"first", "second"}, order)
			require.Equal(t, "base-model", applied.Model)
			require.Equal(t, 0.25, applied.Temperature)
			require.Equal(t, 0.5, applied.TopP)
			require.Equal(t, original, string(applied.RawResponseFormat))

			var probe llms.CallOptions
			base[0](&probe)
			base[1](&probe)
			require.Equal(t, "base-model", probe.Model)
			require.Equal(t, 0.25, probe.Temperature)
			require.Equal(t, 0.5, probe.TopP)
			require.Equal(t, `{"type":"text"}`, string(probe.RawResponseFormat))
		})

		t.Run("repeated builds own payloads", func(t *testing.T) {
			first := prepared.callOptions(nil)
			second := prepared.callOptions(nil)
			var firstApplied, secondApplied llms.CallOptions
			first[0](&firstApplied)
			second[0](&secondApplied)
			firstApplied.RawResponseFormat[0] = 'X'
			require.Equal(t, original, string(secondApplied.RawResponseFormat))
		})
	})

	t.Run("no fallback", func(t *testing.T) {
		mode, format, err := protocol.formatFor(roleVerifier, schemaBackend)
		require.NoError(t, err)
		require.Equal(t, structuredoutput.JSONSchema, mode)
		require.Empty(t, format.Instructions)

		_, _, err = protocol.formatFor(roleVerifier, nil)
		require.Error(t, err)

		mode, format, err = protocol.formatFor(roleVerifier, schemaBackend)
		require.NoError(t, err)
		require.Equal(t, structuredoutput.JSONSchema, mode)
		require.Empty(t, format.Instructions)
		require.NotNil(t, format.Option)
	})
}

func roleProtocolConcurrentCheck(protocol *roleProtocol, role roleID, prepared preparedRole, wantMode structuredoutput.Mode, wantHuman string) error {
	if prepared.Mode != wantMode {
		return fmt.Errorf("mode = %d, want %d", prepared.Mode, wantMode)
	}
	if len(prepared.History) != 2 {
		return fmt.Errorf("history length = %d, want 2", len(prepared.History))
	}
	if !slices.Equal(prepared.Layout.Segments, sessioncompact.NewMinimalLayout(2).Segments) {
		return fmt.Errorf("layout segments = %+v, want minimal layout of 2", prepared.Layout.Segments)
	}
	system, err := roleProtocolMessageTextOf(prepared.History[0])
	if err != nil {
		return err
	}
	human, err := roleProtocolMessageTextOf(prepared.History[1])
	if err != nil {
		return err
	}
	if human != wantHuman {
		return fmt.Errorf("human request = %q, want %q", human, wantHuman)
	}
	if prepared.Format.Option == nil {
		return errors.New("format option is nil")
	}
	var applied llms.CallOptions
	prepared.Format.Option(&applied)
	switch wantMode {
	case structuredoutput.JSONObject:
		if prepared.Format.Instructions == "" {
			return errors.New("JSONObject instructions are empty")
		}
		_, raw := protocolSchema(role)
		if !strings.Contains(prepared.Format.Instructions, raw) {
			return errors.New("JSONObject instructions do not contain the schema")
		}
		if system != fmt.Sprintf("%s\n\n%s", protocol.staticPrompts[role], prepared.Format.Instructions) {
			return errors.New("JSONObject system prompt does not match static prompt and instructions")
		}
		if string(applied.RawResponseFormat) != `{"type":"json_object"}` {
			return fmt.Errorf("JSONObject payload = %s", applied.RawResponseFormat)
		}
	case structuredoutput.JSONSchema:
		if prepared.Format.Instructions != "" {
			return errors.New("JSONSchema instructions are not empty")
		}
		if system != protocol.staticPrompts[role] {
			return errors.New("JSONSchema system prompt does not match static prompt")
		}
		name, _ := protocolSchema(role)
		var root struct {
			Type       string `json:"type"`
			JSONSchema *struct {
				Name   string `json:"name"`
				Strict *bool  `json:"strict"`
			} `json:"json_schema"`
		}
		if err := json.Unmarshal(applied.RawResponseFormat, &root); err != nil {
			return fmt.Errorf("decode JSONSchema payload: %w", err)
		}
		if root.Type != "json_schema" || root.JSONSchema == nil || root.JSONSchema.Name != name || root.JSONSchema.Strict == nil || *root.JSONSchema.Strict {
			return fmt.Errorf("unexpected JSONSchema payload %s", applied.RawResponseFormat)
		}
	default:
		return fmt.Errorf("unexpected mode %d", wantMode)
	}
	return nil
}

func roleProtocolMessageTextOf(message llms.MessageContent) (string, error) {
	if len(message.Parts) != 1 {
		return "", fmt.Errorf("message has %d parts, want 1", len(message.Parts))
	}
	text, ok := message.Parts[0].(llms.TextContent)
	if !ok {
		return "", fmt.Errorf("message part is %T, want llms.TextContent", message.Parts[0])
	}
	return text.Text, nil
}

func roleProtocolConcurrentCheckRole(protocol *roleProtocol, role roleID, backend *core.Backend, wantMode structuredoutput.Mode, wantHuman string, prepare func(*core.Backend) (preparedRole, error)) error {
	prepared, err := prepare(backend)
	if err != nil {
		return fmt.Errorf("%s prepare: %w", role, err)
	}
	if err := roleProtocolConcurrentCheck(protocol, role, prepared, wantMode, wantHuman); err != nil {
		return fmt.Errorf("%s: %w", role, err)
	}
	prepared.History[0].Parts[0] = llms.TextPart("MUTATED-SYSTEM")
	prepared.History[1] = llms.TextParts(llms.ChatMessageTypeHuman, "MUTATED-HUMAN")
	var applied llms.CallOptions
	prepared.Format.Option(&applied)
	applied.RawResponseFormat[0] = 'X'

	second, err := prepare(backend)
	if err != nil {
		return fmt.Errorf("%s second prepare: %w", role, err)
	}
	if err := roleProtocolConcurrentCheck(protocol, role, second, wantMode, wantHuman); err != nil {
		return fmt.Errorf("%s after mutation: %w", role, err)
	}
	return nil
}

func roleProtocolConcurrentDecode(protocol *roleProtocol, worker, iteration int) error {
	content := fmt.Sprintf("reply-%d-%d", worker, iteration)
	for _, role := range protocolRoleOrder {
		for _, decision := range roleProtocolExpectedDecisions()[role] {
			raw, err := roleProtocolMarshalReply(decision, content)
			if err != nil {
				return err
			}
			var (
				gotDecision string
				gotContent  string
			)
			switch role {
			case roleGenerator:
				reply, err := protocol.decodeGenerator(raw)
				if err != nil {
					return fmt.Errorf("%s decode: %w", role, err)
				}
				gotDecision, gotContent = string(reply.Decision), reply.Content
			case roleVerifier:
				reply, err := protocol.decodeVerifier(raw)
				if err != nil {
					return fmt.Errorf("%s decode: %w", role, err)
				}
				gotDecision, gotContent = string(reply.Decision), reply.Content
			case roleReviser:
				reply, err := protocol.decodeReviser(raw)
				if err != nil {
					return fmt.Errorf("%s decode: %w", role, err)
				}
				gotDecision, gotContent = string(reply.Decision), reply.Content
			default:
				return fmt.Errorf("unknown role %q", role)
			}
			if gotDecision != decision || gotContent != content {
				return fmt.Errorf("%s reply = (%q, %q), want (%q, %q)", role, gotDecision, gotContent, decision, content)
			}
		}
	}
	return nil
}

func TestRoleProtocol_ConcurrentPrepare(t *testing.T) {
	protocol := mustRoleProtocol(t, "common concurrent", map[roleID]RolePrompt{
		roleGenerator: {Instructions: "generator concurrent"},
		roleVerifier:  {Instructions: "verifier concurrent"},
		roleReviser:   {Instructions: "reviser concurrent"},
	})
	objectBackend := protocolTestBackend(t, "concurrent-object", false)
	schemaBackend := protocolTestBackend(t, "concurrent-schema", true)

	const (
		workers    = 24
		iterations = 4
	)
	start := make(chan struct{})
	errs := make(chan error, workers)
	var wg sync.WaitGroup
	for worker := range workers {
		wg.Go(func() {
			<-start
			errs <- func() error {
				for iteration := range iterations {
					backend := schemaBackend
					wantMode := structuredoutput.JSONSchema
					if (worker+iteration)%2 == 1 {
						backend = objectBackend
						wantMode = structuredoutput.JSONObject
					}
					problem := fmt.Sprintf("problem-%d-%d", worker, iteration)
					context := fmt.Sprintf("context-%d-%d", worker, iteration)
					criteria := fmt.Sprintf("criteria-%d-%d", worker, iteration)
					candidate := fmt.Sprintf("candidate-%d-%d", worker, iteration)
					feedback := fmt.Sprintf("feedback-%d-%d", worker, iteration)
					restartReason := fmt.Sprintf("restart-%d-%d", worker, iteration)

					generatorIn := generatorInput{
						Problem:  problem,
						Context:  context,
						Criteria: criteria,
					}
					wantGenerator := fmt.Sprintf(`{"problem":%q,"context":%q,"criteria":%q}`, problem, context, criteria)
					if iteration%2 == 0 {
						generatorIn.RestartReason = restartReason
						wantGenerator = fmt.Sprintf(`{"problem":%q,"context":%q,"criteria":%q,"restart_reason":%q}`, problem, context, criteria, restartReason)
					}
					verifierIn := verifierInput{
						Problem:   problem,
						Context:   context,
						Criteria:  criteria,
						Candidate: candidate,
					}
					wantVerifier := fmt.Sprintf(`{"problem":%q,"context":%q,"criteria":%q,"candidate":%q}`, problem, context, criteria, candidate)
					reviserIn := reviserInput{
						Problem:   problem,
						Context:   context,
						Criteria:  criteria,
						Candidate: candidate,
						Feedback:  feedback,
					}
					wantReviser := fmt.Sprintf(`{"problem":%q,"context":%q,"criteria":%q,"candidate":%q,"feedback":%q}`, problem, context, criteria, candidate, feedback)

					cases := []struct {
						role      roleID
						wantHuman string
						prepare   func(*core.Backend) (preparedRole, error)
					}{
						{
							role:      roleGenerator,
							wantHuman: wantGenerator,
							prepare:   func(b *core.Backend) (preparedRole, error) { return protocol.prepareGenerator(b, generatorIn) },
						},
						{
							role:      roleVerifier,
							wantHuman: wantVerifier,
							prepare:   func(b *core.Backend) (preparedRole, error) { return protocol.prepareVerifier(b, verifierIn) },
						},
						{
							role:      roleReviser,
							wantHuman: wantReviser,
							prepare:   func(b *core.Backend) (preparedRole, error) { return protocol.prepareReviser(b, reviserIn) },
						},
					}
					for _, tc := range cases {
						if err := roleProtocolConcurrentCheckRole(protocol, tc.role, backend, wantMode, tc.wantHuman, tc.prepare); err != nil {
							return err
						}
					}
					if err := roleProtocolConcurrentDecode(protocol, worker, iteration); err != nil {
						return err
					}
				}
				return nil
			}()
		})
	}
	close(start)
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
}
