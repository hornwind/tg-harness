package aletheia

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

type generatorDecision string

const (
	generatorPropose  generatorDecision = "propose"
	generatorUnsolved generatorDecision = "unsolved"
)

type verifierDecision string

const (
	verifierApprove      verifierDecision = "approve"
	verifierRevise       verifierDecision = "revise"
	verifierRestart      verifierDecision = "restart"
	verifierInconclusive verifierDecision = "inconclusive"
)

type reviserDecision string

const (
	reviserPropose reviserDecision = "propose"
	reviserRestart reviserDecision = "restart"
)

type roleReply[D ~string] struct {
	Decision D      `json:"decision"`
	Content  string `json:"content"`
}

type generatorReply = roleReply[generatorDecision]
type verifierReply = roleReply[verifierDecision]
type reviserReply = roleReply[reviserDecision]

const (
	generatorSchemaName = "aletheia_generator"
	verifierSchemaName  = "aletheia_verifier"
	reviserSchemaName   = "aletheia_reviser"
)

const (
	generatorSchemaJSON = `{"type":"object","properties":{"decision":{"type":"string","enum":["propose","unsolved"]},"content":{"type":"string","minLength":1}},"required":["decision","content"],"additionalProperties":false}`
	verifierSchemaJSON  = `{"type":"object","properties":{"decision":{"type":"string","enum":["approve","revise","restart","inconclusive"]},"content":{"type":"string","minLength":1}},"required":["decision","content"],"additionalProperties":false}`
	reviserSchemaJSON   = `{"type":"object","properties":{"decision":{"type":"string","enum":["propose","restart"]},"content":{"type":"string","minLength":1}},"required":["decision","content"],"additionalProperties":false}`
)

// protocolRoleOrder fixes the deterministic construction order of the roles.
var protocolRoleOrder = [3]roleID{roleGenerator, roleVerifier, roleReviser}

func protocolSchema(role roleID) (name, raw string) {
	switch role {
	case roleGenerator:
		return generatorSchemaName, generatorSchemaJSON
	case roleVerifier:
		return verifierSchemaName, verifierSchemaJSON
	case roleReviser:
		return reviserSchemaName, reviserSchemaJSON
	default:
		return "", ""
	}
}

// roleProtocol holds the immutable construction-time prompt text and compiled
// schemas for the three solver roles. Create it once with newRoleProtocol and
// read it concurrently from role executions.
type roleProtocol struct {
	schemas       map[roleID]*structuredoutput.Schema
	staticPrompts map[roleID]string
}

// newRoleProtocol validates prompt replacements, compiles one schema per role
// and precomputes the static system-prompt prefix for each role.
func newRoleProtocol(commonInstructions string, prompts map[roleID]RolePrompt) (*roleProtocol, error) {
	p := &roleProtocol{
		schemas:       make(map[roleID]*structuredoutput.Schema, len(protocolRoleOrder)),
		staticPrompts: make(map[roleID]string, len(protocolRoleOrder)),
	}
	for _, role := range protocolRoleOrder {
		prompt := prompts[role]
		base, err := resolveBase(role, prompt.Base)
		if err != nil {
			return nil, err
		}
		name, raw := protocolSchema(role)
		schema, err := structuredoutput.Compile(name, json.RawMessage(raw))
		if err != nil {
			return nil, fmt.Errorf("aletheia: compile %s schema: %w", role, err)
		}
		p.schemas[role] = schema
		p.staticPrompts[role] = composeStaticPrompt(role, base, commonInstructions, prompt.Instructions)
	}
	return p, nil
}

func (p *roleProtocol) schemaFor(role roleID) *structuredoutput.Schema {
	return p.schemas[role]
}

// formatFor selects the response format from the effective backend capability.
// It never falls back to another mode, model or provider.
func (p *roleProtocol) formatFor(role roleID, backend *core.Backend) (structuredoutput.Mode, structuredoutput.Format, error) {
	if backend == nil {
		return 0, structuredoutput.Format{}, fmt.Errorf("aletheia: %s backend is nil", role)
	}
	schema := p.schemaFor(role)
	if schema == nil {
		return 0, structuredoutput.Format{}, fmt.Errorf("aletheia: unknown role %q", role)
	}
	mode := structuredoutput.JSONObject
	if backend.SupportsJSONSchemaResponseFormat() {
		mode = structuredoutput.JSONSchema
	}
	format, err := schema.Format(mode)
	if err != nil {
		return 0, structuredoutput.Format{}, fmt.Errorf("aletheia: prepare %s response format: %w", role, err)
	}
	return mode, format, nil
}

func decodeReply[D ~string](schema *structuredoutput.Schema, raw string) (roleReply[D], error) {
	reply, err := structuredoutput.Decode[roleReply[D]](schema, raw)
	if err != nil {
		return roleReply[D]{}, err
	}
	if strings.TrimSpace(reply.Content) == "" {
		return roleReply[D]{}, structuredoutput.NewValidationError("/content must contain non-whitespace text")
	}
	return reply, nil
}

func (p *roleProtocol) decodeGenerator(raw string) (generatorReply, error) {
	return decodeReply[generatorDecision](p.schemaFor(roleGenerator), raw)
}

func (p *roleProtocol) decodeVerifier(raw string) (verifierReply, error) {
	return decodeReply[verifierDecision](p.schemaFor(roleVerifier), raw)
}

func (p *roleProtocol) decodeReviser(raw string) (reviserReply, error) {
	return decodeReply[reviserDecision](p.schemaFor(roleReviser), raw)
}
