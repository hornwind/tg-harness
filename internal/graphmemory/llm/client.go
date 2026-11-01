package llm

import "context"

// Tier selects which configured model serves a call. Resolution belongs
// to the client implementation; the package API never exposes model
// names.
type Tier uint8

const (
	TierDefault Tier = iota
	TierSmall
)

type Role uint8

const (
	RoleSystem Role = iota
	RoleUser
)

// Message is one prompt message. The adapter appends the configured
// extraction-language instruction to message 0 before sending (upstream
// parity: the generic client mutates message 0). The instruction STRING
// is config, not code: callers source it from the prompts package, so
// this package never depends on prompt text.
type Message struct {
	Role Role
	Text string
}

// Schema is an insertion-ordered response schema: property names in
// order, with requiredness, plus array/item structure for list outputs.
// ASCII mode is not an option here: the schema append always uses the
// escaping serialization mode, pinned inside Serialize.
type Schema struct {
	Name        string // rendered as the "title" key
	Description string // optional; empty renders no description key
	Properties  []Property
	Defs        []Def // named nested object definitions ($defs)
}

// Def is one named nested object definition an array property's items
// can reference.
type Def struct {
	Name        string
	Description string
	Properties  []Property
}

type Property struct {
	Name        string
	Type        string // "string", "array", ... as prompted
	Description string
	Required    bool
	Title       string // rendered when non-empty; derived for dynamic schemas
	Nullable    bool   // renders anyOf [shape, null] and accepts null
	HasDefault  bool   // renders the "default" key from Default; nil Default renders null
	Default     any    // the default value to render; nil means the pinned explicit-null default
	Items       *Items // array item structure; nil for non-array types
}

// Items describes one array property's item: a scalar type or a
// reference to a named Def.
type Items struct {
	Type string // scalar item type; empty when Ref is set
	Ref  string // Def name; rendered as "#/$defs/<Ref>"
}

// LLMClient generates structured responses. Implementations own their
// transport and declare a single retry owner; the package adds no
// retries on top. Cancellation must surface as the ctx error, not a
// generic transport failure.
type LLMClient interface {
	Generate(ctx context.Context, tier Tier, messages []Message, schema *Schema) (string, error)
}
