// Package llm defines the schema-aware LLM client contract of the graph
// memory package and the bundled adapter implementing it.
//
// The LLMClient call contract carries a per-call response schema and a
// model-tier selector; tier resolution belongs to the client
// implementation and the package API never exposes model names. The
// bundled adapter owns its generation client over the in-tree
// langchaingo copy: it appends the serialized schema to the final prompt
// message exactly once, requests JSON mode, always requests temperature
// 1 (the in-tree client omits the field on the wire for its
// reasoning-model families), strips wrapping code fences from the
// response, decodes it and validates the top level against the schema
// locally. It does not claim server-enforced schema validation.
//
// One generation attempt is the request plus the content read, the
// fence strip and the JSON decode; transport retry hardening wraps
// exactly that unit, and schema conformance is checked once after the
// attempt path concludes.
package llm
