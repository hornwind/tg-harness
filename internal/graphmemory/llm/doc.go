// Package llm defines the schema-aware LLM client contract of the graph
// memory package (LLMClient, Tier, Message and the Schema types), the
// schema serialization and validation those calls carry (Serialize,
// Validate, NewDynamicSchema), and the CleanInput pinned input cleanup.
//
// The bundled generation client is intentionally absent from this tree:
// the sole LLMClient implementation is the bot-side pool-backed adapter
// in internal/ai/graphwire, and the pinned direct client remains only in
// the frozen reference copy pkg/graphmemory/llm. The package adds no
// retries on top of an implementation.
package llm
