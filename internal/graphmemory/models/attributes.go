package models

// Attributes holds custom descriptor-defined values: flat scalars
// (string, bool, number, null) or homogeneous arrays of one scalar type.
// Nested maps are never flattened; ValidateAttributes rejects them.
type Attributes map[string]any
