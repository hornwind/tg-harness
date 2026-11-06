// Package codec holds the backend-neutral canonical value domain shared by
// the graph storage adapters: checked numeric width normalization, homogeneous
// typed arrays, whole-value nil as property removal, and the attribute merge
// and union semantics. Wire-specific artifacts (null sentinels, NUL stripping,
// vector wrappers, timestamp rendering) stay in the adapters.
//
// Existing persisted values are never rewritten. Integral and floating arrays
// remain distinct logical kinds: a nonempty cross-kind union fails validation
// before mutation instead of coercing either side. Legacy floating arrays
// unioned with new unclaimed-JSON-number arrays keep floating-kind behavior.
// There is no generic property serialization or stringification; values
// outside the flat scalar / homogeneous scalar-array contract are rejected
// and nothing is written.
//
// The exported surface is deliberately small because the consumers are the
// sibling adapter packages; the internal/ path already keeps the package
// module-private, and everything not needed across that seam stays
// unexported.
//
// A bare []float32 reaching the driver today is treated as a vector
// parameter, not an attribute array. Once attribute arrays are normalized
// through this package before wire encoding, a []float32 attribute array
// arrives as []float64: a deliberate seam change, not an accidental one.
package codec
