// Package models holds the node and edge data structures ported from the
// pinned graphiti models (Episodic, Entity, Community and Saga nodes;
// RELATES_TO, MENTIONS, HAS_MEMBER, HAS_EPISODE and NEXT_EPISODE edges)
// plus the built-in identifier and attribute-value validation.
//
// The types are data/validation-only: they import no driver package and
// no identifiers or timestamps are generated here - construction defaults
// (random UUIDv4, UTC creation stamps) come from the injected seams at the
// call site. Python model methods are deliberately not ported.
package models
