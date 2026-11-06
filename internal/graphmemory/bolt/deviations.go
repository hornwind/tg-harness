package bolt

import (
	"fmt"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// The backend lexical contract: the two providers' lexical engines are
// different implementations, and the differences that could change which rows
// a query matches were measured on the pinned servers and accepted before
// implementation. Each provider file set carries those rows as a Go register
// of Deviation values whose identifiers are exactly the accepted row
// identifiers for that provider.
//
// Every row is classified. A unit row is a difference this package causes
// or compensates for in its own rendering and translation, so a unit
// fixture pins it here. A live row is a server behavior no fake can
// reproduce, so it names the live check that verifies it against the pinned
// servers. A row with neither classification would be a silent semantic
// hole, and a live row without a check identifier would be unverifiable;
// validateRegister rejects both.

const opDeviations = "lexical-deviations"

// Deviation sources: the decision record's accepted lexical rows, and the
// owner adjudication that accepted the one derivation the record's row set
// does not cover.
const (
	sourceDecisionRecord = "G0-06:lexical-deviations"
	sourceAdjudication5  = "coordinator adjudication 5"
)

// Verif classifies how an accepted lexical deviation is verified.
type Verif string

const (
	// VerifUnit marks a deviation provable against a scripted statement
	// runner through this package's own rendering.
	VerifUnit Verif = "unit"
	// VerifLive marks a deviation that is provider-server behavior,
	// verified by the final live acceptance matrix.
	VerifLive Verif = "live"
)

// Deviation is one accepted row of the backend lexical contract table. ID
// is exactly the accepted row identifier recorded for this provider in the
// decision record's lexical-deviation slot, or the identifier of the one
// derivation the owner adjudication accepted beyond that set; Source names
// which of the two accepted the row. The register and the record are
// cross-checked in both directions at acceptance time.
type Deviation struct {
	ID           string
	Source       string // sourceDecisionRecord or sourceAdjudication5
	Scope        string // entity | fact | episode | community | shared
	Kind         string // tokenization | operator | escaping | match-set | limit
	Example      string
	Downstream   string
	Verification Verif
	LiveCheckID  string // required when Verification is live: the named live check
}

// validateRegister rejects a register that cannot account for its rows:
// an empty, duplicated or unsourced identifier, an unclassified row, a live
// row without the check that verifies it, and a unit row that names a live
// check as well.
func validateRegister(provider string, rows []Deviation) error {
	if len(rows) == 0 {
		return grapherr.NewValidationError(opDeviations, fmt.Sprintf(
			"the %s lexical deviation register is empty: every accepted deviation row for a provider must be accounted for, or the unaccounted difference becomes a silent semantic hole", provider))
	}
	seen := make(map[string]struct{}, len(rows))
	for i, row := range rows {
		if row.ID == "" {
			return grapherr.NewValidationError(opDeviations, fmt.Sprintf(
				"the %s lexical deviation register row %d carries no identifier: a row without an identifier cannot be matched against the accepted decision-record rows", provider, i))
		}
		if row.Source != sourceDecisionRecord && row.Source != sourceAdjudication5 {
			return grapherr.NewValidationError(opDeviations, fmt.Sprintf(
				"the %s lexical deviation row %q names the source %q: every row is accepted either by the decision record or by the owner adjudication, and an unattributed row cannot be traced to its acceptance", provider, row.ID, row.Source))
		}
		if _, duplicate := seen[row.ID]; duplicate {
			return grapherr.NewValidationError(opDeviations, fmt.Sprintf(
				"the %s lexical deviation register lists %q twice: one accepted row is one register row", provider, row.ID))
		}
		seen[row.ID] = struct{}{}
		switch row.Verification {
		case VerifUnit:
			if row.LiveCheckID != "" {
				return grapherr.NewValidationError(opDeviations, fmt.Sprintf(
					"the %s lexical deviation row %q is classified as unit-verified but also names the live check %q: a row is verified one way, so state the unit fixture and drop the live check", provider, row.ID, row.LiveCheckID))
			}
		case VerifLive:
			if row.LiveCheckID == "" {
				return grapherr.NewValidationError(opDeviations, fmt.Sprintf(
					"the %s lexical deviation row %q is classified as live-verified but names no live check: a live row without a check identifier can never be verified, so it would stay an unproven claim", provider, row.ID))
			}
		default:
			return grapherr.NewValidationError(opDeviations, fmt.Sprintf(
				"the %s lexical deviation row %q carries the verification %q: classify it as %q or %q so its evidence is known", provider, row.ID, row.Verification, VerifUnit, VerifLive))
		}
	}
	return nil
}
