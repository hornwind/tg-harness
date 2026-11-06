package bolt

import (
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// This file maps statement rows onto the consumer contracts and encodes the
// values the filter surface binds. Both providers share it because the row
// shapes and the bound values are neutral: what differs per provider is the
// statement text and its lexical rendering, never the projection contract.
//
// Row order is the ranking. A lexical statement orders by score descending
// on the server, so the mapping preserves the returned order exactly and
// never re-sorts: two rows with the same score keep the server's order,
// which is the only tie behavior the adapter can honor without inventing
// one.

// dateParamValue encodes one date comparison value. A supplied instant
// becomes the Python-compatible ISO string the stored timestamps are
// written in; an absent one binds a Go nil, so an absent date never reads
// as a present value server-side. The FalkorDB client's null sentinel is a
// client shape of that backend and must never appear in a Bolt parameter
// map.
func dateParamValue(date *time.Time) any {
	if date == nil {
		return nil
	}
	return utils.FormatPythonISO(*date)
}

// candidatesFromRows maps uuid/score rows onto scored candidates in the
// order the statement returned them.
func candidatesFromRows(rows []map[string]any, op string) ([]search.Candidate, error) {
	candidates := make([]search.Candidate, 0, len(rows))
	for i, row := range rows {
		uuid, err := rowUUID(row, i, op)
		if err != nil {
			return nil, err
		}
		score, err := rowScore(row, i, op)
		if err != nil {
			return nil, err
		}
		candidates = append(candidates, search.Candidate{UUID: uuid, Score: score})
	}
	return candidates, nil
}

// uuidCandidatesFromRows maps uuid-only rows, the traversal projection,
// onto unscored candidates in row order: traversal contributes order, not a
// score.
func uuidCandidatesFromRows(rows []map[string]any, op string) ([]search.Candidate, error) {
	candidates := make([]search.Candidate, 0, len(rows))
	for i, row := range rows {
		uuid, err := rowUUID(row, i, op)
		if err != nil {
			return nil, err
		}
		candidates = append(candidates, search.Candidate{UUID: uuid})
	}
	return candidates, nil
}

// embeddingsFromRows maps uuid/vector rows onto the UUID-to-vector map the
// reranker consumes. A row without a stored vector drops out: a candidate
// with no vector cannot be scored, and omitting it keeps the map's meaning
// "candidates this reader can score".
func embeddingsFromRows(rows []map[string]any, column, op string) (map[string][]float64, error) {
	vectors := make(map[string][]float64, len(rows))
	for i, row := range rows {
		uuid, err := rowUUID(row, i, op)
		if err != nil {
			return nil, err
		}
		vector, stored, err := rowFloatVector(row, column, i, op)
		if err != nil {
			return nil, err
		}
		if !stored {
			continue
		}
		vectors[uuid] = vector
	}
	return vectors, nil
}

// countsFromRows maps uuid/score rows onto per-UUID integers, the mention
// counter's projection. A count that is not a whole number means the
// projection changed.
func countsFromRows(rows []map[string]any, op string) (map[string]int, error) {
	counts := make(map[string]int, len(rows))
	for i, row := range rows {
		uuid, err := rowUUID(row, i, op)
		if err != nil {
			return nil, err
		}
		score, err := rowScore(row, i, op)
		if err != nil {
			return nil, err
		}
		counts[uuid] = int(score)
	}
	return counts, nil
}

// neighborCountsFromRows maps count/uuid rows onto the neighbor projection
// entries the label propagation consumes.
func neighborCountsFromRows(rows []map[string]any, op string) ([]NeighborCount, error) {
	neighbors := make([]NeighborCount, 0, len(rows))
	for i, row := range rows {
		uuid, err := rowUUID(row, i, op)
		if err != nil {
			return nil, err
		}
		count, err := rowNeighborCount(row, i, op)
		if err != nil {
			return nil, err
		}
		neighbors = append(neighbors, NeighborCount{NodeUUID: uuid, EdgeCount: count})
	}
	return neighbors, nil
}

// rowUUID reads the uuid column of one row.
func rowUUID(row map[string]any, index int, op string) (string, error) {
	value, present := row["uuid"]
	if !present {
		return "", grapherr.NewValidationError(op, fmt.Sprintf(
			"search result row %d carries no %q column: the statement's projection and this reader disagree. Report the statement that produced it", index, "uuid"))
	}
	uuid, ok := value.(string)
	if !ok {
		return "", grapherr.NewValidationError(op, fmt.Sprintf(
			"search result row %d column %q is %T instead of a string: the statement's projection and this reader disagree. Report the statement that produced it", index, "uuid", value))
	}
	return uuid, nil
}

// rowScore reads the score column of one row as a number.
func rowScore(row map[string]any, index int, op string) (float64, error) {
	value, present := row["score"]
	if !present {
		return 0, grapherr.NewValidationError(op, fmt.Sprintf(
			"search result row %d carries no %q column: the statement's projection and this reader disagree. Report the statement that produced it", index, "score"))
	}
	switch typed := value.(type) {
	case float64:
		return typed, nil
	case float32:
		return float64(typed), nil
	case int64:
		return float64(typed), nil
	case int:
		return float64(typed), nil
	default:
		return 0, grapherr.NewValidationError(op, fmt.Sprintf(
			"search result row %d column %q is %T instead of a number: the statement's projection and this reader disagree. Report the statement that produced it", index, "score", value))
	}
}

// rowCount reads the count column of one row as an integer.
func rowNeighborCount(row map[string]any, index int, op string) (int, error) {
	value, present := row["count"]
	if !present {
		return 0, grapherr.NewValidationError(op, fmt.Sprintf(
			"neighbor projection row %d carries no %q column: the statement's projection and this reader disagree. Report the statement that produced it", index, "count"))
	}
	switch typed := value.(type) {
	case int64:
		return int(typed), nil
	case int:
		return typed, nil
	case float64:
		return int(typed), nil
	default:
		return 0, grapherr.NewValidationError(op, fmt.Sprintf(
			"neighbor projection row %d column %q is %T instead of a count: the statement's projection and this reader disagree. Report the statement that produced it", index, "count", value))
	}
}

// rowFloatVector reads one stored vector column. The second result reports
// whether a vector was stored: an absent or null column is not an error
// here, because a candidate without a vector legitimately drops out of the
// reranker's input.
func rowFloatVector(row map[string]any, column string, index int, op string) ([]float64, bool, error) {
	switch typed := row[column].(type) {
	case nil:
		return nil, false, nil
	case []float32:
		vector := make([]float64, len(typed))
		for i, value := range typed {
			vector[i] = float64(value)
		}
		return vector, true, nil
	case []float64:
		return typed, true, nil
	case []any:
		vector := make([]float64, 0, len(typed))
		for _, element := range typed {
			switch value := element.(type) {
			case float64:
				vector = append(vector, value)
			case float32:
				vector = append(vector, float64(value))
			case int64:
				vector = append(vector, float64(value))
			default:
				return nil, false, grapherr.NewValidationError(op, fmt.Sprintf(
					"stored vector column %q of row %d holds a %T element instead of a number: the value codec and this reader disagree. Re-ingest the record or inspect the stored vector", column, index, element))
			}
		}
		return vector, true, nil
	default:
		return nil, false, grapherr.NewValidationError(op, fmt.Sprintf(
			"stored vector column %q of row %d is %T instead of a float list: the value codec and this reader disagree. Re-ingest the record or inspect the stored vector", column, index, row[column]))
	}
}
