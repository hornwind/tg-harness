package graphmemory

import (
	"context"
	"errors"
	"math"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/usercontext"
)

const opUserContextFacts = "read-user-context-facts"

// UserContextFactsInput selects current participant facts within one trusted
// group. Query optionally supplies the current message for semantic ordering.
type UserContextFactsInput struct {
	GroupID        string
	Username       string
	EvaluatedAt    time.Time
	CandidateLimit int
	Query          string
	MinCosineScore *float64
}

// UserContextFactsResult keeps nickname context distinct from additional
// message-relevant facts so the caller can budget and deduplicate both lists.
type UserContextFactsResult struct {
	NicknameFacts []models.EntityEdge
	MessageFacts  []models.EntityEdge
}

// ReadUserContextFacts resolves a unique username and reads its current facts.
// Identity and fact candidates are bounded by the storage queries.
func (g *GraphMemory) ReadUserContextFacts(ctx context.Context, in UserContextFactsInput) (UserContextFactsResult, error) {
	var result UserContextFactsResult
	ctx, release, err := g.beginOp(ctx, opUserContextFacts)
	if err != nil {
		return result, err
	}
	defer release()
	if err := ctx.Err(); err != nil {
		return result, grapherr.NewCancelledError(opUserContextFacts, err)
	}
	if in.GroupID == "" || in.CandidateLimit <= 0 || in.EvaluatedAt.IsZero() {
		return result, grapherr.NewValidationError(opUserContextFacts, "a group, positive candidate limit and evaluation time are required")
	}
	pattern, usable := usercontext.NamePattern(in.Username)
	if !usable {
		return result, nil
	}
	bound, err := g.bound(ctx, &in.GroupID)
	if err != nil {
		return result, err
	}
	reader := bound.ops.userContext
	if reader == nil {
		return result, grapherr.NewValidationError(opUserContextFacts, "the storage backend has no participant reader")
	}
	uuids, err := reader.FindUserContextNodes(ctx, pattern)
	if err != nil {
		return result, err
	}
	var participant string
	for _, uuid := range uuids {
		if uuid == "" {
			return result, grapherr.QueryError(opUserContextFacts, grapherr.ErrNotFound)
		}
		if participant != "" && uuid != participant {
			return result, nil
		}
		participant = uuid
	}
	if participant == "" {
		return result, nil
	}
	readNickname := func() ([]models.EntityEdge, error) {
		return reader.ReadUserContextFacts(ctx, participant, in.EvaluatedAt.UTC(), in.CandidateLimit, nil, 0)
	}
	if in.Query == "" {
		result.NicknameFacts, err = readNickname()
		return result, err
	}
	var baseErr, messageErr error
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		result.NicknameFacts, baseErr = readNickname()
	}()
	go func() {
		defer wg.Done()
		result.MessageFacts, messageErr = g.readMessageContext(ctx, reader, participant, in)
	}()
	wg.Wait()
	if baseErr != nil {
		return result, errors.Join(baseErr, messageErr)
	}
	if err := ctx.Err(); err != nil {
		return result, grapherr.NewCancelledError(opUserContextFacts, err)
	}
	return result, messageErr
}

func (g *GraphMemory) readMessageContext(ctx context.Context, reader participantReader, participant string, in UserContextFactsInput) ([]models.EntityEdge, error) {
	minimum := search.EdgeHybridRRF.MinScore
	if in.MinCosineScore != nil {
		minimum = *in.MinCosineScore
	}
	if math.IsNaN(minimum) || math.IsInf(minimum, 0) || minimum < 0 || minimum > 1 {
		return nil, grapherr.NewValidationError(opUserContextFacts, "the cosine score floor must be finite and between zero and one")
	}
	vectors, err := g.emb.EmbedBatch(ctx, []string{in.Query})
	if err != nil {
		return nil, err
	}
	if len(vectors) != 1 || len(vectors[0]) != g.storage.VectorDimension() {
		return nil, grapherr.NewValidationError(opUserContextFacts, "the query embedder returned an unexpected vector count or dimension")
	}
	vector := append([]float32(nil), vectors[0]...)
	var squaredNorm float64
	for _, value := range vector {
		v := float64(value)
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, grapherr.NewValidationError(opUserContextFacts, "the query embedding contains a nonfinite value")
		}
		squaredNorm += v * v
	}
	if squaredNorm == 0 {
		return nil, grapherr.NewValidationError(opUserContextFacts, "the query embedding has zero norm")
	}
	// A unit query keeps the provider's dot product bounded without changing
	// cosine ordering. Stored vectors are normalized by their own norms.
	norm := math.Sqrt(squaredNorm)
	for i := range vector {
		vector[i] = float32(float64(vector[i]) / norm)
	}
	return reader.ReadUserContextFacts(ctx, participant, in.EvaluatedAt.UTC(), in.CandidateLimit, vector, minimum)
}
