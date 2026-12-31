package aletheia

import (
	"context"
	"fmt"

	"github.com/hornwind/tg-harness/pkg/graph"
)

// Solve evaluates a request, generating a candidate first when req.Candidate
// is nil.
func (s *Solver) Solve(ctx context.Context, req Request, opts ...graph.RunOption) (Result, error) {
	return s.run(ctx, req, modeSolve, opts...)
}

// Verify evaluates a supplied candidate once.
func (s *Solver) Verify(ctx context.Context, req Request, opts ...graph.RunOption) (Result, error) {
	return s.run(ctx, req, modeVerify, opts...)
}

func (s *Solver) run(ctx context.Context, req Request, mode runMode, opts ...graph.RunOption) (Result, error) {
	validated, err := validateRequest(ctx, req, mode == modeVerify)
	if err != nil {
		return Result{}, err
	}

	initial, err := initialRunState(validated, mode)
	if err != nil {
		return Result{}, err
	}

	res, runErr := s.graph.Run(ctx, initial, opts...)
	return mapResult(res, runErr)
}

func (s *Solver) generate(ctx context.Context, in runState) (runState, error) {
	if err := ctx.Err(); err != nil {
		return in, err
	}
	reply, err := s.runRole(ctx, s.roles[roleGenerator], in)
	reply.usage.addTo(&in.usage.Generator, &in.usage.Compaction)
	if err != nil {
		return in, err
	}
	decision, ok := reply.decision.(generatorDecision)
	if !ok {
		return in, fmt.Errorf("aletheia: generator returned unexpected decision type %T", reply.decision)
	}
	switch decision {
	case generatorPropose:
		return in.acceptGeneratorProposal(reply.content), nil
	case generatorUnsolved:
		return in.acceptGeneratorUnsolved(reply.content), nil
	default:
		return in, fmt.Errorf("aletheia: unexpected generator decision %q", decision)
	}
}

func (s *Solver) verify(ctx context.Context, in runState) (runState, error) {
	if err := ctx.Err(); err != nil {
		return in, err
	}
	reply, err := s.runRole(ctx, s.roles[roleVerifier], in)
	reply.usage.addTo(&in.usage.Verifier, &in.usage.Compaction)
	if err != nil {
		return in, err
	}
	decision, ok := reply.decision.(verifierDecision)
	if !ok {
		return in, fmt.Errorf("aletheia: verifier returned unexpected decision type %T", reply.decision)
	}
	next, err := in.acceptVerification(Verdict(decision), reply.content)
	if err != nil {
		return in, err
	}
	return next, nil
}

func (s *Solver) revise(ctx context.Context, in runState) (runState, error) {
	if err := ctx.Err(); err != nil {
		return in, err
	}
	reply, err := s.runRole(ctx, s.roles[roleReviser], in)
	reply.usage.addTo(&in.usage.Reviser, &in.usage.Compaction)
	if err != nil {
		return in, err
	}
	decision, ok := reply.decision.(reviserDecision)
	if !ok {
		return in, fmt.Errorf("aletheia: reviser returned unexpected decision type %T", reply.decision)
	}
	switch decision {
	case reviserPropose:
		return in.acceptReviserProposal(reply.content), nil
	case reviserRestart:
		return in.acceptReviserRestart(reply.content), nil
	default:
		return in, fmt.Errorf("aletheia: unexpected reviser decision %q", decision)
	}
}
