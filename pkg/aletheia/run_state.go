package aletheia

import (
	"fmt"
	"strings"
)

// route is a static branch key written by a node before returning and read by
// the pure router. Route values never contain prompt or runtime data.
type route string

const (
	routeStartGenerator route = "start_generator"
	routeStartVerifier  route = "start_verifier"
	routePropose        route = "propose"
	routeUnsolved       route = "unsolved"
	routeApprove        route = "approve"
	routeRevise         route = "revise"
	routeRestart        route = "restart"
	routeInconclusive   route = "inconclusive"
	routeRejectRevise   route = "reject_revise"
	routeRejectRestart  route = "reject_restart"
)

func (r route) valid() bool {
	switch r {
	case routeStartGenerator, routeStartVerifier, routePropose, routeUnsolved,
		routeApprove, routeRevise, routeRestart, routeInconclusive,
		routeRejectRevise, routeRejectRestart:
		return true
	default:
		return false
	}
}

type runMode uint8

const (
	modeSolve runMode = iota
	modeVerify
)

const exhaustedExplanation = "step limit reached before the next role could start"

// runState is the accepted state carried between graph nodes for one run.
// Candidate and verification pointers belong to this run and are replaced,
// never mutated. usage is a run-local diagnostic accumulator shared through
// the pointer so observations from a failing node survive the discarded state
// returned with its error; update it in place and never reassign it.
type runState struct {
	problem, contextText, criteria string
	verifyOnly                     bool
	candidate                      *Candidate
	verification                   *Verification
	restartReason                  string
	next                           route
	status                         Status
	explanation                    string
	usage                          *Usage
}

// initialRunState builds the accepted state for a new run and selects the
// virtual entry route. The candidate is copied so caller mutations cannot
// affect the run. The entry transition costs zero graph steps.
func initialRunState(req Request, mode runMode) (runState, error) {
	state := runState{
		problem:     req.Problem,
		contextText: req.Context,
		criteria:    req.Criteria,
		verifyOnly:  mode == modeVerify,
		usage:       &Usage{},
	}
	switch mode {
	case modeSolve:
		if req.Candidate != nil {
			state.candidate = &Candidate{Content: req.Candidate.Content}
			state.next = routeStartVerifier
		} else {
			state.next = routeStartGenerator
		}
	case modeVerify:
		if req.Candidate == nil {
			return runState{}, fmt.Errorf("aletheia: verify requires a candidate")
		}
		state.candidate = &Candidate{Content: req.Candidate.Content}
		state.next = routeStartVerifier
	default:
		return runState{}, fmt.Errorf("aletheia: unknown run mode %d", mode)
	}
	return state, nil
}

func (s runState) installCandidate(content string) runState {
	s.candidate = &Candidate{Content: content}
	s.verification = nil
	s.explanation = ""
	s.restartReason = ""
	s.status = ""
	s.next = routePropose
	return s
}

func (s runState) acceptGeneratorProposal(content string) runState {
	return s.installCandidate(content)
}

func (s runState) acceptGeneratorUnsolved(explanation string) runState {
	s.explanation = explanation
	s.restartReason = ""
	s.status = Unsolved
	s.next = routeUnsolved
	return s
}

func (s runState) acceptVerification(verdict Verdict, feedback string) (runState, error) {
	switch verdict {
	case Approve, Revise, Restart, InconclusiveVerdict:
	default:
		return s, fmt.Errorf("aletheia: unknown verifier verdict %q", verdict)
	}
	s.verification = &Verification{Verdict: verdict, Feedback: feedback}
	s.explanation = ""
	s.restartReason = ""
	s.status = ""
	switch verdict {
	case Approve:
		s.status = Approved
		s.next = routeApprove
	case InconclusiveVerdict:
		s.status = Inconclusive
		s.next = routeInconclusive
	case Revise:
		if s.verifyOnly {
			s.status = Rejected
			s.next = routeRejectRevise
		} else {
			s.next = routeRevise
		}
	case Restart:
		if s.verifyOnly {
			s.status = Rejected
			s.next = routeRejectRestart
		} else {
			s.restartReason = feedback
			s.next = routeRestart
		}
	}
	return s, nil
}

func (s runState) acceptReviserProposal(content string) runState {
	return s.installCandidate(content)
}

func (s runState) acceptReviserRestart(reason string) runState {
	s.restartReason = reason
	s.explanation = ""
	s.status = ""
	s.next = routeRestart
	return s
}

func (s runState) exhaustionExplanation() string {
	if strings.TrimSpace(s.restartReason) != "" {
		return s.restartReason
	}
	return exhaustedExplanation
}
