package aletheia

import (
	"fmt"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

type roleID string

const (
	roleGenerator roleID = "generator"
	roleVerifier  roleID = "verifier"
	roleReviser   roleID = "reviser"
)

// solverSettings is the resolved, frozen configuration owned by one Solver.
type solverSettings struct {
	graphOptions         []graph.CompileOption
	maxValidationRetries int
	instructions         string
	generator            resolvedRole
	verifier             resolvedRole
	reviser              resolvedRole
}

// resolvedRole holds one role's effective backend, frozen toolset and prompt.
type resolvedRole struct {
	backend *core.Backend
	tools   Toolset
	prompt  RolePrompt
}

// Solver evaluates and improves candidates using frozen role configuration. It
// is immutable after New and retains no request, candidate or run state.
type Solver struct {
	deps     Dependencies
	cfg      solverSettings
	protocol *roleProtocol
	roles    map[roleID]roleConfig
	graph    *graph.Graph[runState]
}

// New validates dependencies and options, compiles the role protocol and
// schemas once and compiles the solver graph once. It performs no model calls,
// filesystem writes, pool submission or background work.
func New(deps Dependencies, opts ...Option) (*Solver, error) {
	applied := defaultSettings()
	for i, opt := range opts {
		if opt == nil {
			return nil, fmt.Errorf("aletheia: option %d is nil", i)
		}
		if err := opt(&applied); err != nil {
			return nil, fmt.Errorf("aletheia: option %d: %w", i, err)
		}
	}
	cfg, err := resolveSettings(deps, applied)
	if err != nil {
		return nil, err
	}
	solver := &Solver{deps: deps, cfg: cfg}

	prompts := map[roleID]RolePrompt{
		roleGenerator: cfg.generator.prompt,
		roleVerifier:  cfg.verifier.prompt,
		roleReviser:   cfg.reviser.prompt,
	}
	protocol, err := newRoleProtocol(cfg.instructions, prompts)
	if err != nil {
		return nil, err
	}
	solver.protocol = protocol

	roles := make(map[roleID]roleConfig, 3)
	for _, id := range []roleID{roleGenerator, roleVerifier, roleReviser} {
		resolved, err := cfg.forRole(id)
		if err != nil {
			return nil, err
		}
		_, format, err := protocol.formatFor(id, resolved.backend)
		if err != nil {
			return nil, err
		}
		roleCfg := roleConfig{
			name:     string(id),
			backend:  resolved.backend,
			tools:    resolved.tools.Tools,
			executor: resolved.tools.Executor,
			format:   format,
		}
		roleCfg.history = roleHistory(protocol, id, resolved.backend, resolved.tools.Catalog)
		roleCfg.decode = roleDecoder(protocol, id)
		roles[id] = roleCfg
	}
	solver.roles = roles

	compiled, err := buildGraph(roleNodes{
		generator: solver.generate,
		verifier:  solver.verify,
		reviser:   solver.revise,
	}, solver.cfg.graphOptions...)
	if err != nil {
		return nil, fmt.Errorf("aletheia: compile solver graph: %w", err)
	}
	solver.graph = compiled
	return solver, nil
}

func roleHistory(protocol *roleProtocol, id roleID, backend *core.Backend, catalog string) func(runState) ([]llms.MessageContent, error) {
	return func(in runState) ([]llms.MessageContent, error) {
		switch id {
		case roleGenerator:
			prepared, err := protocol.prepareGenerator(backend, generatorInput{
				Problem: in.problem, Context: in.contextText, Criteria: in.criteria,
				RestartReason: in.restartReason, Catalog: catalog,
			})
			if err != nil {
				return nil, err
			}
			return prepared.History, nil
		case roleVerifier:
			if in.candidate == nil {
				return nil, fmt.Errorf("aletheia: verifier requires a candidate")
			}
			prepared, err := protocol.prepareVerifier(backend, verifierInput{
				Problem: in.problem, Context: in.contextText, Criteria: in.criteria,
				Candidate: in.candidate.Content, Catalog: catalog,
			})
			if err != nil {
				return nil, err
			}
			return prepared.History, nil
		case roleReviser:
			if in.candidate == nil {
				return nil, fmt.Errorf("aletheia: reviser requires a candidate")
			}
			if in.verification == nil {
				return nil, fmt.Errorf("aletheia: reviser requires verification feedback")
			}
			prepared, err := protocol.prepareReviser(backend, reviserInput{
				Problem: in.problem, Context: in.contextText, Criteria: in.criteria,
				Candidate: in.candidate.Content, Feedback: in.verification.Feedback,
				Catalog: catalog,
			})
			if err != nil {
				return nil, err
			}
			return prepared.History, nil
		default:
			return nil, fmt.Errorf("aletheia: unknown role %q", id)
		}
	}
}

func roleDecoder(protocol *roleProtocol, id roleID) func(string) (reply, error) {
	return func(raw string) (reply, error) {
		switch id {
		case roleGenerator:
			decoded, err := protocol.decodeGenerator(raw)
			if err != nil {
				return reply{}, err
			}
			return reply{decision: decoded.Decision, content: decoded.Content}, nil
		case roleVerifier:
			decoded, err := protocol.decodeVerifier(raw)
			if err != nil {
				return reply{}, err
			}
			return reply{decision: decoded.Decision, content: decoded.Content}, nil
		case roleReviser:
			decoded, err := protocol.decodeReviser(raw)
			if err != nil {
				return reply{}, err
			}
			return reply{decision: decoded.Decision, content: decoded.Content}, nil
		default:
			return reply{}, fmt.Errorf("aletheia: unknown role %q", id)
		}
	}
}

// forRole returns the frozen configuration for a known role.
func (c solverSettings) forRole(id roleID) (resolvedRole, error) {
	switch id {
	case roleGenerator:
		return c.generator, nil
	case roleVerifier:
		return c.verifier, nil
	case roleReviser:
		return c.reviser, nil
	default:
		return resolvedRole{}, fmt.Errorf("aletheia: unknown role %q", id)
	}
}
