package aletheia

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"unicode"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

const (
	searchToolsName = "search_tools"
	callToolName    = "call_tool"
)

func resolveSettings(deps Dependencies, applied settings) (solverSettings, error) {
	if err := validateDependencies(deps); err != nil {
		return solverSettings{}, err
	}

	cfg := solverSettings{
		graphOptions:         slices.Clone(applied.graphOptions),
		maxValidationRetries: applied.maxValidationRetries,
		instructions:         applied.instructions,
	}

	var err error
	if cfg.generator, err = resolveRole(roleGenerator, applied.generator, deps); err != nil {
		return solverSettings{}, err
	}
	if cfg.verifier, err = resolveRole(roleVerifier, applied.verifier, deps); err != nil {
		return solverSettings{}, err
	}
	if cfg.reviser, err = resolveRole(roleReviser, applied.reviser, deps); err != nil {
		return solverSettings{}, err
	}
	if cfg.maxValidationRetries < 0 {
		return solverSettings{}, fmt.Errorf("aletheia: validation retries must be nonnegative, got %d", cfg.maxValidationRetries)
	}

	if cfg.generator.tools, err = freezeToolset(roleGenerator, applied.generator.tools); err != nil {
		return solverSettings{}, err
	}
	if cfg.verifier.tools, err = freezeToolset(roleVerifier, applied.verifier.tools); err != nil {
		return solverSettings{}, err
	}
	if cfg.reviser.tools, err = freezeToolset(roleReviser, applied.reviser.tools); err != nil {
		return solverSettings{}, err
	}

	return cfg, nil
}

func validateDependencies(deps Dependencies) error {
	if deps.Backend == nil {
		return errors.New("aletheia: base backend is required")
	}
	if deps.Registry == nil {
		return errors.New("aletheia: backend registry is required")
	}
	if deps.Pool == nil {
		return errors.New("aletheia: agent pool is required")
	}
	if strings.TrimSpace(deps.Compaction.ArchiveDir) == "" {
		return errors.New("aletheia: compaction archive directory is required")
	}
	if err := validateBackend(deps.Backend); err != nil {
		return fmt.Errorf("aletheia: base backend: %w", err)
	}
	return nil
}

func resolveRole(role roleID, raw roleSettings, deps Dependencies) (resolvedRole, error) {
	backend := deps.Backend
	if raw.backendSet {
		if raw.backend == nil {
			return resolvedRole{}, fmt.Errorf("aletheia: %s backend override must not be nil", role)
		}
		backend = raw.backend
	}
	if err := validateBackend(backend); err != nil {
		return resolvedRole{}, fmt.Errorf("aletheia: %s backend: %w", role, err)
	}
	if err := validateRoleLimits(role, backend, deps.Compaction); err != nil {
		return resolvedRole{}, err
	}
	return resolvedRole{backend: backend, prompt: raw.prompt}, nil
}

func validateBackend(backend *core.Backend) error {
	if backend == nil {
		return errors.New("backend is nil")
	}
	if strings.TrimSpace(backend.GetName()) == "" {
		return errors.New("backend name is blank")
	}
	if backend.GetLLM() == nil {
		return errors.New("backend has no concrete model client")
	}
	return nil
}

func validateRoleLimits(role roleID, backend *core.Backend, compaction config.CompactionConfig) error {
	_, err := sessioncompact.ComputeLimits(sessioncompact.LimitInput{
		Backend:           backend.GetName(),
		ContextTokens:     backend.GetContextLength(),
		TargetRatio:       compaction.TargetRatio,
		TriggerRatio:      compaction.TriggerRatio,
		GenerationReserve: compaction.GenerationReserve,
		MaxTokensHint:     max(0, backend.GetMaxTokens()),
	}, nil)
	if err != nil {
		return fmt.Errorf("aletheia: %s backend %q compaction limits: %w", role, backend.GetName(), err)
	}
	return nil
}

// freezeToolset validates a role's tool declarations and returns an owned copy.
// Empty declarations drop any supplied executor; nonempty declarations require
// a usable executor and are deep-copied in caller order.
func freezeToolset(role roleID, raw Toolset) (Toolset, error) {
	if len(raw.Tools) == 0 {
		if strings.TrimSpace(raw.Catalog) == "" {
			return Toolset{}, nil
		}
		return Toolset{}, fmt.Errorf("aletheia: %s toolset: catalog requires at least one declared tool", role)
	}
	if isNilInterface(raw.Executor) {
		return Toolset{}, fmt.Errorf("aletheia: %s toolset: nonempty tool declarations require a usable executor", role)
	}

	frozen := make([]llms.Tool, 0, len(raw.Tools))
	seen := make(map[string]struct{}, len(raw.Tools))
	hasDiscovery := false
	for i, tool := range raw.Tools {
		if tool.Function == nil {
			return Toolset{}, fmt.Errorf("aletheia: %s toolset: tool %d has a nil function definition", role, i)
		}
		if tool.Type != "function" {
			return Toolset{}, fmt.Errorf("aletheia: %s toolset: tool %d (%q) has unsupported type %q; expected \"function\"", role, i, tool.Function.Name, tool.Type)
		}
		name := tool.Function.Name
		if strings.TrimSpace(name) == "" {
			return Toolset{}, fmt.Errorf("aletheia: %s toolset: tool %d has a blank name", role, i)
		}
		if strings.ContainsFunc(name, unicode.IsSpace) {
			return Toolset{}, fmt.Errorf("aletheia: %s toolset: tool %d name %q must not contain whitespace", role, i, name)
		}
		if _, dup := seen[name]; dup {
			return Toolset{}, fmt.Errorf("aletheia: %s toolset: duplicate tool name %q", role, name)
		}
		seen[name] = struct{}{}
		if name == searchToolsName || name == callToolName {
			hasDiscovery = true
		}

		fn := *tool.Function
		if fn.Parameters != nil {
			// Freeze the wire representation without converting numbers through float64.
			data, err := json.Marshal(fn.Parameters)
			if err != nil || len(data) == 0 || data[0] != '{' {
				return Toolset{}, fmt.Errorf("aletheia: %s toolset: tool %d parameters must encode a JSON object", role, i)
			}
			fn.Parameters = json.RawMessage(data)
		}
		frozen = append(frozen, llms.Tool{Type: tool.Type, Function: &fn})
	}

	catalog := raw.Catalog
	if strings.TrimSpace(catalog) == "" {
		catalog = ""
	} else if !hasDiscovery {
		return Toolset{}, fmt.Errorf("aletheia: %s toolset: catalog requires %q or %q to be declared", role, searchToolsName, callToolName)
	}
	return Toolset{Tools: frozen, Executor: raw.Executor, Catalog: catalog}, nil
}

func isNilInterface(value any) bool {
	if value == nil {
		return true
	}
	v := reflect.ValueOf(value)
	switch v.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		return v.IsNil()
	default:
		return false
	}
}

// validateRequest validates and copies a request before any graph, queue or
// model work. verifyOnly additionally requires a supplied candidate.
func validateRequest(ctx context.Context, req Request, verifyOnly bool) (Request, error) {
	if ctx == nil {
		return Request{}, errors.New("aletheia: context is required")
	}
	if strings.TrimSpace(req.Problem) == "" {
		return Request{}, errors.New("aletheia: problem must not be blank")
	}
	copied := Request{
		Problem:  req.Problem,
		Context:  req.Context,
		Criteria: req.Criteria,
	}
	if req.Candidate == nil {
		if verifyOnly {
			return Request{}, errors.New("aletheia: verify requires a candidate")
		}
		return copied, nil
	}
	if strings.TrimSpace(req.Candidate.Content) == "" {
		return Request{}, errors.New("aletheia: candidate content must not be blank")
	}
	copied.Candidate = &Candidate{Content: req.Candidate.Content}
	return copied, nil
}
