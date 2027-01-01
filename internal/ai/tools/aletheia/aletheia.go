package aletheia

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// RoleTool is the minimal live-registry tool contract each solver role may
// receive. It mirrors the registry's LangChainTool without importing the
// tools package.
type RoleTool interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
}

// ToolSource is the explicit live-registry view a role toolset is rebuilt
// from for each job.
type ToolSource interface {
	ListTools() []string
	GetTool(name string) (RoleTool, error)
}

const acknowledgmentText = "Aletheia accepted the request and is running it in the background; the result will be delivered to this chat when it completes."

type mode uint8

const (
	modeSolve mode = iota
	modeVerify
)

func (m mode) String() string {
	if m == modeVerify {
		return "verify"
	}
	return "solve"
}

type toolInput struct {
	Problem   string
	Context   string
	Criteria  string
	Candidate string
	Mode      mode
}

type toolRequest struct {
	ChatID    int64
	Problem   string
	Context   string
	Criteria  string
	Candidate string
	Mode      mode
}

type jobAdmitter interface {
	admit(ctx context.Context, req toolRequest) error
	shutdown(ctx context.Context) error
}

// Tool is the aletheia LangChain tool. Call validates, admits and acknowledges;
// the admitted job runs in the background.
type Tool struct {
	admitter jobAdmitter
}

func newTool(admitter jobAdmitter) *Tool {
	return &Tool{admitter: admitter}
}

func (t *Tool) Name() string { return "aletheia" }

func (t *Tool) Description() string {
	return `Solve or verify a problem asynchronously with iterative generation, independent verification and revision. Omit candidate to generate an answer; supply candidate with mode "verify" to evaluate an existing answer, or with mode "solve" to verify and improve it. The call returns immediately and the result is delivered to this chat when the job finishes.`
}

func (t *Tool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"problem": map[string]any{
						"type":        "string",
						"description": "The problem statement to solve or the question to verify an answer against. Required and must be non-blank.",
					},
					"context": map[string]any{
						"type":        "string",
						"description": "Optional supporting context the solver should use.",
					},
					"criteria": map[string]any{
						"type":        "string",
						"description": "Optional acceptance criteria the answer or verification should satisfy.",
					},
					"candidate": map[string]any{
						"type":        "string",
						"description": "Optional existing answer to verify or improve. Required and non-blank when mode is \"verify\"; with mode \"solve\" a supplied candidate starts at verification.",
					},
					"mode": map[string]any{
						"type":        "string",
						"enum":        []string{"solve", "verify"},
						"default":     "solve",
						"description": "\"solve\" (default) generates an answer and verifies it; \"verify\" evaluates the supplied candidate.",
					},
				},
				"required":             []string{"problem"},
				"additionalProperties": false,
			},
		},
	}
}

func (t *Tool) ValidateParameters(params map[string]any) error {
	_, err := parseToolInput(params)
	return err
}

func (t *Tool) HasRequestScopedState() bool { return false }

func (t *Tool) Call(ctx context.Context, input string) (string, error) {
	if t == nil || t.admitter == nil {
		return "", errors.New("aletheia tool is not initialized; report this to the operator")
	}
	if err := checkLiveContext(ctx); err != nil {
		return "", err
	}

	var params map[string]any
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf(
			"aletheia tool: the arguments are not a valid JSON object (%v); resubmit a single JSON object with a non-blank string \"problem\" and optional string fields \"context\", \"criteria\", \"candidate\" and \"mode\"",
			err,
		)
	}
	if params == nil {
		return "", errors.New("aletheia tool: the arguments must be a JSON object, not null; provide an object with a non-blank string \"problem\"")
	}

	in, err := parseToolInput(params)
	if err != nil {
		return "", err
	}

	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok || chatID == 0 {
		return "", errors.New("aletheia tool: no chat ID is available in the request state; the tool can only run inside an active chat request. This indicates a wiring problem, not invalid arguments; do not retry with different arguments")
	}

	if err := t.admitter.admit(ctx, toolRequest{
		ChatID:    chatID,
		Problem:   in.Problem,
		Context:   in.Context,
		Criteria:  in.Criteria,
		Candidate: in.Candidate,
		Mode:      in.Mode,
	}); err != nil {
		return "", err
	}
	return acknowledgmentText, nil
}

func parseToolInput(params map[string]any) (toolInput, error) {
	if params == nil {
		return toolInput{}, errors.New("aletheia tool: arguments must be a JSON object, not null; provide an object with a non-blank string \"problem\"")
	}

	for _, name := range slices.Sorted(maps.Keys(params)) {
		switch name {
		case "problem", "context", "criteria", "candidate", "mode":
		default:
			return toolInput{}, fmt.Errorf(
				"aletheia tool: unknown field %q; allowed fields are \"problem\", \"context\", \"criteria\", \"candidate\" and \"mode\"",
				name,
			)
		}
	}

	stringField := func(name string) (string, bool, error) {
		raw, present := params[name]
		if !present {
			return "", false, nil
		}
		value, ok := raw.(string)
		if !ok {
			return "", true, fmt.Errorf(
				"aletheia tool: field %q must be a string, got %T; pass a JSON string or omit the optional field",
				name, raw,
			)
		}
		return value, true, nil
	}

	problem, hasProblem, err := stringField("problem")
	if err != nil {
		return toolInput{}, err
	}
	if !hasProblem || strings.TrimSpace(problem) == "" {
		return toolInput{}, errors.New("aletheia tool: \"problem\" is required and must be a non-blank string; describe what should be solved")
	}

	contextText, _, err := stringField("context")
	if err != nil {
		return toolInput{}, err
	}
	criteria, _, err := stringField("criteria")
	if err != nil {
		return toolInput{}, err
	}

	candidate, hasCandidate, err := stringField("candidate")
	if err != nil {
		return toolInput{}, err
	}
	if hasCandidate && strings.TrimSpace(candidate) == "" {
		return toolInput{}, errors.New("aletheia tool: \"candidate\" must not be blank when provided; omit it to solve from scratch or supply the candidate text")
	}

	modeRaw, _, err := stringField("mode")
	if err != nil {
		return toolInput{}, err
	}
	resolved, err := parseMode(modeRaw)
	if err != nil {
		return toolInput{}, err
	}
	if resolved == modeVerify && !hasCandidate {
		return toolInput{}, errors.New("aletheia tool: mode \"verify\" requires a non-blank \"candidate\" string to evaluate; supply the candidate or use mode \"solve\"")
	}

	return toolInput{
		Problem:   problem,
		Context:   contextText,
		Criteria:  criteria,
		Candidate: candidate,
		Mode:      resolved,
	}, nil
}

func parseMode(raw string) (mode, error) {
	switch raw {
	case "", "solve":
		return modeSolve, nil
	case "verify":
		return modeVerify, nil
	default:
		return 0, fmt.Errorf(
			"aletheia tool: unknown mode %q; use \"solve\" (default) to generate and verify an answer, or \"verify\" to evaluate a supplied candidate",
			raw,
		)
	}
}

func checkLiveContext(ctx context.Context) error {
	if ctx == nil {
		return errors.New("aletheia tool: a live context is required; no solve job was started")
	}
	if err := ctx.Err(); err != nil {
		return fmt.Errorf(
			"aletheia tool: the calling request was already canceled (%v), so no solve job was started; retry the call from a live request if the work is still needed",
			err,
		)
	}
	return nil
}
