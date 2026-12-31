package aletheia

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

type generatorInput struct {
	Problem       string
	Context       string
	Criteria      string
	RestartReason string // set only for a restarted Generator
	Catalog       string
	Extras        []llms.MessageContent
}

type verifierInput struct {
	Problem   string
	Context   string
	Criteria  string
	Candidate string
	Catalog   string
	Extras    []llms.MessageContent
}

type reviserInput struct {
	Problem   string
	Context   string
	Criteria  string
	Candidate string
	Feedback  string
	Catalog   string
	Extras    []llms.MessageContent
}

type generatorRequest struct {
	Problem       string `json:"problem"`
	Context       string `json:"context,omitempty"`
	Criteria      string `json:"criteria,omitempty"`
	RestartReason string `json:"restart_reason,omitempty"`
}

type verifierRequest struct {
	Problem   string `json:"problem"`
	Context   string `json:"context,omitempty"`
	Criteria  string `json:"criteria,omitempty"`
	Candidate string `json:"candidate"`
}

type reviserRequest struct {
	Problem   string `json:"problem"`
	Context   string `json:"context,omitempty"`
	Criteria  string `json:"criteria,omitempty"`
	Candidate string `json:"candidate"`
	Feedback  string `json:"feedback"`
}

type preparedRole struct {
	History []llms.MessageContent
	Layout  sessioncompact.Layout
	Format  structuredoutput.Format
	Mode    structuredoutput.Mode
}

func (p *roleProtocol) prepareGenerator(backend *core.Backend, in generatorInput) (preparedRole, error) {
	body := generatorRequest{
		Problem:       in.Problem,
		Context:       optionalText(in.Context),
		Criteria:      optionalText(in.Criteria),
		RestartReason: optionalText(in.RestartReason),
	}
	return p.prepare(roleGenerator, backend, body, in.Catalog, in.Extras)
}

func (p *roleProtocol) prepareVerifier(backend *core.Backend, in verifierInput) (preparedRole, error) {
	body := verifierRequest{
		Problem:   in.Problem,
		Context:   optionalText(in.Context),
		Criteria:  optionalText(in.Criteria),
		Candidate: in.Candidate,
	}
	return p.prepare(roleVerifier, backend, body, in.Catalog, in.Extras)
}

func (p *roleProtocol) prepareReviser(backend *core.Backend, in reviserInput) (preparedRole, error) {
	body := reviserRequest{
		Problem:   in.Problem,
		Context:   optionalText(in.Context),
		Criteria:  optionalText(in.Criteria),
		Candidate: in.Candidate,
		Feedback:  in.Feedback,
	}
	return p.prepare(roleReviser, backend, body, in.Catalog, in.Extras)
}

func (p *roleProtocol) prepare(role roleID, backend *core.Backend, body any, catalog string, extras []llms.MessageContent) (preparedRole, error) {
	mode, format, err := p.formatFor(role, backend)
	if err != nil {
		return preparedRole{}, err
	}
	human, err := encodeHuman(body)
	if err != nil {
		return preparedRole{}, fmt.Errorf("aletheia: encode %s request: %w", role, err)
	}
	history := assembleRoleHistory(p.systemPrompt(role, format.Instructions), human, catalog, extras)
	return preparedRole{
		History: history,
		Layout:  sessioncompact.NewMinimalLayout(len(history)),
		Format:  format,
		Mode:    mode,
	}, nil
}

func optionalText(text string) string {
	if strings.TrimSpace(text) == "" {
		return ""
	}
	return text
}

func encodeHuman(body any) (string, error) {
	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(body); err != nil {
		return "", err
	}
	return strings.TrimSuffix(buffer.String(), "\n"), nil
}

func assembleRoleHistory(systemPrompt, humanRequest, catalog string, extras []llms.MessageContent) []llms.MessageContent {
	return lightweight.BuildHistory(systemPrompt, humanRequest, roleExtras(catalog, extras))
}

func roleExtras(catalog string, extras []llms.MessageContent) []llms.MessageContent {
	hasCatalog := strings.TrimSpace(catalog) != ""
	if !hasCatalog && len(extras) == 0 {
		return nil
	}
	memory := make([]llms.MessageContent, 0, len(extras)+1)
	if hasCatalog {
		memory = append(memory, llms.TextParts(llms.ChatMessageTypeSystem, catalog))
	}
	for _, message := range extras {
		cloned := message
		cloned.Parts = slices.Clone(message.Parts)
		memory = append(memory, cloned)
	}
	return memory
}

func (p preparedRole) callOptions(base []llms.CallOption) []llms.CallOption {
	options := make([]llms.CallOption, 0, len(base)+1)
	options = append(options, base...)
	return append(options, p.Format.Option)
}
