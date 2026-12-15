package memory

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/usercontext"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/config"
)

// xmlTextEscaper neutralizes only characters significant in XML text content.
// Apostrophes and quotes stay literal: the model reads numeric entities such
// as &#39; verbatim, and the wrapper's source/scope attributes are static.
var xmlTextEscaper = strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;")

type userContextEngine interface {
	ReadUserContextFacts(context.Context, graphmemory.UserContextFactsInput) (graphmemory.UserContextFactsResult, error)
}

// UserContextReader prepares bounded, request-only participant context.
type UserContextReader struct {
	engine         userContextEngine
	cfg            config.GraphMemoryUserContextConfig
	timeout        time.Duration
	minCosineScore *float64
}

// UserContextResult carries the rendered addition and how many facts were
// selected from each pool.
type UserContextResult struct {
	XML           string
	NicknameFacts int
	MessageFacts  int
}

func NewUserContextReader(engine userContextEngine, cfg config.GraphMemoryUserContextConfig, minCosineScore *float64) (*UserContextReader, error) {
	if !cfg.Enabled {
		return &UserContextReader{cfg: cfg}, nil
	}
	timeout, err := time.ParseDuration(cfg.Timeout)
	if err != nil || timeout < config.GraphMemoryUserContextMinTimeout || cfg.TopN <= 0 || cfg.CandidateLimit < cfg.TopN || (cfg.UseMessageEmbedding && (cfg.MessageTopN <= 0 || cfg.CandidateLimit < cfg.MessageTopN)) || cfg.MaxContextBytes <= 0 || engine == nil {
		return nil, fmt.Errorf("invalid participant context configuration: require an engine, positive counts and budget, a timeout of at least %s, and a candidate limit covering each result count", config.GraphMemoryUserContextMinTimeout)
	}
	var floor *float64
	if minCosineScore != nil {
		value := *minCosineScore
		floor = &value
	}
	return &UserContextReader{engine: engine, cfg: cfg, timeout: timeout, minCosineScore: floor}, nil
}

// ReadUserContext returns XML without its separating newlines, but counts
// those two bytes in the budget, together with the number of facts selected
// from each pool. A semantic failure may return base XML and an error
// together; callers should retain that XML unless canceled.
func (r *UserContextReader) ReadUserContext(ctx context.Context, chatID int64, username, message string) (result UserContextResult, err error) {
	if !r.cfg.Enabled || chatID == 0 {
		return UserContextResult{}, nil
	}
	if _, usable := usercontext.NamePattern(username); !usable {
		return UserContextResult{}, nil
	}
	started := time.Now()
	defer func() {
		outcome := "success"
		if result.XML == "" {
			outcome = "no_results"
		}
		if err != nil {
			outcome = "error"
			if result.XML != "" {
				outcome = "partial"
			}
		}
		metrics.GraphMemoryOperationDuration.WithLabelValues("participant_recall", outcome).Observe(time.Since(started).Seconds())
	}()
	parentCtx := ctx
	ctx, cancel := context.WithTimeout(ctx, r.timeout)
	defer cancel()
	in := graphmemory.UserContextFactsInput{
		GroupID: strconv.FormatInt(chatID, 10), Username: username,
		EvaluatedAt: time.Now().UTC(), CandidateLimit: r.cfg.CandidateLimit,
		MinCosineScore: r.minCosineScore,
	}
	if r.cfg.UseMessageEmbedding && len(strings.Fields(message)) > 5 {
		in.Query = message
	}
	facts, err := r.engine.ReadUserContextFacts(ctx, in)
	if parentCtx.Err() != nil {
		return UserContextResult{}, parentCtx.Err()
	}
	return r.render(facts), err
}

func (r *UserContextReader) render(facts graphmemory.UserContextFactsResult) UserContextResult {
	const opening = "<graph_memory source=\"graph\" scope=\"current_chat\">\n"
	const closing = "</graph_memory>"
	used := len(opening) + len(closing) + len("\n\n")
	seen := make(map[string]struct{})
	var lines strings.Builder
	lists := [2][]models.EntityEdge{facts.NicknameFacts, facts.MessageFacts}
	limits := [2]int{r.cfg.TopN, r.cfg.MessageTopN}
	var counts [2]int
	// Select nickname facts first. Topical duplicates then consume no extra
	// slots, so additional results genuinely add to the standard context.
	for source, candidates := range lists {
		selected := 0
		for _, fact := range candidates {
			if selected >= limits[source] {
				break
			}
			if fact.UUID == "" {
				continue
			}
			if _, duplicate := seen[fact.UUID]; duplicate {
				continue
			}
			text := strings.Join(strings.Fields(fact.Fact), " ")
			if text == "" {
				continue
			}
			escaped := xmlTextEscaper.Replace(text)
			line := fmt.Sprintf("- %s\n", escaped)
			if !fact.CreatedAt.IsZero() {
				line = fmt.Sprintf("- [%s] %s\n", fact.CreatedAt.UTC().Format(time.DateOnly), escaped)
			}
			if used+len(line) > r.cfg.MaxContextBytes {
				continue
			}
			seen[fact.UUID] = struct{}{}
			used += len(line)
			lines.WriteString(line)
			selected++
		}
		counts[source] = selected
	}
	if lines.Len() == 0 {
		return UserContextResult{}
	}
	return UserContextResult{
		XML:           fmt.Sprintf("%s%s%s", opening, lines.String(), closing),
		NicknameFacts: counts[0],
		MessageFacts:  counts[1],
	}
}
