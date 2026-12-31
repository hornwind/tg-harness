package aletheia_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

type exampleToolCall struct {
	ID   string
	Name string
	Args string
}

type exampleReply struct {
	status    int
	content   string
	toolCalls []exampleToolCall
	usage     map[string]any
}

type exampleServer struct {
	server   *httptest.Server
	mu       sync.Mutex
	requests []string
	replies  []exampleReply
	served   int
}

func newExampleServer(replies ...exampleReply) *exampleServer {
	server := &exampleServer{replies: replies}
	server.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		server.mu.Lock()
		server.requests = append(server.requests, string(body))
		index := server.served
		if index >= len(server.replies) {
			index = len(server.replies) - 1
		}
		server.served++
		var reply exampleReply
		if len(server.replies) > 0 {
			reply = server.replies[index]
		}
		server.mu.Unlock()
		if len(server.replies) == 0 {
			http.Error(w, "no scripted reply", http.StatusInternalServerError)
			return
		}
		if reply.status != 0 && reply.status != http.StatusOK {
			w.WriteHeader(reply.status)
			_, _ = io.WriteString(w, `{"error":{"message":"scripted failure"}}`)
			return
		}
		encoded, err := exampleChatBody(reply)
		if err != nil {
			http.Error(w, "encode failed", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(encoded)
	}))
	return server
}

func exampleChatBody(reply exampleReply) ([]byte, error) {
	message := map[string]any{"role": "assistant", "content": reply.content}
	finishReason := "stop"
	if len(reply.toolCalls) > 0 {
		finishReason = "tool_calls"
		calls := make([]map[string]any, len(reply.toolCalls))
		for i, call := range reply.toolCalls {
			calls[i] = map[string]any{
				"id":   call.ID,
				"type": "function",
				"function": map[string]any{
					"name":      call.Name,
					"arguments": call.Args,
				},
			}
		}
		message["tool_calls"] = calls
	}
	body := map[string]any{
		"id":      "chatcmpl-aletheia-example",
		"object":  "chat.completion",
		"created": 1700000000,
		"model":   "example-model",
		"choices": []map[string]any{{
			"index":         0,
			"message":       message,
			"finish_reason": finishReason,
		}},
	}
	if reply.usage != nil {
		body["usage"] = reply.usage
	}
	return json.Marshal(body)
}

func exampleUsage(prompt, completion, total int) map[string]any {
	return map[string]any{
		"prompt_tokens":     prompt,
		"completion_tokens": completion,
		"total_tokens":      total,
	}
}

func exampleRoleContent(decision, content string) string {
	raw, err := json.Marshal(map[string]string{"decision": decision, "content": content})
	if err != nil {
		return ""
	}
	return string(raw)
}

func (e *exampleServer) Close() { e.server.Close() }

func (e *exampleServer) URL() string { return e.server.URL }

func (e *exampleServer) RequestCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.requests)
}

func exampleRegisterBackend(
	registry *core.BackendRegistry,
	name, serverURL string,
	purpose models.ModelPurpose,
	mutate func(*config.ModelConfig),
) (*core.Backend, error) {
	cfg := config.ModelConfig{
		Name:             name,
		URL:              serverURL,
		APIKey:           "example-key",
		Model:            "example-model",
		Purpose:          purpose,
		ContextLength:    20000,
		MaxTokens:        1000,
		Temperature:      0.3,
		TopP:             0.9,
		FrequencyPenalty: 0.2,
		PresencePenalty:  0.4,
		RequestTimeout:   "5s",
	}
	if mutate != nil {
		mutate(&cfg)
	}
	client, err := openai.New(
		openai.WithModel(cfg.Model),
		openai.WithBaseURL(cfg.URL),
		openai.WithToken(cfg.APIKey),
		openai.WithHTTPClient(&http.Client{Timeout: 5 * time.Second}),
	)
	if err != nil {
		return nil, err
	}
	if err := registry.RegisterBackend(name, cfg, true, purpose, client); err != nil {
		return nil, err
	}
	return registry.GetBackend(name)
}

func exampleDependencies(
	workingURL, summaryURL string,
	mutate func(*config.ModelConfig),
	workers int,
	compaction config.CompactionConfig,
) (aletheia.Dependencies, func(), error) {
	registry := &core.BackendRegistry{}
	working, err := exampleRegisterBackend(registry, "base", workingURL, models.ModelPurposeChat, mutate)
	if err != nil {
		return aletheia.Dependencies{}, nil, err
	}
	if summaryURL != "" {
		if _, err := exampleRegisterBackend(registry, "summary", summaryURL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
			cfg.ContextLength = 8000
		}); err != nil {
			return aletheia.Dependencies{}, nil, err
		}
	}
	pool := agentpool.New(
		agentpool.WithMaxWorkers(workers),
		agentpool.WithTaskTimeout(5*time.Second),
		agentpool.WithQueueSize(16),
	)
	deps := aletheia.Dependencies{
		Backend:    working,
		Registry:   registry,
		Pool:       pool,
		Compaction: compaction,
	}
	return deps, pool.StopAndWait, nil
}

func exampleCompactionPolicy(archiveDir string) config.CompactionConfig {
	return config.CompactionConfig{
		Enabled:           false,
		LeafEnabled:       false,
		TargetRatio:       0.5,
		TriggerRatio:      0.75,
		GenerationReserve: 200,
		ArchiveDir:        archiveDir,
	}
}

type exampleExecutor struct {
	mu           sync.Mutex
	allowed      map[string]bool
	allowedCalls int
	refusedCalls int
	result       func(llms.ToolCall) (any, error)
}

func (e *exampleExecutor) ProcessToolCall(_ context.Context, call llms.ToolCall) (any, error) {
	name := ""
	if call.FunctionCall != nil {
		name = call.FunctionCall.Name
	}
	e.mu.Lock()
	if !e.allowed[name] {
		e.refusedCalls++
		e.mu.Unlock()
		return nil, fmt.Errorf("tool %q is not permitted in this example; call only declared tools or continue without tools", name)
	}
	e.allowedCalls++
	e.mu.Unlock()
	if e.result != nil {
		return e.result(call)
	}
	return map[string]any{"status": "ok"}, nil
}

func (e *exampleExecutor) counts() (allowed, refused int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.allowedCalls, e.refusedCalls
}

// ExampleSolver_Solve demonstrates the minimal consumer flow with explicitly
// supplied dependencies and error-first result handling.
func ExampleSolver_Solve() {
	archiveDir, err := os.MkdirTemp("", "aletheia-example-*")
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer func() { _ = os.RemoveAll(archiveDir) }()

	server := newExampleServer(
		exampleReply{content: exampleRoleContent("propose", "The mean is 4."), usage: exampleUsage(12, 8, 20)},
		exampleReply{content: exampleRoleContent("approve", "Arithmetic checks out."), usage: exampleUsage(15, 6, 21)},
	)
	defer server.Close()
	deps, cleanup, err := exampleDependencies(server.URL(), "", nil, 2, exampleCompactionPolicy(archiveDir))
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer cleanup()
	solver, err := aletheia.New(deps)
	if err != nil {
		fmt.Println("new failed")
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	result, err := solver.Solve(ctx, aletheia.Request{
		Problem:  "Find the mean.",
		Context:  "Readings are 2, 4 and 6.",
		Criteria: "Give the exact value.",
	})
	if err != nil {
		fmt.Println("solve failed")
		return
	}
	fmt.Printf("status=%s steps=%d candidate=%s\n", result.Status, result.Steps, result.Candidate.Content)
	// Output: status=approved steps=2 candidate=The mean is 4.
}

// Example_solverVerifyReusedCandidate demonstrates reusing a candidate returned
// by Solve with the original problem, context and criteria.
func Example_solverVerifyReusedCandidate() {
	archiveDir, err := os.MkdirTemp("", "aletheia-example-*")
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer func() { _ = os.RemoveAll(archiveDir) }()

	server := newExampleServer(
		exampleReply{content: exampleRoleContent("propose", "The mean is 4.")},
		exampleReply{content: exampleRoleContent("approve", "First approval.")},
		exampleReply{content: exampleRoleContent("approve", "Rechecked approval.")},
	)
	defer server.Close()
	deps, cleanup, err := exampleDependencies(server.URL(), "", nil, 2, exampleCompactionPolicy(archiveDir))
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer cleanup()
	solver, err := aletheia.New(deps)
	if err != nil {
		fmt.Println("new failed")
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req := aletheia.Request{
		Problem:  "Find the mean.",
		Context:  "Readings are 2, 4 and 6.",
		Criteria: "Give the exact value.",
	}
	first, err := solver.Solve(ctx, req)
	if err != nil {
		fmt.Println("solve failed")
		return
	}
	req.Candidate = first.Candidate
	second, err := solver.Verify(ctx, req)
	if err != nil {
		fmt.Println("verify failed")
		return
	}
	fmt.Printf("first=%s second=%s verdict=%s\n", first.Status, second.Status, second.Verification.Verdict)
	// Output: first=approved second=approved verdict=approve
}

// Example_solverLimits demonstrates configured step limits and partial results.
// A per-call graph.WithMaxSteps overrides the compiled default for one call,
// while graph.WithUnlimitedSteps removes the step cap and relies on caller
// cancellation.
func Example_solverLimits() {
	archiveDir, err := os.MkdirTemp("", "aletheia-example-*")
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer func() { _ = os.RemoveAll(archiveDir) }()

	server := newExampleServer(
		exampleReply{content: exampleRoleContent("propose", "Candidate A")},
		exampleReply{content: exampleRoleContent("revise", "Show the arithmetic.")},
	)
	defer server.Close()
	deps, cleanup, err := exampleDependencies(server.URL(), "", nil, 2, exampleCompactionPolicy(archiveDir))
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer cleanup()
	solver, err := aletheia.New(deps, aletheia.WithGraphOptions(graph.WithDefaultMaxSteps(2)))
	if err != nil {
		fmt.Println("new failed")
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	result, err := solver.Solve(ctx, aletheia.Request{Problem: "Find the mean."})
	if err != nil {
		fmt.Println("solve failed")
		return
	}
	fmt.Printf("status=%s steps=%d candidate=%s verdict=%s\n",
		result.Status, result.Steps, result.Candidate.Content, result.Verification.Verdict)
	// Output: status=exhausted steps=2 candidate=Candidate A verdict=revise
}

type exampleEventGroup struct {
	label     string
	observers []string
}

type exampleEventLog struct {
	mu     sync.Mutex
	groups []exampleEventGroup
}

func (l *exampleEventLog) record(observer string) graph.Observer {
	return func(_ context.Context, event graph.Event) {
		label := fmt.Sprintf("%s node=%s next=%s label=%s", event.Kind, event.Node, event.Next, event.Label)
		l.mu.Lock()
		if n := len(l.groups); n > 0 && l.groups[n-1].label == label {
			l.groups[n-1].observers = append(l.groups[n-1].observers, observer)
		} else {
			l.groups = append(l.groups, exampleEventGroup{label: label, observers: []string{observer}})
		}
		l.mu.Unlock()
	}
}

func (l *exampleEventLog) lines() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	lines := make([]string, 0, len(l.groups))
	for _, group := range l.groups {
		lines = append(lines, fmt.Sprintf("%s observers=%s", group.label, strings.Join(group.observers, ",")))
	}
	return lines
}

// Example_solverObservers demonstrates compiled default observers, per-call
// observers and panic isolation. Compiled defaults run before per-call
// registrations, and a panicking registration is disabled for the remainder of
// its run and reported in Result.ObserverErrors without changing the status.
func Example_solverObservers() {
	archiveDir, err := os.MkdirTemp("", "aletheia-example-*")
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer func() { _ = os.RemoveAll(archiveDir) }()

	server := newExampleServer(
		exampleReply{content: exampleRoleContent("propose", "The mean is 4.")},
		exampleReply{content: exampleRoleContent("approve", "Checks out.")},
	)
	defer server.Close()
	deps, cleanup, err := exampleDependencies(server.URL(), "", nil, 2, exampleCompactionPolicy(archiveDir))
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer cleanup()
	events := &exampleEventLog{}
	solver, err := aletheia.New(deps,
		aletheia.WithGraphOptions(graph.WithDefaultObserver(events.record("default"))),
	)
	if err != nil {
		fmt.Println("new failed")
		return
	}
	panicking := func(context.Context, graph.Event) { panic("example observer failure") }
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	result, err := solver.Solve(ctx, aletheia.Request{Problem: "Find the mean."},
		graph.WithObserver(events.record("call")),
		graph.WithObserver(panicking),
	)
	if err != nil {
		fmt.Println("solve failed")
		return
	}
	for _, line := range events.lines() {
		fmt.Println(line)
	}
	fmt.Printf("observer_errors=%d\nstatus=%s\n", len(result.ObserverErrors), result.Status)
	// Output:
	// run_started node= next= label= observers=default,call
	// transition node=start next=generator label=start_generator observers=default,call
	// node_started node=generator next= label= observers=default,call
	// node_finished node=generator next= label= observers=default,call
	// transition node=generator next=verifier label=propose observers=default,call
	// node_started node=verifier next= label= observers=default,call
	// node_finished node=verifier next= label= observers=default,call
	// transition node=verifier next=end label=approve observers=default,call
	// run_finished node=verifier next= label= observers=default,call
	// observer_errors=1
	// status=approved
}

// Example_solverMandatoryCompaction demonstrates that working compaction is
// active even when the configuration flags used by other consumers are false.
func Example_solverMandatoryCompaction() {
	archiveDir, err := os.MkdirTemp("", "aletheia-example-*")
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer func() { _ = os.RemoveAll(archiveDir) }()

	policy := exampleCompactionPolicy(archiveDir)
	smallContext := func(cfg *config.ModelConfig) { cfg.ContextLength = 3000 }
	working := newExampleServer(
		exampleReply{
			toolCalls: []exampleToolCall{{ID: "example-call-1", Name: "probe", Args: `{"q":"large"}`}},
			usage:     exampleUsage(6, 4, 10),
		},
		exampleReply{
			toolCalls: []exampleToolCall{{ID: "example-call-2", Name: "probe", Args: `{"q":"small"}`}},
			usage:     exampleUsage(9, 6, 15),
		},
		exampleReply{content: exampleRoleContent("propose", "Compacted answer."), usage: exampleUsage(5, 3, 8)},
		exampleReply{content: exampleRoleContent("approve", "Checks out."), usage: exampleUsage(10, 5, 15)},
	)
	defer working.Close()
	summaries := newExampleServer(
		exampleReply{content: "Summary of removed tool output.", usage: exampleUsage(3, 4, 7)},
	)
	defer summaries.Close()
	deps, cleanup, err := exampleDependencies(working.URL(), summaries.URL(), smallContext, 1, policy)
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer cleanup()
	executor := &exampleExecutor{
		allowed: map[string]bool{"probe": true},
		result: func(call llms.ToolCall) (any, error) {
			if call.ID == "example-call-1" {
				return []byte(fmt.Sprintf("%s%s", "LARGE-TOOL-OUTPUT-MARKER", strings.Repeat("x", 8000))), nil
			}
			return []byte("small-tool-output"), nil
		},
	}
	solver, err := aletheia.New(deps, aletheia.WithGeneratorTools(aletheia.Toolset{
		Tools: []llms.Tool{{
			Type: "function",
			Function: &llms.FunctionDefinition{
				Name:        "probe",
				Description: "Return a large payload.",
				Parameters:  map[string]any{"type": "object"},
			},
		}},
		Executor: executor,
	}))
	if err != nil {
		fmt.Println("new failed")
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	result, err := solver.Solve(ctx, aletheia.Request{Problem: "Apply mandatory compaction."})
	if err != nil {
		fmt.Println("solve failed")
		return
	}
	archives, err := os.ReadDir(archiveDir)
	if err != nil {
		fmt.Println("archive check failed")
		return
	}
	fmt.Printf("enabled=%t leaf_enabled=%t summary_requested=%t archives_written=%t status=%s\n",
		policy.Enabled, policy.LeafEnabled, summaries.RequestCount() > 0, len(archives) > 0, result.Status)
	// Output: enabled=false leaf_enabled=false summary_requested=true archives_written=true status=approved
}

// Example_solverExplicitTools demonstrates explicit tool declarations and an
// executor that refuses an undeclared call while letting the role continue.
func Example_solverExplicitTools() {
	archiveDir, err := os.MkdirTemp("", "aletheia-example-*")
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer func() { _ = os.RemoveAll(archiveDir) }()

	server := newExampleServer(
		exampleReply{
			toolCalls: []exampleToolCall{{ID: "lookup-1", Name: "lookup", Args: `{"key":"alpha"}`}},
			usage:     exampleUsage(10, 5, 15),
		},
		exampleReply{
			toolCalls: []exampleToolCall{{ID: "refused-1", Name: "write_file", Args: `{"path":"x"}`}},
			usage:     exampleUsage(11, 5, 16),
		},
		exampleReply{content: exampleRoleContent("propose", "Lookup succeeded."), usage: exampleUsage(12, 6, 18)},
		exampleReply{content: exampleRoleContent("approve", "Verified."), usage: exampleUsage(13, 5, 18)},
	)
	defer server.Close()
	deps, cleanup, err := exampleDependencies(server.URL(), "", nil, 2, exampleCompactionPolicy(archiveDir))
	if err != nil {
		fmt.Println("setup failed")
		return
	}
	defer cleanup()
	executor := &exampleExecutor{
		allowed: map[string]bool{"lookup": true},
		result: func(call llms.ToolCall) (any, error) {
			return map[string]any{"found": true, "key": "alpha", "call": call.ID}, nil
		},
	}
	solver, err := aletheia.New(deps, aletheia.WithGeneratorTools(aletheia.Toolset{
		Tools: []llms.Tool{{
			Type: "function",
			Function: &llms.FunctionDefinition{
				Name:        "lookup",
				Description: "Look up a stored value.",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"key": map[string]any{"type": "string"},
					},
					"required": []string{"key"},
				},
			},
		}},
		Executor: executor,
	}))
	if err != nil {
		fmt.Println("new failed")
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	result, err := solver.Solve(ctx, aletheia.Request{Problem: "Look up alpha."})
	if err != nil {
		fmt.Println("solve failed")
		return
	}
	allowed, refused := executor.counts()
	fmt.Printf("allowed=%d refused=%d status=%s\n", allowed, refused, result.Status)
	// Output: allowed=1 refused=1 status=approved
}
