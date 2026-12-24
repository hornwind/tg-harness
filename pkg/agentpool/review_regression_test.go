package agentpool

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

func TestReviewCallerDeadlineVisible(t *testing.T) {
	caller, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	child, stop := singleGenerationContext(t.Context(), caller, 0)
	defer stop()
	want, _ := caller.Deadline()
	got, ok := child.Deadline()
	if !ok || !got.Equal(want) {
		t.Fatalf("deadline = %v, %v, want %v", got, ok, want)
	}
}

func TestReviewGenerationInputsDetached(t *testing.T) {
	data := []byte("abc")
	call := &llms.FunctionCall{Name: "original"}
	input := []llms.MessageContent{{Parts: []llms.ContentPart{llms.BinaryContent{Data: data}, llms.ToolCall{FunctionCall: call}}}}
	cloned := cloneSingleGenerationMessages(input)
	data[0] = 'z'
	call.Name = "changed"
	if string(cloned[0].Parts[0].(llms.BinaryContent).Data) != "abc" || cloned[0].Parts[1].(llms.ToolCall).FunctionCall.Name != "original" {
		t.Fatal("mutable generation inputs remain shared")
	}
}

type reviewAgent func(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error)

func (f reviewAgent) Execute(ctx context.Context, h *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	return f(ctx, h, opts...)
}

func TestReviewGroupRejectionDrains(t *testing.T) {
	p := New(WithMaxWorkers(1), WithQueueSize(1), WithNonBlocking(true))
	release := make(chan struct{})
	started := make(chan struct{})
	h := []llms.MessageContent{}
	task := func(start bool) *AgentTask {
		return &AgentTask{History: &h, Agent: reviewAgent(func(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
			if start {
				close(started)
			}
			<-release
			return &llms.ContentResponse{}, nil
		})}
	}
	if err := p.Submit(t.Context(), task(true)); err != nil {
		t.Fatal(err)
	}
	<-started
	if err := p.Submit(t.Context(), task(false)); err != nil {
		t.Fatal(err)
	}
	err := p.SubmitGroup(t.Context(), []*AgentTask{task(false)})
	close(release)
	if err == nil {
		t.Error("group unexpectedly accepted saturated work")
	}
	if !p.StopAndWaitTimeout(time.Second) {
		t.Fatal("rejected group prevented drain")
	}
}

func TestReviewExecutionPanicCompletesOnce(t *testing.T) {
	p := New(WithMaxWorkers(1))
	defer p.StopAndWait()
	h := []llms.MessageContent{}
	completed := 0
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	result, err := p.SubmitSync(ctx, &AgentTask{History: &h, Agent: reviewAgent(func(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
		panic("private contents")
	}), OnComplete: func(*AgentResult) { completed++ }})
	if err == nil || result == nil || result.Error == nil || completed != 1 {
		t.Fatalf("result %v error %v callbacks %d", result, err, completed)
	}
	if err.Error() == "private contents" {
		t.Fatal("panic payload exposed")
	}
}

type reviewBlockingModel struct{ entered, release chan struct{} }

func (m reviewBlockingModel) GenerateContent(context.Context, []llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
	close(m.entered)
	<-m.release
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "done"}}}, nil
}
func (reviewBlockingModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", nil
}

func TestReviewInlineAliasesShareAdmissionAndDrain(t *testing.T) {
	p := New(WithMaxWorkers(1))
	handle := newInlineSingleGeneration(p, t.Context())
	alias := *handle
	model := reviewBlockingModel{make(chan struct{}), make(chan struct{})}
	done := make(chan struct{})
	go func() { defer close(done); _, _ = handle.Generate(t.Context(), SingleGenerationRequest{Model: model}) }()
	<-model.entered
	if _, err := alias.Generate(t.Context(), SingleGenerationRequest{Model: model}); err != ErrInlineInProgress {
		t.Errorf("alias admission error = %v", err)
	}
	revoked := make(chan struct{})
	go func() { handle.revoke(); close(revoked) }()
	select {
	case <-revoked:
		t.Error("revocation returned before active generation")
	case <-time.After(20 * time.Millisecond):
	}
	close(model.release)
	<-done
	<-revoked
	if _, err := alias.Generate(t.Context(), SingleGenerationRequest{Model: model}); err != ErrInlineUnavailable {
		t.Errorf("revoked alias error = %v", err)
	}
	p.StopAndWait()
}

type reviewDetachedCompactor struct {
	model     reviewBlockingModel
	childDone chan struct{}
}

func (*reviewDetachedCompactor) BeforeRequest(context.Context, *[]llms.MessageContent) error {
	return nil
}
func (*reviewDetachedCompactor) ObserveResponse(context.Context, lightweight.ResponseObservation) error {
	return nil
}
func (c *reviewDetachedCompactor) BeforeRequestWithSingleGeneration(ctx context.Context, _ *[]llms.MessageContent, op lightweight.SingleGenerationOperation) error {
	go func() { defer close(c.childDone); _, _ = op.Generate(ctx, SingleGenerationRequest{Model: c.model}) }()
	<-c.model.entered
	return nil
}
func TestReviewHookCannotOutlivePoolDrain(t *testing.T) {
	p := New(WithMaxWorkers(1))
	model := reviewBlockingModel{make(chan struct{}), make(chan struct{})}
	compactor := &reviewDetachedCompactor{model: model, childDone: make(chan struct{})}
	history := []llms.MessageContent{}
	completed := make(chan struct{})
	task := &AgentTask{History: &history, Agent: lightweight.New(reviewParentModel{}, nil, lightweight.WithSessionCompactor(compactor)), OnComplete: func(*AgentResult) { close(completed) }}
	if err := p.Submit(t.Context(), task); err != nil {
		t.Fatal(err)
	}
	<-model.entered
	if p.StopAndWaitTimeout(20 * time.Millisecond) {
		t.Error("pool drained while child active")
	}
	select {
	case <-completed:
		t.Error("callback ran while child active")
	default:
	}
	close(model.release)
	<-compactor.childDone
	if !p.StopAndWaitTimeout(time.Second) {
		t.Fatal("pool failed to drain after child returned")
	}
}

type reviewParentModel struct{}

func (reviewParentModel) GenerateContent(context.Context, []llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "parent"}}}, nil
}
func (reviewParentModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "parent", nil
}

type reviewDelayedDeadline struct {
	context.Context
	deadline time.Time
}

func (c reviewDelayedDeadline) Deadline() (time.Time, bool) { return c.deadline, true }
func TestReviewExpiredAncestorDeadlineIsTerminal(t *testing.T) {
	p := New(WithMaxWorkers(1))
	defer p.StopAndWait()
	ancestor := reviewDelayedDeadline{Context: t.Context(), deadline: time.Now().Add(-time.Second)}
	handle := newInlineSingleGeneration(p, t.Context())
	defer handle.revoke()
	_, err := handle.Generate(ancestor, SingleGenerationRequest{Model: reviewParentModel{}})
	if !errors.Is(err, context.DeadlineExceeded) || !errors.Is(err, lightweight.ErrContextCancelled) {
		t.Fatalf("deadline classification = %v", err)
	}
}

func TestReviewPointerPayloadsDetached(t *testing.T) {
	binary := &llms.BinaryContent{Data: []byte("abc")}
	call := &llms.ToolCall{FunctionCall: &llms.FunctionCall{Name: "original"}}
	cached := &llms.CachedContent{ContentPart: binary}
	thinking := &llms.ThinkingContent{Thinking: "before"}
	redacted := &llms.RedactedThinkingContent{Data: "before"}
	cloned := cloneSingleGenerationMessages([]llms.MessageContent{{Parts: []llms.ContentPart{binary, call, cached, thinking, redacted}}})
	thinking.Thinking = "after"
	redacted.Data = "after"
	if cloned[0].Parts[3].(*llms.ThinkingContent).Thinking != "before" || cloned[0].Parts[4].(*llms.RedactedThinkingContent).Data != "before" {
		t.Fatal("pointer reasoning payloads remain shared")
	}
	binary.Data[0] = 'z'
	call.FunctionCall.Name = "changed"
	if string(cloned[0].Parts[0].(*llms.BinaryContent).Data) != "abc" || cloned[0].Parts[1].(*llms.ToolCall).FunctionCall.Name != "original" || string(cloned[0].Parts[2].(*llms.CachedContent).ContentPart.(*llms.BinaryContent).Data) != "abc" {
		t.Fatal("pointer payloads remain shared")
	}
}

func TestReviewGroupFailureSkipsPendingSibling(t *testing.T) {
	p := New(WithMaxWorkers(1))
	defer p.StopAndWait()
	release := make(chan struct{})
	firstStarted := make(chan struct{})
	history := []llms.MessageContent{}
	called := false
	first := &AgentTask{History: &history, Agent: reviewAgent(func(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
		close(firstStarted)
		<-release
		return nil, errors.New("failed")
	})}
	second := &AgentTask{History: &history, Agent: reviewAgent(func(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
		called = true
		return &llms.ContentResponse{}, nil
	})}
	done := make(chan error, 1)
	go func() { done <- p.SubmitGroup(t.Context(), []*AgentTask{first, second}) }()
	<-firstStarted
	close(release)
	if err := <-done; err == nil {
		t.Fatal("group failure lost")
	}
	if called {
		t.Fatal("pending sibling executed after group failure")
	}
}

type reviewAdmissionContext struct {
	context.Context
	once             sync.Once
	entered, release chan struct{}
}

func (c *reviewAdmissionContext) gate()                 { c.once.Do(func() { close(c.entered); <-c.release }) }
func (c *reviewAdmissionContext) Err() error            { c.gate(); return nil }
func (c *reviewAdmissionContext) Done() <-chan struct{} { c.gate(); return nil }
func TestReviewStopSerializesAdmission(t *testing.T) {
	for _, group := range []bool{false, true} {
		t.Run(fmt.Sprint(group), func(t *testing.T) {
			p := New(WithMaxWorkers(1))
			ctx := &reviewAdmissionContext{Context: t.Context(), entered: make(chan struct{}), release: make(chan struct{})}
			history := []llms.MessageContent{}
			task := &AgentTask{History: &history, Agent: reviewAgent(func(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
				t.Error("task executed after drain")
				return &llms.ContentResponse{}, nil
			})}
			done := make(chan error, 1)
			go func() {
				if group {
					done <- p.SubmitGroup(ctx, []*AgentTask{task})
				} else {
					done <- p.Submit(ctx, task)
				}
			}()
			<-ctx.entered
			p.StopAndWait()
			close(ctx.release)
			if err := <-done; !errors.Is(err, ErrPoolStopped) {
				t.Fatalf("submission after stop = %v", err)
			}
		})
	}
}
