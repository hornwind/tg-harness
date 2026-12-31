// Package agent provides a stateless AI agent with recursive tool calling capability.
//
// The agent extracts the proven tool-calling pattern from msghandler into a reusable,
// testable component. It handles the complete tool loop: generating responses,
// executing tools, appending results to history, and recursing until done.
//
// # Key Features
//
//   - Stateless: No internal conversation storage, history passed by pointer
//   - Recursive tool calling: Handles multi-step tool interactions
//   - ReasoningContent preservation: DeepSeek-style reasoning preserved correctly
//   - Configurable iterations: Prevent infinite loops with max iteration limit
//   - Optional logging: Plug in a *logging.Logger instance
//
// # Basic Usage
//
//	agent := agent.New(llm, executor, agent.WithMaxIterations(25))
//
//	history := agent.BuildHistory("You are helpful.", "What is 2+2?", nil)
//
//	resp, err := agent.Execute(ctx, &history, tools)
//	if err != nil {
//	    // Handle error
//	}
//	fmt.Println(resp.Choices[0].Content)
//
// # With Memory
//
//	// Previous conversation from storage
//	memory := []llms.MessageContent{
//	    llms.TextParts(llms.ChatMessageTypeHuman, "Hello"),
//	    llms.TextParts(llms.ChatMessageTypeAI, "Hi there!"),
//	}
//
//	history := agent.BuildHistory("You are helpful.", "Continue our chat", memory)
//
// # With Structured User Content
//
//	userParts := []llms.ContentPart{
//	    llms.TextContent("What's in this image?"),
//	    llms.BinaryContent{Data: imageData, MIMEType: "image/png"},
//	}
//	history := agent.BuildHistoryWithParts("You are helpful.", userParts, nil)
//
// # Tool Calling Flow
//
//  1. Agent calls LLM with current history and tools
//  2. If response has tool calls:
//     - Append assistant message to history
//     - Execute each tool, append results to history
//     - Recurse with updated history
//  3. If no tool calls, return final response
//
// # History Mutation
//
// History is passed by pointer and mutated in-place. Tool call results are appended
// automatically. This allows callers to maintain conversation state:
//
//	history := agent.BuildHistory(system, user, nil)
//	resp1, _ := agent.Execute(ctx, &history, tools)
//	// history now contains tool call results
//	history = append(history, llms.TextParts(llms.ChatMessageTypeHuman, "Follow-up"))
//	resp2, _ := agent.Execute(ctx, &history, tools)
//
// # ReasoningContent
//
// DeepSeek models return ReasoningContent alongside regular content. This package
// preserves it as a separate field on MessageContent, NOT in Parts:
//
//	assistantMsg.ReasoningContent = resp.Choices[0].ReasoningContent
//
// # Error Handling
//
// Tool execution errors are appended as tool responses and the loop continues.
// This allows the LLM to recover from tool errors. The loop only stops on:
//   - ErrMaxIterationsExceeded: Too many recursive calls
//   - ErrNoContent: Empty LLM response
//   - LLM API errors
//   - Context cancellation
//
// # Execution Usage
//
// WithUsageCollector(collector *UsageCollector) enables optional per-execution
// collection. An omitted or nil collector disables collection: existing agents
// keep existing behavior and pay no allocation, parsing or locking cost for
// usage when disabled. External consumers commonly import this package under
// the alias lightweight; the examples here use the package name agent.
//
// A fresh zero-value *UsageCollector belongs to exactly one execution. An agent
// configured with a collector is bound to that collector. Reuse an immutable
// solver with a new agent, fresh session and fresh collector for each role
// invocation.
//
// Never share a collector across independent executions, even sequentially. A
// lock prevents data races but cannot separate overlapping executions. Never
// copy a live collector, reset it implicitly or expose a mutable pointer to its
// counters.
//
// TokenUsage holds PromptTokens, CompletionTokens and TotalTokens.
// ExecutionUsage exposes Compacted for completed segments and Current for the
// active segment. Observe(info map[string]any) consumes provider usage from the
// first choice's generation info; it never closes a segment. Snapshot returns
// a detached ExecutionUsage copy and may be called concurrently, including
// while cancellation unwinds.
//
// Collection is best effort. Collection failures never trigger model retries,
// change answers or turn a successful execution into an error. New sums
// produced by the collector saturate at math.MaxInt64 to avoid signed
// wraparound from absurd provider metadata.
//
// # Segment Model and Accumulation
//
// One execution is one run of a concrete lightweight agent, including its
// initial generation and every continuation after tools. Aletheia treats
// tool-free validation corrections as continuations of the same role
// invocation for usage purposes. A new role invocation, even a restart of the
// same role, is a new execution with its own collector and compaction session.
//
// A segment starts at execution start or immediately after a committed
// replacement of working history by adaptive session compaction. Only a
// successful committed replacement closes a segment; an attempted rewrite
// alone does not. Within a segment, keep the last usable provider observation.
// Each request already includes the prompt history submitted for that request,
// so summing successive requests would count the growing prefix repeatedly.
//
// Add observations across segment boundaries and across independent role
// invocations. Count any retained prefix again in the new segment. Do not
// estimate or subtract overlap.
//
// The resulting number approximates context processed. It cannot be used to
// calculate billing, unique token counts, provider workload, maximum context
// occupancy or the sum of all generated completions. A completion count
// describes the final observed response of a segment.
//
// Observe parses exactly PromptTokens, CompletionTokens and TotalTokens using
// the existing positive-integer parser (contextstatus.ParseTokens). It ignores
// cost, reasoning, audio, cached-token breakdowns and unrelated fields. Never
// add breakdowns on top of totals, infer a missing total, backfill with
// estimator forecasts or change parser semantics.
//
// Partial reporting constructs one fresh triple from the response, leaving
// unavailable fields zero. If any field is valid, the entire Current triple is
// replaced. If all fields are unavailable (including nil, empty or all-zero
// maps), Current is unchanged. Never use a previous segment to fill the next.
// On a committed boundary, Current is added to Compacted component by
// component using saturating addition and Current is cleared under the same
// lock.
//
// Summary calls are independent of working segments. SummaryUsage retains
// cumulative usage across summary calls and must remain in distinct result
// fields. Do not merge summary usage into ExecutionUsage or working totals.
//
// # Worked Example
//
// All triples are (PromptTokens, CompletionTokens, TotalTokens). The first
// three working calls cumulatively submit a longer history.
//
//	Event                                          Compacted           Current             Cumulative summary usage
//	Initial response requests tools                (0,0,0)             (10000,1000,11000)  (0,0,0)
//	Continuation requests tools                    (0,0,0)             (12000,1000,13000)  (0,0,0)
//	Ineffective rewrite used one summary call      (0,0,0)             (12000,1000,13000)  (600,100,700)
//	Third response requests tools                  (0,0,0)             (14000,1000,15000)  (600,100,700)
//	Successful commit, before next model response  (14000,1000,15000)  (0,0,0)             (1500,300,1800)
//	New response fails structured validation       (14000,1000,15000)  (7200,400,7600)     (1500,300,1800)
//	First correction reports no usage              (14000,1000,15000)  (7200,400,7600)     (1500,300,1800)
//	Second correction succeeds                     (14000,1000,15000)  (7800,500,8300)     (1500,300,1800)
//
// The example adds (21800,1500,23300) to the role and (1500,300,1800) to
// compaction. If the first call after commit fails before any valid response,
// the role keeps (14000,1000,15000). No call count, completeness flag,
// estimation or new provider request is needed to produce the result.
//
// # Ownership and Concurrency
//
// A collector belongs to one execution: create a fresh zero-value collector,
// bind it to the agent with WithUsageCollector, and keep it for that
// execution's lifetime. An immutable solver may be reused with a new agent,
// compaction session and collector for each role invocation. Never share a
// collector across independent executions, even sequentially; a lock prevents
// data races but cannot separate overlapping executions. Never copy a live
// collector, reset it implicitly or expose a mutable pointer to its counters.
//
// One execution owner serializes observations and segment transitions.
// Snapshot may run concurrently, including while cancellation unwinds. A single
// mutex protecting the pair of triples is sufficient: a read sees either the
// whole state before an update or the whole state afterwards. Values are
// returned by copy, and the collector retains no provider map, choices, history
// or text.
//
// Session's CompactionCount and SummaryUsage methods are safe to read
// concurrently during worker execution. The session still has one lifecycle
// writer. Reading a getter never finalizes, logs, clears or increments
// anything. Other Session methods remain single-goroutine and must not be
// treated as generally concurrent.
//
// The collector snapshot and the session getters are independent reads; there
// is no joint transaction, so separate reads can observe different instants.
// Session summary and count updates use the same synchronization as their
// readers. Logging, rewriting, model calls, compactor calls, provider parsing
// and waits stay outside the lock, and no second source of truth is
// introduced.
//
// Session.WorkingStart and ToolRoundBinder remain delegation-owned history
// boundaries. WorkingStart can stay constant across successful rewrites and
// never replaces the committed-compaction count.
//
// # Consumer Handoff Contract
//
// This section is an integration contract for a later Aletheia solver change.
// It is not implemented here: this package does not implement the solver, bot
// integration or pool routing.
//
// The role owner creates a collector and passes agent.WithUsageCollector(collector)
// to the role agent alongside its existing options. Use the real
// *sessioncompact.Session from the application session. If a wrapper is
// introduced, it must forward both preflight variants (BeforeRequest and
// BeforeRequestWithSingleGeneration), ObserveResponse, FinalizeExecution and
// CompactionCount.
//
// Submit the role agent once through the pool:
//
//	collector := &agent.UsageCollector{}
//	// Pass agent.WithUsageCollector(collector) when constructing the role agent.
//	// Submit that agent once through the pool.
//
// For each successful tool-free correction from RunSingleGeneration only, after
// the ordinary first-choice checks and before decoding role output, call:
//
//	collector.Observe(resp.Choices[0].GenerationInfo)
//
// Run once on every exit from the invocation, including operational errors:
//
//	working := collector.Snapshot()
//	summary := session.SummaryUsage() // Only when a session was constructed.
//
// Add working.Compacted and working.Current to the correct role's existing
// totals. Add the numeric summary fields once to the separate Compaction
// total. Do not add a standalone observation for the original agent's returned
// final response.
//
// Corrections run without tools, without a new compaction session and without
// additional graph steps. Their valid observations replace only the current
// segment even if validation fails again. A new invocation adds its totals to
// earlier invocations of the same role across restarts.
//
// Accumulate usage once on every return path, including output exhaustion,
// step exhaustion, cancellation and errors from nodes whose tentative graph
// state is discarded. Keep a run-owned accumulator outside graph state that can
// be rejected. Snapshot only numeric values on cancellation.
//
// A worker can still be active after SubmitSync returns the caller context
// error. Never read its live history, wait past the deadline for final totals,
// or allow a late response to mutate an already returned result. A canceled
// snapshot can underreport. Separate concurrent snapshot reads can see
// different instants. No live reporting or reconciliation protocol is
// required.
//
// Session.WorkingStart and ToolRoundBinder are delegation-owned history
// boundaries; WorkingStart can stay constant across successful rewrites and
// must never replace the commit count. Keep the two changes independently
// compilable.
package agent
