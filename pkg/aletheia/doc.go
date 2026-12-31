// Package aletheia implements a reusable, synchronous solver that generates,
// independently verifies and revises candidate answers under a graph-enforced
// step budget.
//
// A Solver is a stateless library object for repeated, independent evaluation
// and improvement of solutions. It runs on the caller's goroutine and never
// starts background work. The caller owns configuration loading, backend
// selection, permissions, chat and repository access, scheduling, admission,
// cancellation, delivery and shutdown. The solver owns only the frozen role
// configuration, role prompts, output schemas, graph topology, per-run state,
// validation and correction, result and error mapping, and aggregate usage.
// There is no global solver, no Start, Stop or Close method, and no lifecycle
// to manage apart from keeping the supplied dependencies alive.
//
// # Ownership and supplied dependencies
//
// Every run requires an explicitly supplied Dependencies value. A Solver never
// falls back to process-wide configuration, registries or worker pools, and
// the constructor never queries provider health or performs I/O. The caller
// resolves configured backend names, purposes and fallbacks before calling
// New:
//
//	deps := aletheia.Dependencies{
//		Backend:    backend,
//		Registry:   registry,
//		Pool:       pool,
//		Compaction: compactionConfig,
//	}
//	solver, err := aletheia.New(deps)
//
// Backend is the base backend used by a role that has no override. Registry
// supplies summarization routing for working compaction, and Pool executes
// every working role call and correction. Compaction carries the archive
// directory and ratio policy; its Enabled and LeafEnabled switches gate other
// consumers only and do not disable solver compaction. WithGeneratorBackend,
// WithVerifierBackend and WithReviserBackend override the base backend per
// role; an explicitly supplied nil override is rejected. The constructor
// validates static limits for each effective role with the session compaction
// policy and rejects malformed options, negative validation retries and
// malformed toolsets before any run traffic. It does not validate network
// reachability or client health. The caller keeps shared dependencies and
// executors concurrency-safe for the lifetime of active operations.
//
// # Solving, verifying and reusing a candidate
//
// Solve starts at the generator when Request.Candidate is nil and accepts a
// complete proposal before sending it to the independent verifier. When a
// candidate is supplied, Solve starts at the verifier and may replace the
// candidate through revision or restart. Verify requires a candidate and
// executes exactly one verifier node, including its tool rounds and response
// correction, then stops. Always inspect the returned error first and only
// then inspect Result.Status, Result.Candidate and Result.Verification:
//
//	result, err := solver.Solve(ctx, aletheia.Request{
//		Problem:  "Find the mean.",
//		Context:  "Readings are 2, 4 and 6.",
//		Criteria: "Give the exact value.",
//	})
//	if err != nil {
//		// Handle the technical failure; status is empty.
//	}
//	// Only Status == aletheia.Approved is success. A non-nil Candidate is
//	// not approval by itself.
//
// On error returns, Status is empty and Candidate and Verification reflect the
// last state accepted by the graph. To verify an already returned candidate
// again, carry the original problem, context and criteria explicitly and pass
// the candidate:
//
//	recheck, err := solver.Verify(ctx, aletheia.Request{
//		Problem:   problem,
//		Context:   contextText,
//		Criteria:  criteria,
//		Candidate: first.Candidate,
//	})
//
// A supplied blank candidate is invalid on either path. A nil Solve candidate
// generates from scratch. Publication or withholding belongs to the caller:
// the solver never publishes anything and never treats an unapproved draft as
// verified.
//
// # Statuses and verdicts
//
// Approved is the only success status. Rejected means a verification-only run
// ended on a revise or restart verdict; Verification.Verdict preserves the
// distinct verdict. Unsolved carries the generator's explanation. Inconclusive
// reports that the verifier could not reach a reliable judgment. Exhausted
// means the step budget ended the run; it is returned with a nil error and
// carries the last accepted candidate, verification and explanation. The empty
// status is reserved for error returns. There is no score, threshold or
// attempt count; decisions are discrete and explicit.
//
// # Limits
//
// The graph defaults to 100 steps. WithGraphOptions accepts graph compile
// options such as graph.WithDefaultMaxSteps(n); per-call options
// graph.WithMaxSteps(n) and graph.WithUnlimitedSteps override the default for
// that call. Each invoked node counts once, including a node that fails.
// Validation corrections, tool calls and summarization work never add graph
// steps. Unlimited execution relies on caller cancellation. Approval on the
// last allowed step stands; a run that cannot start the next role after a
// proposal returns Exhausted with that proposal and no verification. A node
// that itself returns the step-limit sentinel remains a technical error rather
// than exhaustion.
//
// # Observers
//
// Observers registered through WithGraphOptions with graph.WithDefaultObserver
// run before per-call graph.WithObserver registrations. Callbacks are
// synchronous and receive graph metadata and the live context, including raw
// graph failure details before the solver maps the run error. A panicking
// registration is disabled for the remainder of that run and reported in
// Result.ObserverErrors with its registration index and event kind; it never
// changes the domain status or affects other registrations or runs. A callback
// may request cancellation and that cancellation is respected. Event labels
// and metadata contain only static graph information and never carry prompts,
// candidate text, tool payloads, archives or private reasoning. Treat observer
// errors as sensitive diagnostics.
//
// # Mandatory compaction and archives
//
// Working role calls are always compacted through fresh session compaction
// state; there is no solver switch to disable it and no fallback to
// uncompacted execution. Each role invocation creates a fresh history,
// context-estimator calibration, archive identity combining the role name and
// a fresh UUID, and a protected minimal prefix covering all initial messages.
// Compaction policy values come from Dependencies.Compaction, including its
// archive directory. Archives and file access depend on tools the caller
// explicitly grants; the caller owns archive permissions, retention and
// deletion. Summary generation usage is recorded separately from working role
// usage. Session initialization, storage, prediction budget and repeated
// rewrite failures remain errors and never turn into a different verdict.
//
// # Explicit tools and delegation
//
// A role with no Toolset has no tools and receives no tool declarations. A
// declared Toolset keeps the caller's declaration order and optional catalog;
// a catalog requires a declared discovery tool. The caller-supplied Executor
// is the security boundary: it must enforce direct tool-name restrictions and
// the effective target of deferred or indirect calls for every model request,
// including fabricated or adversarial names. The solver adds no universal
// guard and infers nothing from global registries. When Toolset.Executor also
// implements lightweight.ToolRoundBinder, the solver passes it through
// unchanged so the executor can bind each tool-call round to the submitted
// history prefix and working boundary. For delegation, the application
// constructs delegatetask.NewExecutionExecutor with a parent describing that
// exact role's declarations, backend, sampling, reasoning replay and catalog,
// together with a restricted executor, and supplies the result unchanged.
// Children begin isolated and may fork from the calling role's submitted
// prefix. Depth, authority and chat identity travel through scoped context
// values. The solver never imports the delegation package and grants no
// automatic memory, Telegram or filesystem access. Revision and restart may
// repeat external effects, and cancellation cannot roll back an admitted
// operation; callers must grant only reviewed capabilities.
//
// # Usage
//
// Usage.Reviser, Usage.Generator and Usage.Verifier hold per-role token totals
// summed from segment snapshots across invocations of that role in one run,
// including failed roles and corrections. Compaction is a separate summary
// total. Usage is an approximate context-volume measure, not a billing
// invoice. A late worker whose caller has already canceled may still finish,
// but it cannot mutate an already returned Result, including its Usage
// snapshot. Compacted and Current describe the agent's closed segments and
// open segment before the solver adds them to the public role totals.
//
// # Concurrency and reuse
//
// The same Solver is safe for simultaneous Solve and Verify calls. Role
// configuration, prompts, schemas and graph topology are immutable after New;
// requests, run options, observer failures, counters, tool round bindings,
// histories, sessions, collectors and usage are run-local. Shared backends,
// registries, pools, executors and observers remain caller-owned and must be
// concurrency-safe. The solver never caches a request, transcript, tool
// result or candidate, and each role invocation gets a unique archive
// identity.
//
// # Failure policy
//
// Cancellation, timeouts, provider and transport errors, response format
// rejection, pool admission or pool failures, archive errors and exhausted
// correction attempts return a non-nil wrapped error that preserves errors.Is
// and errors.As. The result keeps an empty status, the last accepted candidate
// and verification, and the best available usage and observer errors. Provider
// format rejection never falls back to another mode, model or provider, a
// failed step never converts into a verifier verdict, and approval is never
// forced. Errors carry safe context rather than raw provider payloads or
// private reasoning. Tests require no live provider; the package ships
// independently of the application adapter.
//
// # Package boundary
//
// The solver is a reusable library under pkg/aletheia. Application wiring such
// as configuration migration, adapter registration, delivery queues and
// shutdown ownership stays outside the package. The package does not import
// Telegram, queue pools, request state, main chat storage, the tool registry,
// legacy agent adapters or model-client constructors; model access flows
// through the supplied backends and the shared lightweight agent and pool
// types.
package aletheia
