// Package aletheia provides an iterative AI agent with self-verification capabilities.
//
// Aletheia (Greek for "truth") implements a supervisor-verifier pattern where
// an agent generates solutions and a verifier evaluates their quality. The loop
// continues until the solution is approved or maximum iterations are reached.
//
// # Core Concepts
//
// The package is built around several key types:
//
//   - RouteDecision: Controls the iteration flow (approve, revise, restart)
//   - VerifierOutput: Contains verification results and routing decisions
//   - Solution: Represents a generated solution with content and metadata
//   - AgentState: Tracks the current state of an agent execution
//   - Config: Configures agent behavior (models, timeouts, iterations)
//   - Result: Contains the final execution outcome
//
// Workflow
//
//  1. Agent receives input and generates a Solution
//  2. Verifier evaluates the Solution and produces VerifierOutput
//  3. Based on RouteDecision:
//     - approve: Return the solution as successful
//     - revise: Agent refines the solution with feedback
//     - restart: Agent starts fresh with previous context
//  4. Repeat until approval or MaxIterations reached
//
// # Validation
//
// All types use go-playground/validator for struct validation:
//
//	cfg := aletheia.Config{...}
//	if err := validator.New().Struct(cfg); err != nil {
//	    // handle validation error
//	}
//
// # Thread Safety
//
// AgentState maintains iteration history and should not be shared across
// goroutines without external synchronization. Config and Result types
// are safe for concurrent reading after creation.
package aletheia
