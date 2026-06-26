// Package agentpool provides a worker pool for concurrent execution
// of lightweight agents with proper lifecycle management.
//
// The pool wraps github.com/alitto/pond/v2 with agent-specific features:
//   - Per-task timeout with context cancellation
//   - Callback-based result delivery
//   - Graceful shutdown with WaitGroup tracking
//   - Built-in metrics collection
//
// # Basic Usage
//
// Create a pool and submit tasks asynchronously:
//
//	pool := agentpool.New(agentpool.WithMaxWorkers(10))
//	defer pool.StopAndWait()
//
//	task := &agentpool.AgentTask{
//	    ID:      "task-1",
//	    Agent:   myAgent,
//	    History: &history,
//	    OnComplete: func(result *agentpool.AgentResult) {
//	        if result.Error != nil {
//	            log.Printf("Task failed: %v", result.Error)
//	            return
//	        }
//	        fmt.Println(result.Response.Choices[0].Content)
//	    },
//	}
//	if err := pool.Submit(task); err != nil {
//	    log.Printf("Submit failed: %v", err)
//	}
//
// # Synchronous Execution
//
// For blocking calls, use SubmitSync:
//
//	result, err := pool.SubmitSync(ctx, &agentpool.AgentTask{
//	    Agent:   myAgent,
//	    History: &history,
//	})
//	if err != nil {
//	    return err
//	}
//	fmt.Println(result.Response.Choices[0].Content)
//
// # Batch Processing
//
// Submit multiple tasks as a group:
//
//	tasks := []*agentpool.AgentTask{
//	    {ID: "task-1", Agent: agent1, History: &history1},
//	    {ID: "task-2", Agent: agent2, History: &history2},
//	}
//	if err := pool.SubmitGroup(tasks); err != nil {
//	    return err
//	}
//
// # Integration with lightweight-agent
//
// This package is designed to work with pkg/lightweight-agent.
// The Agent interface matches lightweight-agent.Agent exactly.
//
// See pkg/lightweight-agent/doc.go for agent usage details.
//
// # Error Handling
//
// The pool returns sentinel errors that can be checked with errors.Is():
//
//	err := pool.Submit(task)
//	if errors.Is(err, agentpool.ErrPoolFull) {
//	    // Queue is full, retry later or reject task
//	    log.Warn("pool full, rejecting task")
//	}
//	if errors.Is(err, agentpool.ErrPoolStopped) {
//	    // Pool is shutting down, cannot accept new tasks
//	    return
//	}
//	if errors.Is(err, agentpool.ErrInvalidTask) {
//	    // Task configuration is invalid (nil agent, nil history)
//	    log.WithError(err).Error("invalid task")
//	}
//
// # Monitoring
//
// Pool statistics are available for observability:
//
//	stats := pool.Stats()
//	fmt.Printf("Submitted: %d, Completed: %d, Waiting: %d\n",
//	    stats.SubmittedTasks, stats.CompletedTasks, stats.WaitingTasks)
//
// Use metrics to:
//   - Monitor pool health and throughput
//   - Detect backpressure (high WaitingTasks)
//   - Calculate success rate (CompletedTasks / SubmittedTasks)
//
// # Graceful Shutdown
//
// Always use StopAndWait() for clean shutdown to ensure in-flight tasks
// complete before the application exits. This is critical because:
//   - Tasks may have side effects (API calls, database writes)
//   - Callbacks need to execute to deliver results
//   - Abrupt termination can leave work incomplete
//
// Example with signal handling:
//
//	// Signal handling for graceful shutdown
//	sigCh := make(chan os.Signal, 1)
//	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
//	<-sigCh
//
//	// Wait for in-flight tasks to complete
//	pool.StopAndWait()
//
// This ensures:
//   - All submitted tasks complete their execution
//   - Callbacks are invoked for all tasks
//   - Resources are properly released
package agentpool
