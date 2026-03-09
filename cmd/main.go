package main

import (
	"os"

	"github.com/hornwind/tg-harness/internal/cmd"
)

func main() {
	// Create a cancellable context for graceful shutdown
	// ctx, cancel := context.WithCancel(context.Background())
	// defer cancel()

	// Set up signal channel to catch SIGINT and SIGTERM
	// sigChan := make(chan os.Signal, 1)
	// signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)

	cmd := cmd.NewRootCmd()
	if err := cmd.Execute(); err != nil {
		os.Exit(1)
	}

	// Execute the command in a goroutine to allow signal handling
	// cmd := cmd.NewRootCmd()
	// errChan := make(chan error, 1)

	// go func() {
	// 	errChan <- cmd.ExecuteContext(ctx)
	// }()

	// // Wait for either command completion or shutdown signal
	// var err error
	// select {
	// case <-sigChan:
	// 	// Signal received, initiate graceful shutdown
	// 	cancel() // Cancel context to propagate shutdown
	// 	err = <-errChan
	// 	os.Exit(0) // Exit gracefully on signal
	// case err = <-errChan:
	// 	// Command completed
	// 	if err != nil {
	// 		os.Exit(1)
	// 	}
	// }
}
