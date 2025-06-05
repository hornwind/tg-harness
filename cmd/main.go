package main

import (
	"os"

	"github.com/hornwind/tg-harness/internal/cmd"
)

func main() {
	cmd := cmd.NewRootCmd()
	if err := cmd.Execute(); err != nil {
		os.Exit(1)
	}
}
