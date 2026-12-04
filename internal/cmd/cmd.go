package cmd

import (
	"context"

	"github.com/hornwind/tg-harness/internal/tgrouter"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/spf13/cobra"
)

var (
	// Logger
	log = logging.GetLogger()

	// Stored context for graceful shutdown
	rootCtx context.Context
)

func NewRootCmd() *cobra.Command {
	rootCmd := &cobra.Command{
		Use:   "tg-bot",
		Short: "tg-bot is a bot for telegram",
		Long:  `tg-bot is a bot for telegram`,
		Run: func(cmd *cobra.Command, args []string) {
			// Use the provided context from ExecuteContext, falling back to cmd.Context()
			// ctx := rootCtx
			// if ctx == nil {
			// 	ctx = cmd.Context()
			// }

			// Get the configuration from the global instance
			cfg := config.GetConfig()
			if cfg == nil {
				log.Fatal("Configuration not initialized")
			}

			log.Infof("Configuration loaded: %s", cfg.String())

			// Create router options with configuration
			routerOptions := tgrouter.NewRouterOptions()

			// Set router options from config
			routerOptions.TgToken = cfg.TgToken
			routerOptions.LogLevel = cfg.LogLevel
			routerOptions.DbPath = cfg.DBPath
			routerOptions.OpenAIApiKey = cfg.OpenAIAPIKey
			routerOptions.MainSystemPromptFilePath = cfg.MainSystemPromptFilePath

			log.Info("Starting router...")
			if err := routerOptions.Run(cmd.Context()); err != nil {
				log.Fatalf("Failed to run router: %v", err)
			}
		},
	}

	// Add configuration flags
	config.SetFlags(rootCmd)

	// Initialize configuration
	cobra.OnInitialize(func() {
		if _, err := config.InitConfig(rootCmd); err != nil {
			log.Fatalf("Failed to initialize configuration: %v", err)
		}
	})

	return rootCmd
}

// ExecuteContext executes the command with the provided context for graceful shutdown
func ExecuteContext(ctx context.Context) error {
	rootCtx = ctx
	cmd := NewRootCmd()
	return cmd.Execute()
}
