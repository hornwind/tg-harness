package cmd

import (
	"github.com/hornwind/tg-harness/internal/tgrouter"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/spf13/cobra"
)

var (
	// Logger
	log = logging.GetLogger()
)

func NewRootCmd() *cobra.Command {
	rootCmd := &cobra.Command{
		Use:   "tg-bot",
		Short: "tg-bot is a bot for telegram",
		Long:  `tg-bot is a bot for telegram`,
		// PersistentPreRunE: func(cmd *cobra.Command, args []string) error {
		// 	// Initialize configuration using the centralized config package
		// 	cfg := config.GetConfig()

		// 	// Log the configuration being used
		// 	log.Infoln("Using config file:", cmd.Flag("config").Value.String())
		// 	log.Debugf("Configuration loaded: %s", cfg.String())

		// 	return nil
		// },
		Run: func(cmd *cobra.Command, args []string) {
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
			routerOptions.DbPath = cfg.DbPath
			routerOptions.OpenAIApiKey = cfg.OpenAIApiKey
			routerOptions.MainSystemPromptFilePath = cfg.MainSystemPromptFilePath

			log.Info("Starting router...")
			if err := routerOptions.Run(cmd.Context()); err != nil {
				log.Fatalf("Failed to run router: %v", err)
			}
		},
	}

	// Add configuration flags
	// rootCmd.PersistentFlags().String("config", "", "config file (default is ./config.yaml)")
	// rootCmd.Flags().String("log-level", "info", "Log level")
	// rootCmd.Flags().String("token", "", "Telegram bot token")
	// rootCmd.Flags().String("db-path", "", "path to folder with db")
	// rootCmd.Flags().String("openai-api-key", "", "OpenAI API key")
	// rootCmd.Flags().String("main-system-prompt-file-path", "", "Main system prompt file path")
	config.SetFlags(rootCmd)

	// Initialize configuration
	cobra.OnInitialize(func() {
		if _, err := config.InitConfig(rootCmd); err != nil {
			log.Fatalf("Failed to initialize configuration: %v", err)
		}
	})

	// log.Infoln(cfg.String())

	return rootCmd
}
