package cmd

import (
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/internal/tgrouter"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/spf13/cobra"
	"github.com/spf13/pflag"
	"github.com/spf13/viper"
)

var (
	// The name of our config file, without the file extension because viper supports many different config file languages.
	defaultConfigFilename = "config"
	// The prefix for the environment variables
	envPrefix = "TG_BOT"
	// Replace hyphenated flag names with camelCase in the config file
	replaceHyphenWithCamelCase = true
	// Logger
	log = logging.GetLogger()
)

func NewRootCmd() *cobra.Command {
	routerOptions := tgrouter.NewRouterOptions()

	rootCmd := &cobra.Command{
		Use:   "tg-bot",
		Short: "tg-bot is a bot for telegram",
		Long:  `tg-bot is a bot for telegram`,
		PersistentPreRunE: func(cmd *cobra.Command, args []string) error {
			// You can bind cobra and viper in a few locations, but PersistencePreRunE on the root command works well
			return initializeConfig(cmd)
		},
		Run: func(cmd *cobra.Command, args []string) {
			// Working with OutOrStdout/OutOrStderr allows us to unit test our command easier
			// _ = cmd.OutOrStdout()

			log.Info("Starting router...")
			if err := routerOptions.Run(cmd.Context()); err != nil {
				log.Fatalf("Failed to run router: %v", err)
			}
		},
	}

	rootCmd.Flags().StringVar(&routerOptions.LogLevel, "log-level", "info", "Log level")
	rootCmd.Flags().StringVar(&routerOptions.TgToken, "token", "", "Telegram bot token")
	rootCmd.Flags().StringVar(&routerOptions.DbPath, "db-path", "", "path to folder with db")
	rootCmd.Flags().StringVar(&routerOptions.OpenAIApiKey, "openai-api-key", "", "OpenAI API key")
	rootCmd.Flags().StringVar(&routerOptions.MainSystemPromptFilePath, "main-system-prompt-file-path", "", "Main system prompt file path")

	return rootCmd
}

func initializeConfig(cmd *cobra.Command) error {
	v := viper.New()

	// Set the base name of the config file, without the file extension.
	v.SetConfigName(defaultConfigFilename)
	v.SetConfigType("yaml")
	v.AddConfigPath(".")
	v.AddConfigPath("./config")
	v.AddConfigPath("$HOME/.openai-tgbot")

	// Read config file if it exists
	if err := v.ReadInConfig(); err != nil {
		if _, ok := err.(viper.ConfigFileNotFoundError); !ok {
			return err
		}
	}
	v.ConfigFileUsed()
	log.Infoln("Using config file:", v.ConfigFileUsed())

	// When we bind flags to environment variables expect that the
	// environment variables are prefixed, e.g. a flag like --number
	// binds to an environment variable STING_NUMBER. This helps
	// avoid conflicts.
	v.SetEnvPrefix(envPrefix)

	// Environment variables can't have dashes in them, so bind them to their equivalent
	// keys with underscores, e.g. --favorite-color to STING_FAVORITE_COLOR
	v.SetEnvKeyReplacer(strings.NewReplacer("-", "_"))

	// Bind to environment variables
	// Works great for simple config names, but needs help for names
	// like --favorite-color which we fix in the bindFlags function
	v.AutomaticEnv()

	// Bind the current command's flags to viper
	bindFlags(cmd, v)

	return nil
}

func bindFlags(cmd *cobra.Command, v *viper.Viper) {
	cmd.Flags().VisitAll(func(f *pflag.Flag) {
		// Determine the naming convention of the flags when represented in the config file
		configName := f.Name
		// If using camelCase in the config file, replace hyphens with a camelCased string.
		// Since viper does case-insensitive comparisons, we don't need to bother fixing the case, and only need to remove the hyphens.
		if replaceHyphenWithCamelCase {
			configName = strings.ReplaceAll(f.Name, "-", "")
		}

		// Apply the viper config value to the flag when the flag is not set and viper has a value
		if !f.Changed && v.IsSet(configName) {
			val := v.Get(configName)
			cmd.Flags().Set(f.Name, fmt.Sprintf("%v", val))
		}
	})
}
