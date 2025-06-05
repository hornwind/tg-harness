package cmd

import "github.com/spf13/pflag"

type routerOptions struct {
	logLevel string
}

func newRouterOptions() *routerOptions {
	return &routerOptions{}
}

func (o *routerOptions) addFlags(fs *pflag.FlagSet) {
	fs.StringVar(&o.logLevel, "log-level", "info", "Log level")
}
