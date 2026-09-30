package config

// MetricsConfig holds settings for the Prometheus /metrics HTTP endpoint.
// The endpoint has no built-in authentication or authorization and is
// disabled by default. When enabled, it must be exposed only on a trusted
// network or behind perimeter protection (firewall, reverse proxy with
// auth, or loopback/internal-interface binding); the operator is
// responsible for network-layer protection.
type MetricsConfig struct {
	Enabled bool   `yaml:"enabled" mapstructure:"enabled"`
	Addr    string `yaml:"addr" mapstructure:"addr"`
	Path    string `yaml:"path" mapstructure:"path"`
}

// DefaultMetricsConfig returns the default metrics configuration: disabled,
// bound to all interfaces on port 2112, serving at /metrics.
func DefaultMetricsConfig() MetricsConfig {
	return MetricsConfig{
		Enabled: false,
		Addr:    "0.0.0.0:2112",
		Path:    "/metrics",
	}
}
