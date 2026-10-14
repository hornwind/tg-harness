// Package metrics is the single Prometheus instrumentation facade for the bot.
//
// All collectors are declared here as package-level vars and registered with
// the default Prometheus registry at compile time via promauto. No metric
// name, label set, or bucket boundary is constructed dynamically or read from
// configuration. Centralizing every declaration in one place makes label-order
// bugs and duplicate-series problems impossible by construction: every call
// site references the same *Vec variable and supplies label values in the
// fixed order declared here.
//
// The package does not own an HTTP server. A separate /metrics endpoint in the
// observability stack scrapes the default registry that promauto registers
// against.
//
// Convention reminders for code that instruments these collectors:
//
//   - Build every label value with fmt.Sprintf. String concatenation with the
//     "+" operator is forbidden project-wide.
//   - Log via pkg/logging chained typed methods only
//     (.WithString(...).Info("...")). Inline key-value pairs and fmt.Sprintf
//     inside log messages are forbidden.
//   - promauto panics at init time if a metric name is registered twice. This
//     is intentional fail-fast: a duplicate-name bug must stop startup loudly
//     rather than silently lose data.
//
// The queue depth collector (chat_queue_length) is the one sanctioned
// deviation from the promauto-only convention above: a series must exist
// only while its queue is non-empty, which requires a custom Collector that
// decides the series set per scrape -- a *Vec cannot express this because it
// never withdraws a series once created. The deviation stops at the
// collector mechanics: the metric name, label set, and help text are
// compile-time fixed like every promauto declaration here, and the depths
// arrive through an injected provider function so this package imports no
// domain package.
package metrics
