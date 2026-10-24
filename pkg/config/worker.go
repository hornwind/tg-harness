package config

import (
	"fmt"
	"strings"
	"time"

	"github.com/spf13/viper"
)

// WorkerConfig holds the tunables for the chat-actor worker subsystem: the
// bounded pool that executes expensive turns, how long a fully idle chat
// keeps its actor, and how long a suspended (repeatedly failing) chat waits
// between single retry attempts. Restart policy (cap, window, backoff
// curve) is deliberately NOT configurable.
//
// Env: these keys carry no explicit binding, and the snake-case TG_BOT
// spellings never resolve for nested keys. However, the production load
// runs a whole-struct decode after the section loads, and that decode
// resolves every leaf through AutomaticEnv, whose nested spelling joins the
// key path with dots: TG_BOT_WORKER.POOLMAXWORKERS=5 overrides
// poolMaxWorkers from the environment. That is pre-existing behavior of the
// whole-struct decode, shared by every nested section.
type WorkerConfig struct {
	// PoolMaxWorkers bounds concurrent expensive turns. Default: 10
	PoolMaxWorkers int `yaml:"poolMaxWorkers" mapstructure:"poolMaxWorkers"`

	// PoolQueueSize bounds queued expensive turn tasks. Must be at least 1:
	// a zero queue capacity means unbounded admission in the pool library,
	// which would break the bounded-turn guarantee. Default: 100
	PoolQueueSize int `yaml:"poolQueueSize" mapstructure:"poolQueueSize"`

	// IdleRetireTimeout: a chat fully idle (empty queue, no accumulation,
	// no turn, no pending output) for this long retires its actor.
	// Format: "10m". Default: 10 minutes
	IdleRetireTimeout string `yaml:"idleRetireTimeout" mapstructure:"idleRetireTimeout"`

	// SuspendCooldown: after the failure cap in the window, a suspended chat
	// waits this long between single retry attempts.
	// Format: "1m". Default: 1 minute
	SuspendCooldown string `yaml:"suspendCooldown" mapstructure:"suspendCooldown"`
}

// GetIdleRetireTimeout parses a strictly positive duration. An empty value
// is an explicit error, not a default: defaults are installed before decode
// during load, so an empty string here means someone wrote an empty value.
func (w *WorkerConfig) GetIdleRetireTimeout() (time.Duration, error) {
	if w.IdleRetireTimeout == "" {
		return 0, fmt.Errorf("worker.idleRetireTimeout must not be empty")
	}
	parsed, err := time.ParseDuration(w.IdleRetireTimeout)
	if err != nil {
		return 0, fmt.Errorf("invalid worker.idleRetireTimeout %q: %w", w.IdleRetireTimeout, err)
	}
	if parsed <= 0 {
		return 0, fmt.Errorf("worker.idleRetireTimeout must be strictly positive, got: %s", w.IdleRetireTimeout)
	}
	return parsed, nil
}

// GetSuspendCooldown parses the cooldown with the same strictly-positive
// contract.
func (w *WorkerConfig) GetSuspendCooldown() (time.Duration, error) {
	if w.SuspendCooldown == "" {
		return 0, fmt.Errorf("worker.suspendCooldown must not be empty")
	}
	parsed, err := time.ParseDuration(w.SuspendCooldown)
	if err != nil {
		return 0, fmt.Errorf("invalid worker.suspendCooldown %q: %w", w.SuspendCooldown, err)
	}
	if parsed <= 0 {
		return 0, fmt.Errorf("worker.suspendCooldown must be strictly positive, got: %s", w.SuspendCooldown)
	}
	return parsed, nil
}

// DefaultWorkerConfig returns the defaults preserving the previous numeric
// budget: 10 concurrent expensive turns, 100 queued, 10-minute idle
// retirement, 1-minute suspend cooldown.
func DefaultWorkerConfig() WorkerConfig {
	return WorkerConfig{
		PoolMaxWorkers:    10,
		PoolQueueSize:     100,
		IdleRetireTimeout: "10m",
		SuspendCooldown:   "1m",
	}
}

// GetWorkerConfig returns the Worker configuration from the main config.
func (c *Config) GetWorkerConfig() *WorkerConfig {
	return &c.Worker
}

// workerSubtreeTypes is the exact allowlist for the worker section: each
// accepted key maps to the single type it may carry. Keys are matched
// case-insensitively because every viper lookup is.
var workerSubtreeTypes = map[string]string{
	"poolmaxworkers":    "int",
	"poolqueuesize":     "int",
	"idleretiretimeout": "duration",
	"suspendcooldown":   "duration",
}

// strictWorkerSubtree validates the raw worker section before decoding:
// only the allowlisted keys may appear, and each must carry the right type.
// Unknown keys, nested structures, fractional or nonnumeric pool values,
// and nonstring durations fail the load loudly with the offending key
// named. Only the worker subtree is strict; every other section keeps its
// existing tolerant handling.
func strictWorkerSubtree(v *viper.Viper) (map[string]any, error) {
	raw := v.Get("worker")
	if raw == nil {
		// Empty map, not nil: callers treat absent and empty alike, but a
		// nil map with a nil error reads as a missing-value failure.
		return map[string]any{}, nil
	}
	subtree, ok := raw.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("worker section must be a mapping of keys, got %T", raw)
	}
	for key, value := range subtree {
		want, allowed := workerSubtreeTypes[strings.ToLower(key)]
		if !allowed {
			return nil, fmt.Errorf("unknown key %q in worker section; allowed keys: poolMaxWorkers, poolQueueSize, idleRetireTimeout, suspendCooldown", key)
		}
		if value == nil {
			return nil, fmt.Errorf("worker key %q carries no value", key)
		}
		switch want {
		case "int":
			switch value.(type) {
			case int, int64, uint64:
			case float64:
				// A fractional number would silently truncate on decode.
				return nil, fmt.Errorf("worker key %q must be a whole number, got %v", key, value)
			default:
				return nil, fmt.Errorf("worker key %q must be a whole number, got %T", key, value)
			}
		case "duration":
			if _, isString := value.(string); !isString {
				return nil, fmt.Errorf("worker key %q must be a duration string like \"10m\", got %T", key, value)
			}
		}
	}
	return subtree, nil
}

// applyWorkerDefaults fills the struct fields for worker keys the file did
// not carry (viper lowercases every key, so presence is checked
// case-insensitively; the whole section absent means every key is absent).
// Present keys keep their decoded values untouched - including deliberately
// invalid ones, which validation rejects. Struct-side backfill is used
// because viper does not deep-merge a partially overridden section map.
func applyWorkerDefaults(cfg *WorkerConfig, subtree map[string]any) {
	def := DefaultWorkerConfig()
	_, hasWorkers := subtree["poolmaxworkers"]
	if !hasWorkers {
		cfg.PoolMaxWorkers = def.PoolMaxWorkers
	}
	_, hasQueue := subtree["poolqueuesize"]
	if !hasQueue {
		cfg.PoolQueueSize = def.PoolQueueSize
	}
	_, hasIdle := subtree["idleretiretimeout"]
	if !hasIdle {
		cfg.IdleRetireTimeout = def.IdleRetireTimeout
	}
	_, hasCooldown := subtree["suspendcooldown"]
	if !hasCooldown {
		cfg.SuspendCooldown = def.SuspendCooldown
	}
}
