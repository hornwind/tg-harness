package commands

import (
	"context"
	"fmt"
	"regexp"
)

// Request carries everything a command needs from the incoming carriage.
// Passed by value.
type Request struct {
	ChatID   int64
	Username string
	Payload  string // raw text after the command token; ignored by v1 commands
}

// Command is one bot slash command. Name must satisfy the Telegram Bot API
// charset for setMyCommands: 1-32 characters, lowercase English letters,
// digits and underscores only, stored WITHOUT the leading slash (Register
// panics otherwise). Execute errors must already be self-contained and
// actionable for a human: the consumer relays them verbatim to the chat.
type Command interface {
	Name() string
	Description() string
	Execute(ctx context.Context, req Request) (string, error)
}

// validName enforces the setMyCommands command charset. The menu upload is
// atomic, so one invalid name would make Telegram reject the whole menu;
// validation therefore fails fast at init.
var validName = regexp.MustCompile(`^[a-z0-9_]{1,32}$`)

// registryEntry couples a command with its admin flag. The flag is
// registry metadata: the Command interface stays privilege-free.
type registryEntry struct {
	cmd   Command
	admin bool
}

var (
	byName  = make(map[string]registryEntry)
	ordered []registryEntry
)

// register is the shared body of Register and RegisterAdmin so the
// validation and panic behavior cannot drift between the variants.
func register(cmd Command, admin bool) {
	if cmd == nil {
		panic("commands: Register/RegisterAdmin called with nil command")
	}
	name := cmd.Name()
	if !validName.MatchString(name) {
		panic(fmt.Sprintf("commands: invalid command name %q: must be 1-32 characters of [a-z0-9_], stored without the leading slash", name))
	}
	if _, dup := byName[name]; dup {
		panic(fmt.Sprintf("commands: command %q registered twice", name))
	}
	entry := registryEntry{cmd: cmd, admin: admin}
	byName[name] = entry
	ordered = append(ordered, entry)
}

// Register adds a command to the package-level registry. It must be called
// only from init-time code: the registry is deliberately mutex-free and is
// treated as frozen once the program starts, because dispatch reads it
// concurrently. Panics on an invalid or duplicate name - both are
// programming errors better caught at startup than served broken.
func Register(cmd Command) {
	register(cmd, false)
}

// RegisterAdmin adds a command flagged admin-only to the package-level
// registry. Validation, panics, and insertion are identical to Register;
// the entry is additionally marked admin. Init-time only, like Register.
func RegisterAdmin(cmd Command) {
	register(cmd, true)
}

// Lookup resolves a slash-less command name. ok is false for unknown or
// empty names; callers treat a miss as "warn and drop".
func Lookup(name string) (Command, bool) {
	entry, ok := byName[name]
	return entry.cmd, ok
}

// IsAdmin reports whether the named command was registered through
// RegisterAdmin. Unknown and empty names report false, mirroring
// Lookup's miss convention: callers attach the privilege gate only
// for known, admin-flagged entries.
func IsAdmin(name string) bool {
	entry, ok := byName[name]
	return ok && entry.admin
}

// List returns the registered commands in registration order. Returns a
// copy so callers cannot mutate the frozen registry through it.
func List() []Command {
	cmds := make([]Command, len(ordered))
	for i, entry := range ordered {
		cmds[i] = entry.cmd
	}
	return cmds
}
