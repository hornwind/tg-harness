package commands

import (
	"context"
	"fmt"
	"regexp"
	"slices"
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

var (
	byName  = make(map[string]Command)
	ordered []Command
)

// Register adds a command to the package-level registry. It must be called
// only from init-time code: the registry is deliberately mutex-free and is
// treated as frozen once the program starts, because dispatch reads it
// concurrently. Panics on an invalid or duplicate name - both are
// programming errors better caught at startup than served broken.
func Register(cmd Command) {
	if cmd == nil {
		panic("commands: Register called with nil command")
	}
	name := cmd.Name()
	if !validName.MatchString(name) {
		panic(fmt.Sprintf("commands: invalid command name %q: must be 1-32 characters of [a-z0-9_], stored without the leading slash", name))
	}
	if _, dup := byName[name]; dup {
		panic(fmt.Sprintf("commands: command %q registered twice", name))
	}
	byName[name] = cmd
	ordered = append(ordered, cmd)
}

// Lookup resolves a slash-less command name. ok is false for unknown or
// empty names; callers treat a miss as "warn and drop".
func Lookup(name string) (Command, bool) {
	cmd, ok := byName[name]
	return cmd, ok
}

// List returns the registered commands in registration order. Returns a
// copy so callers cannot mutate the frozen registry through it.
func List() []Command {
	return slices.Clone(ordered)
}
