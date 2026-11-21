package commands

import "context"

// PingCommand implements /ping: an admin-only health probe. The reply is
// delivered through the queue -> consumer path like every registry command.
type PingCommand struct{}

func (p *PingCommand) Name() string { return "ping" }

func (p *PingCommand) Description() string {
	return "Health probe (admin only)"
}

func (p *PingCommand) Execute(_ context.Context, _ Request) (string, error) {
	return "pong", nil
}

func init() {
	RegisterAdmin(&PingCommand{})
}
