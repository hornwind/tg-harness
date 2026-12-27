package shell

import (
	"context"
	"fmt"
)

// commandFilter is the private command-policy contract. A filter receives the
// trusted caller context and the validated request, and returns nil to allow
// the command or an actionable error to deny it. A filter never rewrites the
// request or performs execution side effects.
type commandFilter interface {
	Check(ctx context.Context, cmd Request) error
}

// backgroundOperatorFilter rejects commands whose final top-level statement is
// backgrounded by a trailing shell '&'. It is the mandatory first filter.
type backgroundOperatorFilter struct{}

func (backgroundOperatorFilter) Check(_ context.Context, cmd Request) error {
	if !cmd.trailingBackground {
		return nil
	}
	return fmt.Errorf(
		"command has a trailing top-level background operator '&'; remove the trailing '&' and use background: true for asynchronous execution; the command was not run",
	)
}

// allowAll is the v1 command policy: it allows every command that passed the
// mandatory background-operator filter.
//
// A future policy replaces only this second slot in the fixed chain. The
// mandatory background-operator filter always runs first, so replacing the
// policy cannot bypass the trailing-operator rejection.
type allowAll struct{}

func (allowAll) Check(context.Context, Request) error {
	return nil
}

// productionFilterChain is the fixed production filter order: the mandatory
// background-operator filter followed by the allow-all policy.
var productionFilterChain = []commandFilter{
	backgroundOperatorFilter{},
	allowAll{},
}

// runFilterChain applies filters in order and stops at the first denial. It is
// the shared runner for production and test chains.
func runFilterChain(ctx context.Context, cmd Request, filters ...commandFilter) error {
	for _, filter := range filters {
		if err := filter.Check(ctx, cmd); err != nil {
			return err
		}
	}
	return nil
}
