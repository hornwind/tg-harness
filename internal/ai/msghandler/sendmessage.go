package msghandler

import (
	"context"

	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

type sendingProcessor struct {
	processor toolCallProcessor
	sender    sendmessage.Sender
}

func (p sendingProcessor) ProcessToolCall(ctx context.Context, call llms.ToolCall) (interface{}, error) {
	if call.FunctionCall.Name == sendmessage.Name {
		ctx = sendmessage.Bind(ctx, p.sender)
	}
	return p.processor.ProcessToolCall(ctx, call)
}
func senderForRun(run *chatSteeringRun) sendmessage.Sender {
	if run == nil {
		return nil
	}
	return run.sender
}
