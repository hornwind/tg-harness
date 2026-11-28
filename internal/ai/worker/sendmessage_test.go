package worker

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/steering"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/require"
)

func TestSendMessageOrdinaryOutput(t *testing.T) {
	const id int64 = 1901
	mr := newDispatchMR(t, id, dispatchCarriage(id, models.MsgTypePrivate), &fakeQueue{})
	// Use the existing output boundary; no reply target is copied from the input.
	ctx := sendmessage.Bind(t.Context(), mr.sendMessage)
	_, err := sendmessage.New().Call(ctx, `{"text":"progress"}`)
	require.NoError(t, err)
	c := mr.queue.Outputs.(*fakeQueue).offered[0]
	require.Equal(t, id, c.ChatID)
	require.Zero(t, c.ReplyTo)
	require.Equal(t, "progress", c.Msg.Text)
}

func TestSteeringSwitchKeepsSender(t *testing.T) {
	old := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(old) })
	for _, enabled := range []bool{false, true} {
		config.SetConfig(&config.Config{SteeringModeEnabled: enabled})
		mr := newDispatchMR(t, 1903, dispatchCarriage(1903, models.MsgTypePrivate), &fakeQueue{})
		withFakeHandler(t, &fakeHandler{immediateFunc: func(ctx context.Context, _ int64, c *models.Carriage) (*models.Carriage, error) {
			_, sender := sendmessage.Consume(ctx)
			require.NotNil(t, sender)
			_, poll := steering.Consume(ctx)
			require.Equal(t, enabled, poll != nil)
			return c, nil
		}})
		require.NoError(t, mr.msgRuler(t.Context()))
	}
}
