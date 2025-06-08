package bot

import (
	"context"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/pkg/logging"
	tele "gopkg.in/telebot.v4"
)

var logger = logging.GetLogger()

func GetBot(ctx context.Context, token string) (*tele.Bot, error) {
	settings := tele.Settings{
		Token:       token,
		Synchronous: true,
		Poller: &tele.LongPoller{
			Timeout: 10 * time.Second,
		},
	}

	bot, err := tele.NewBot(settings)

	if err != nil {
		return nil, fmt.Errorf("failed to create bot: %w", err)
	}

	return bot, nil
}
