package worker

import (
	"context"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/steering"
	"github.com/hornwind/tg-harness/internal/ai/stickers"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/require"
)

func TestMsgRulerPreparesStickersBeforeDispatchAndPersistence(t *testing.T) {
	previousConfig := config.GetConfig()
	config.SetConfig(&config.Config{SteeringModeEnabled: true})
	t.Cleanup(func() { config.SetConfig(previousConfig) })
	for _, kind := range []models.MsgType{models.MsgTypePrivate, models.MsgTypeReply, models.MsgTypeGroup} {
		t.Run(string(kind), func(t *testing.T) {
			const chatID int64 = 1971
			repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "stickers.db"), "contexts")
			require.NoError(t, err)
			t.Cleanup(repo.Close)
			store := bboltstor.NewStickerCaptionStore(repo)
			require.NoError(t, store.Put("current", "A smiling cat."))
			require.NoError(t, store.Put("quoted", "A waving dog."))
			service := stickers.NewService(store)
			prepared := false
			dispatched := false
			handle := func(_ context.Context, _ int64, c *models.Carriage) (*models.Carriage, error) {
				dispatched = true
				require.True(t, prepared)
				require.Nil(t, c.Sticker)
				require.Nil(t, c.RelatedSticker)
				require.Contains(t, c.Msg.Text, "A smiling cat.")
				require.Contains(t, c.Msg.RelatedMsg, "A waving dog.")
				return c, nil
			}
			previousConsumer := GetConsumerConfig()
			SetConsumerConfig(&ConsumerConfig{
				Repository: repo,
				Handler:    &fakeHandler{immediateFunc: handle, replyFunc: handle},
				PrepareStickers: func(ctx context.Context, c *models.Carriage) error {
					_, poll := steering.Consume(ctx)
					require.Nil(t, poll, "sticker recognition must not consume later messages as steering input")
					prepared = true
					return service.Enrich(ctx, c)
				},
			})
			t.Cleanup(func() { SetConsumerConfig(previousConsumer) })
			input := dispatchCarriage(chatID, kind)
			input.Sticker = &models.StickerMetadata{UniqueID: "current"}
			input.RelatedSticker = &models.StickerMetadata{UniqueID: "quoted"}
			mr := newDispatchMR(t, chatID, input, &fakeQueue{})
			require.NoError(t, mr.msgRuler(t.Context()))
			require.True(t, prepared)
			if kind == models.MsgTypeGroup {
				require.False(t, dispatched)
				bucket, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
				require.NoError(t, err)
				messages, err := bucket.GetCurrentContext("accumulation")
				require.NoError(t, err)
				require.Len(t, messages, 1)
				require.Contains(t, messages[0].Text, "A smiling cat.")
				require.Contains(t, messages[0].RelatedMsg, "A waving dog.")
				require.Equal(t, "user", messages[0].Role)
			} else {
				require.True(t, dispatched)
			}
		})
	}
}

func TestSteeringLeavesUnresolvedStickersQueued(t *testing.T) {
	for _, related := range []bool{false, true} {
		t.Run(strconv.FormatBool(related), func(t *testing.T) {
			const chatID int64 = 1972
			input := dispatchCarriage(chatID, models.MsgTypePrivate)
			metadata := &models.StickerMetadata{UniqueID: "pending"}
			if related {
				input.RelatedSticker = metadata
			} else {
				input.Sticker = metadata
			}
			mr := newDispatchMR(t, chatID, input, &fakeQueue{})
			bound, _ := mr.steeringContext(t.Context())
			_, poll := steering.Consume(bound)
			claimed, err := poll(t.Context(), func(*models.Carriage) bool {
				t.Fatal("an unresolved sticker must not reach steering admission")
				return true
			})
			require.NoError(t, err)
			require.Nil(t, claimed)
			require.Equal(t, 1, mr.queue.Inputs.Size())
		})
	}
}
