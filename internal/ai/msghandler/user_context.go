package msghandler

import (
	"context"
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// UserContextReader supplies bounded graph context for one current user turn.
type UserContextReader interface {
	ReadUserContext(ctx context.Context, chatID int64, username, message string) (memory.UserContextResult, error)
}

// SetUserContextReader publishes or withdraws the optional graph dependency.
func (mh *MessageHandler) SetUserContextReader(reader UserContextReader) {
	mh.userContextMu.Lock()
	defer mh.userContextMu.Unlock()
	mh.userContextReader = reader
}

func (mh *MessageHandler) withUserContext(ctx context.Context, chatID int64, carriage *models.Carriage, lastMsg llms.ChatMessage) (llms.ChatMessage, error) {
	cfg := config.GetConfig().GetGraphMemoryConfig()
	if !cfg.Enabled || !cfg.UserContext.Enabled || !eligibleUserContext(ctx, chatID, carriage) {
		return lastMsg, nil
	}
	outgoing, ok := lastMsg.(llms.GenericChatMessage)
	if !ok || outgoing.Role != "user" {
		return lastMsg, nil
	}
	mh.userContextMu.RLock()
	reader := mh.userContextReader
	mh.userContextMu.RUnlock()
	if reader == nil {
		return lastMsg, nil
	}
	if err := ctx.Err(); err != nil {
		return lastMsg, err
	}
	result, err := reader.ReadUserContext(ctx, chatID, carriage.Msg.Username, carriage.Msg.Text)
	if ctxErr := ctx.Err(); ctxErr != nil {
		return lastMsg, ctxErr
	}
	if err != nil {
		log.WithError(err).WithInt64("chatID", chatID).Warn("graph user context retrieval incomplete")
	}
	if result.XML == "" {
		return lastMsg, nil
	}
	outgoing.Content = fmt.Sprintf("%s\n\n%s", outgoing.Content, result.XML)
	log.WithInt64("chatID", chatID).
		WithInt("nickname_facts", result.NicknameFacts).
		WithInt("message_facts", result.MessageFacts).
		Info("graph memory facts added to user message")
	return outgoing, nil
}

func eligibleUserContext(ctx context.Context, chatID int64, carriage *models.Carriage) bool {
	if carriage == nil || carriage.Msg == nil || chatID == 0 || carriage.ChatID != chatID ||
		carriage.Msg.Role != "user" || strings.TrimSpace(carriage.Msg.Username) == "" {
		return false
	}
	if scope, present := requeststate.ToolScopeFromContext(ctx); present && scope != requeststate.ScopeMain {
		return false
	}
	switch carriage.MsgType {
	case models.MsgTypePrivate, models.MsgTypeReply, models.MsgTypeMention:
		return true
	default:
		return false
	}
}
