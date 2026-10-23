package factories

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"gopkg.in/telebot.v4"
)

// MessageFactory provides contract for creating test messages
// Implements MessageFactory interface from contracts/test-interfaces.md
type MessageFactory struct {
	userCounter int64
	chatCounter int64
	msgCounter  int64
	rand        *rand.Rand
}

// NewMessageFactory creates a new message factory
func NewMessageFactory() *MessageFactory {
	return &MessageFactory{
		userCounter: 1000,
		chatCounter: 2000,
		msgCounter:  3000,
		rand:        rand.New(rand.NewSource(time.Now().UnixNano())),
	}
}

// Basic message creation

// CreateTextMessage creates a basic text message
func (f *MessageFactory) CreateTextMessage(text string) *telebot.Message {
	f.msgCounter++
	user := f.CreateTestUser(f.userCounter)
	chat := f.CreateTestChat(f.chatCounter, telebot.ChatPrivate)

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     text,
		Sender:   user,
		Chat:     chat,
		Unixtime: time.Now().Unix(),
	}
}

// CreateReplyMessage creates a reply message
func (f *MessageFactory) CreateReplyMessage(original *telebot.Message, replyText string) *telebot.Message {
	f.msgCounter++

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     replyText,
		Sender:   original.Sender,
		Chat:     original.Chat,
		ReplyTo:  original,
		Unixtime: time.Now().Unix(),
	}
}

// CreateGroupMessage creates a message for a group chat
func (f *MessageFactory) CreateGroupMessage(text string, chatType telebot.ChatType) *telebot.Message {
	f.msgCounter++
	user := f.CreateTestUser(f.userCounter)
	chat := f.CreateTestChat(f.chatCounter, chatType)

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     text,
		Sender:   user,
		Chat:     chat,
		Unixtime: time.Now().Unix(),
	}
}

// Specialized message creation

// CreateMentionMessage creates a message with user mentions
func (f *MessageFactory) CreateMentionMessage(text string, mentionedUsername string) *telebot.Message {
	f.msgCounter++
	user := f.CreateTestUser(f.userCounter)
	chat := f.CreateTestChat(f.chatCounter, telebot.ChatPrivate)

	// Add mention entity
	mentionText := fmt.Sprintf("@%s", mentionedUsername)
	fullText := fmt.Sprintf("%s %s", mentionText, text)

	// Create mention entity
	mentionEntity := &telebot.MessageEntity{
		Type:   "mention",
		Offset: 0,
		Length: len(mentionText),
		User:   f.CreateTestUserWithUsername(f.userCounter+1, mentionedUsername),
	}

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     fullText,
		Entities: []telebot.MessageEntity{*mentionEntity},
		Sender:   user,
		Chat:     chat,
		Unixtime: time.Now().Unix(),
	}
}

// CreateCommandMessage creates a command message
func (f *MessageFactory) CreateCommandMessage(command string, args string) *telebot.Message {
	f.msgCounter++
	user := f.CreateTestUser(f.userCounter)
	chat := f.CreateTestChat(f.chatCounter, telebot.ChatPrivate)

	commandText := fmt.Sprintf("/%s", command)
	if args != "" {
		commandText = fmt.Sprintf("%s %s", commandText, args)
	}

	// Create command entity
	commandEntity := &telebot.MessageEntity{
		Type:   "bot_command",
		Offset: 0,
		Length: len("/" + command),
	}

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     commandText,
		Entities: []telebot.MessageEntity{*commandEntity},
		Sender:   user,
		Chat:     chat,
		Unixtime: time.Now().Unix(),
	}
}

// CreateForwardedMessage creates a forwarded message
func (f *MessageFactory) CreateForwardedMessage(original *telebot.Message) *telebot.Message {
	f.msgCounter++
	forwarder := f.CreateTestUser(f.userCounter + 1)

	return &telebot.Message{
		ID:               int(f.msgCounter),
		Text:             original.Text,
		Sender:           forwarder,
		Chat:             original.Chat,
		OriginalSender:   original.Sender,
		OriginalUnixtime: int(time.Now().Unix()),
		Unixtime:         time.Now().Unix(),
	}
}

// Message variations

// CreateLongMessage creates a message with specified length
func (f *MessageFactory) CreateLongMessage(length int) *telebot.Message {
	f.msgCounter++
	user := f.CreateTestUser(f.userCounter)
	chat := f.CreateTestChat(f.chatCounter, telebot.ChatPrivate)

	text := f.generateRandomText(length)

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     text,
		Sender:   user,
		Chat:     chat,
		Unixtime: time.Now().Unix(),
	}
}

// CreateEmptyMessage creates an empty message
func (f *MessageFactory) CreateEmptyMessage() *telebot.Message {
	f.msgCounter++
	user := f.CreateTestUser(f.userCounter)
	chat := f.CreateTestChat(f.chatCounter, telebot.ChatPrivate)

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     "",
		Sender:   user,
		Chat:     chat,
		Unixtime: time.Now().Unix(),
	}
}

// CreateInvalidMessage creates a message with invalid data
func (f *MessageFactory) CreateInvalidMessage() *telebot.Message {
	// Create message with nil sender and chat
	return &telebot.Message{
		ID:       -1, // Invalid ID
		Text:     "",
		Sender:   nil,
		Chat:     nil,
		Unixtime: 0, // Zero time
	}
}

// User creation methods

// CreateTestUser creates a test user with default values
func (f *MessageFactory) CreateTestUser(id int64) *telebot.User {
	f.userCounter++
	return &telebot.User{
		ID:        id,
		Username:  fmt.Sprintf("testuser_%d", id),
		FirstName: "Test",
		LastName:  "User",
		IsBot:     false,
	}
}

// CreateTestUserWithUsername creates a test user with specific username
func (f *MessageFactory) CreateTestUserWithUsername(id int64, username string) *telebot.User {
	return &telebot.User{
		ID:        id,
		Username:  username,
		FirstName: "Test",
		LastName:  "User",
		IsBot:     false,
	}
}

// CreateBotUser creates a bot user
func (f *MessageFactory) CreateBotUser(id int64, username string) *telebot.User {
	return &telebot.User{
		ID:        id,
		Username:  username,
		FirstName: "Bot",
		LastName:  "User",
		IsBot:     true,
	}
}

// CreateAdminUser creates an admin user
func (f *MessageFactory) CreateAdminUser(id int64, chatID int64) *telebot.User {
	user := f.CreateTestUser(id)
	// In a real implementation, you might set admin status
	// For mocking, we use username prefix
	user.Username = fmt.Sprintf("admin_%s", user.Username)
	return user
}

// Chat creation methods

// CreateTestChat creates a test chat with specified type
func (f *MessageFactory) CreateTestChat(id int64, chatType telebot.ChatType) *telebot.Chat {
	f.chatCounter++

	chat := &telebot.Chat{
		ID:   id,
		Type: chatType,
	}

	switch chatType {
	case telebot.ChatPrivate:
		// Private chat doesn't need title
	case telebot.ChatGroup, telebot.ChatSuperGroup:
		chat.Title = fmt.Sprintf("Test Group %d", id)
		chat.Username = fmt.Sprintf("testgroup_%d", id)
	case telebot.ChatChannel:
		chat.Title = fmt.Sprintf("Test Channel %d", id)
		chat.Username = fmt.Sprintf("testchannel_%d", id)
	}

	return chat
}

// CreatePrivateChat creates a private chat
func (f *MessageFactory) CreatePrivateChat(id int64) *telebot.Chat {
	return f.CreateTestChat(id, telebot.ChatPrivate)
}

// CreateGroupChat creates a group chat
func (f *MessageFactory) CreateGroupChat(id int64, memberCount int) *telebot.Chat {
	chat := f.CreateTestChat(id, telebot.ChatGroup)
	// In a real implementation, you might set member count
	return chat
}

// CreateSuperGroupChat creates a supergroup chat
func (f *MessageFactory) CreateSuperGroupChat(id int64, memberCount int) *telebot.Chat {
	chat := f.CreateTestChat(id, telebot.ChatSuperGroup)
	// In a real implementation, you might set member count
	return chat
}

// CreateChannel creates a channel chat
func (f *MessageFactory) CreateChannel(id int64) *telebot.Chat {
	return f.CreateTestChat(id, telebot.ChatChannel)
}

// Complex message creation

// CreateThreadMessage creates a message in a thread
func (f *MessageFactory) CreateThreadMessage(text string, threadID int, chatID int64) *telebot.Message {
	f.msgCounter++
	user := f.CreateTestUser(f.userCounter)
	chat := f.CreateTestChat(chatID, telebot.ChatSuperGroup)

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     text,
		Sender:   user,
		Chat:     chat,
		ThreadID: threadID,
		Unixtime: time.Now().Unix(),
	}
}

// CreateMediaMessage creates a message with media (mock implementation)
func (f *MessageFactory) CreateMediaMessage(caption string, mediaType string) *telebot.Message {
	f.msgCounter++
	user := f.CreateTestUser(f.userCounter)
	chat := f.CreateTestChat(f.chatCounter, telebot.ChatPrivate)

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     caption,
		Sender:   user,
		Chat:     chat,
		Unixtime: time.Now().Unix(),
		// In a real implementation, you would set media fields
		// Photo:    &telebot.Photo{},
		// Document: &telebot.Document{},
		// etc.
	}
}

// CreateEditedMessage creates a message that has been edited
func (f *MessageFactory) CreateEditedMessage(originalText string, editedText string) *telebot.Message {
	f.msgCounter++
	user := f.CreateTestUser(f.userCounter)
	chat := f.CreateTestChat(f.chatCounter, telebot.ChatPrivate)

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     editedText,
		Sender:   user,
		Chat:     chat,
		Unixtime: time.Now().Unix(),
		LastEdit: time.Now().Unix(),
	}
}

// Model message creation

// CreateModelMessage creates a models.Message from telebot.Message
func (f *MessageFactory) CreateModelMessage(telebotMsg *telebot.Message) *models.Message {
	if telebotMsg == nil {
		return nil
	}

	modelMsg := &models.Message{
		ID:   telebotMsg.ID,
		Text: telebotMsg.Text,
	}

	if telebotMsg.Sender != nil {
		modelMsg.Username = telebotMsg.Sender.Username
	}

	return modelMsg
}

// CreateCarriage creates a models.Carriage with test data
func (f *MessageFactory) CreateCarriage(text string, chatID int64, userID int64) *models.Carriage {
	msg := &models.Message{
		ID:       int(f.msgCounter),
		Text:     text,
		Username: fmt.Sprintf("user_%d", userID),
	}

	return &models.Carriage{
		MsgType: models.MsgTypeTest,
		ChatID:  chatID,
		Msg:     msg,
	}
}

// CreateCarriageWithFiles creates a models.Carriage carrying file attachments.
func (f *MessageFactory) CreateCarriageWithFiles(text string, chatID int64, userID int64, files []string) *models.Carriage {
	c := f.CreateCarriage(text, chatID, userID)
	c.Files = files
	return c
}

// Tool call message factories

func (f *MessageFactory) CreateAssistantToolCallMessage(
	text string,
	toolCalls []llms.ToolCall,
	reasoningContent string,
) *models.Message {
	f.msgCounter++

	var toolCallsJSON json.RawMessage
	if len(toolCalls) > 0 {
		parts := make([]llms.ContentPart, len(toolCalls))
		for i, tc := range toolCalls {
			parts[i] = tc
		}
		data, err := json.Marshal(parts)
		if err != nil {
			panic(fmt.Sprintf("failed to marshal tool calls: %v", err))
		}
		toolCallsJSON = data
	}

	return &models.Message{
		ID:               int(f.msgCounter),
		Role:             "assistant",
		Text:             text,
		ToolCalls:        toolCallsJSON,
		ReasoningContent: reasoningContent,
	}
}

func (f *MessageFactory) CreateToolResponseMessage(
	toolCallID string,
	toolName string,
	content string,
) *models.Message {
	f.msgCounter++

	response := llms.ToolCallResponse{
		ToolCallID: toolCallID,
		Name:       toolName,
		Content:    content,
	}

	parts := []llms.ContentPart{response}
	data, err := json.Marshal(parts)
	if err != nil {
		panic(fmt.Sprintf("failed to marshal tool response: %v", err))
	}

	return &models.Message{
		ID:        int(f.msgCounter),
		Role:      "tool",
		Text:      "",
		ToolCalls: json.RawMessage(data),
	}
}

func (f *MessageFactory) CreateToolCallChain(rounds []ToolCallRound) []*models.Message {
	var messages []*models.Message
	for _, round := range rounds {
		assistantMsg := f.CreateAssistantToolCallMessage(
			round.AssistantText,
			round.ToolCalls,
			round.ReasoningContent,
		)
		messages = append(messages, assistantMsg)

		for _, tc := range round.ToolCalls {
			toolResp := f.CreateToolResponseMessage(
				tc.ID,
				tc.FunctionCall.Name,
				round.ToolResponse,
			)
			messages = append(messages, toolResp)
		}
	}
	return messages
}

type ToolCallRound struct {
	AssistantText    string
	ToolCalls        []llms.ToolCall
	ReasoningContent string
	ToolResponse     string
}

// Batch creation methods

// CreateMessageBatch creates a batch of messages
func (f *MessageFactory) CreateMessageBatch(count int, textPrefix string) []*telebot.Message {
	messages := make([]*telebot.Message, count)
	for i := 0; i < count; i++ {
		text := fmt.Sprintf("%s %d", textPrefix, i+1)
		messages[i] = f.CreateTextMessage(text)
	}
	return messages
}

// CreateConversation creates a simulated conversation between users
func (f *MessageFactory) CreateConversation(messages []string, userIDs []int64, chatID int64) []*telebot.Message {
	conversation := make([]*telebot.Message, len(messages))

	for i, text := range messages {
		userIndex := i % len(userIDs)
		user := f.CreateTestUser(userIDs[userIndex])
		chat := f.CreateTestChat(chatID, telebot.ChatPrivate)

		conversation[i] = &telebot.Message{
			ID:       int(f.msgCounter) + i,
			Text:     text,
			Sender:   user,
			Chat:     chat,
			Unixtime: time.Now().Add(time.Duration(i) * time.Minute).Unix(),
		}
	}

	f.msgCounter += int64(len(messages))
	return conversation
}

// Utility methods

// generateRandomText generates random text of specified length
func (f *MessageFactory) generateRandomText(length int) string {
	if length <= 0 {
		return ""
	}

	const charset = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?-"

	text := make([]byte, length)
	for i := range text {
		text[i] = charset[f.rand.Intn(len(charset))]
	}

	return string(text)
}

// CreateRandomMessage creates a message with random content
func (f *MessageFactory) CreateRandomMessage() *telebot.Message {
	textLength := f.rand.Intn(100) + 1 // 1-100 characters
	text := f.generateRandomText(textLength)
	return f.CreateTextMessage(text)
}

// CreateTimestampedMessage creates a message with specific timestamp
func (f *MessageFactory) CreateTimestampedMessage(text string, timestamp time.Time) *telebot.Message {
	f.msgCounter++
	user := f.CreateTestUser(f.userCounter)
	chat := f.CreateTestChat(f.chatCounter, telebot.ChatPrivate)

	return &telebot.Message{
		ID:       int(f.msgCounter),
		Text:     text,
		Sender:   user,
		Chat:     chat,
		Unixtime: timestamp.Unix(),
	}
}

// Preset message scenarios

// CreateWelcomeMessage creates a welcome message for new users
func (f *MessageFactory) CreateWelcomeMessage(username string) *telebot.Message {
	text := fmt.Sprintf("Hello @%s! Welcome to the bot!", username)
	return f.CreateMentionMessage(text, username)
}

// CreateHelpMessage creates a help command message
func (f *MessageFactory) CreateHelpMessage() *telebot.Message {
	return f.CreateCommandMessage("help", "")
}

// CreateStartMessage creates a start command message
func (f *MessageFactory) CreateStartMessage() *telebot.Message {
	return f.CreateCommandMessage("start", "")
}

// CreateStatusMessage creates a status command message
func (f *MessageFactory) CreateStatusMessage() *telebot.Message {
	return f.CreateCommandMessage("status", "")
}

// Reset counters
func (f *MessageFactory) ResetCounters() {
	f.userCounter = 1000
	f.chatCounter = 2000
	f.msgCounter = 3000
}

// Get counters
func (f *MessageFactory) GetCounters() (users, chats, messages int64) {
	return f.userCounter, f.chatCounter, f.msgCounter
}
