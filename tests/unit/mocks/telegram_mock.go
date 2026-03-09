package mocks

import (
	"sync"
	"time"

	"gopkg.in/telebot.v4"
)

// MockTelebotContext provides a mock implementation of Telegram bot context for testing
// Implements MockTelebotContext interface from contracts/test-interfaces.md
type MockTelebotContext struct {
	mu sync.RWMutex

	// Core bot and context
	bot    *telebot.Bot
	update telebot.Update

	// Message data
	message *telebot.Message
	sender  *telebot.User
	chat    *telebot.Chat

	// Response tracking
	sentMessages      []MockSentMessage
	replyMessages     []MockSentMessage
	forwardedMessages []MockSentMessage

	// Context storage
	contextData map[string]interface{}

	// Mock control
	nextError    error
	sendError    error
	replyError   error
	forwardError error
	errorCount   int
	maxErrors    int

	// Configuration
	autoReply bool
	replyText string
}

// MockSentMessage represents a message sent through the mock
type MockSentMessage struct {
	Content   interface{}
	Options   []interface{}
	Recipient telebot.Recipient
	Timestamp time.Time
	Type      string // "send", "reply", "forward"
}

// NewMockTelebotContext creates a new mock Telegram bot context
func NewMockTelebotContext() *MockTelebotContext {
	return &MockTelebotContext{
		sentMessages:      make([]MockSentMessage, 0),
		replyMessages:     make([]MockSentMessage, 0),
		forwardedMessages: make([]MockSentMessage, 0),
		contextData:       make(map[string]interface{}),
		errorCount:        0,
		maxErrors:         0,
		autoReply:         false,
	}
}

// Message returns the current message
func (m *MockTelebotContext) Message() *telebot.Message {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.message
}

// SetMessage sets the current message for testing
func (m *MockTelebotContext) SetMessage(msg *telebot.Message) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.message = msg
	if msg != nil {
		m.sender = msg.Sender
		m.chat = msg.Chat
	}
}

// Sender returns the message sender
func (m *MockTelebotContext) Sender() *telebot.User {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.sender
}

// SetSender sets the message sender for testing
func (m *MockTelebotContext) SetSender(user *telebot.User) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.sender = user
	if m.message != nil {
		m.message.Sender = user
	}
}

// Chat returns the message chat
func (m *MockTelebotContext) Chat() *telebot.Chat {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.chat
}

// SetChat sets the message chat for testing
func (m *MockTelebotContext) SetChat(chat *telebot.Chat) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.chat = chat
	if m.message != nil {
		m.message.Chat = chat
	}
}

// Send simulates sending a message
func (m *MockTelebotContext) Send(what interface{}, opts ...interface{}) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.shouldError() {
		return m.sendError
	}

	sentMsg := MockSentMessage{
		Content:   what,
		Options:   opts,
		Recipient: m.chat,
		Timestamp: time.Now(),
		Type:      "send",
	}

	m.sentMessages = append(m.sentMessages, sentMsg)

	// Auto-reply functionality
	if m.autoReply && m.replyText != "" {
		replyMsg := MockSentMessage{
			Content:   m.replyText,
			Options:   opts,
			Recipient: m.chat,
			Timestamp: time.Now().Add(10 * time.Millisecond),
			Type:      "auto_reply",
		}
		m.sentMessages = append(m.sentMessages, replyMsg)
	}

	return nil
}

// Reply simulates replying to a message
func (m *MockTelebotContext) Reply(what interface{}, opts ...interface{}) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.shouldError() {
		return m.replyError
	}

	replyMsg := MockSentMessage{
		Content:   what,
		Options:   opts,
		Recipient: m.chat,
		Timestamp: time.Now(),
		Type:      "reply",
	}

	m.replyMessages = append(m.replyMessages, replyMsg)
	return nil
}

// Forward simulates forwarding a message
func (m *MockTelebotContext) Forward(to telebot.Recipient, what interface{}, opts ...interface{}) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.shouldError() {
		return m.forwardError
	}

	forwardMsg := MockSentMessage{
		Content:   what,
		Options:   opts,
		Recipient: to,
		Timestamp: time.Now(),
		Type:      "forward",
	}

	m.forwardedMessages = append(m.forwardedMessages, forwardMsg)
	return nil
}

// Get retrieves a value from context storage
func (m *MockTelebotContext) Get(key string) interface{} {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.contextData[key]
}

// Set stores a value in context storage
func (m *MockTelebotContext) Set(key string, value interface{}) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.contextData[key] = value
}

// Mock control methods

// SetError sets the next error to return
func (m *MockTelebotContext) SetError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.nextError = err
}

// SetSendError sets error for Send operations
func (m *MockTelebotContext) SetSendError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.sendError = err
}

// SetReplyError sets error for Reply operations
func (m *MockTelebotContext) SetReplyError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.replyError = err
}

// SetForwardError sets error for Forward operations
func (m *MockTelebotContext) SetForwardError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.forwardError = err
}

// SetErrorCount sets the number of times to return an error
func (m *MockTelebotContext) SetErrorCount(count int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.maxErrors = count
	m.errorCount = 0
}

// shouldError determines if an error should be returned
func (m *MockTelebotContext) shouldError() bool {
	if m.maxErrors > 0 && m.errorCount < m.maxErrors {
		m.errorCount++
		return true
	}
	return m.nextError != nil
}

// GetSentMessages returns all sent messages
func (m *MockTelebotContext) GetSentMessages() []MockSentMessage {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Combine all message types
	allMessages := make([]MockSentMessage, 0)
	allMessages = append(allMessages, m.sentMessages...)
	allMessages = append(allMessages, m.replyMessages...)
	allMessages = append(allMessages, m.forwardedMessages...)

	return allMessages
}

// GetSentMessagesByType returns sent messages by type
func (m *MockTelebotContext) GetSentMessagesByType(msgType string) []MockSentMessage {
	m.mu.RLock()
	defer m.mu.RUnlock()

	switch msgType {
	case "send":
		return m.sentMessages
	case "reply":
		return m.replyMessages
	case "forward":
		return m.forwardedMessages
	default:
		return m.GetSentMessages()
	}
}

// ClearSentMessages clears all sent messages
func (m *MockTelebotContext) ClearSentMessages() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.sentMessages = m.sentMessages[:0]
	m.replyMessages = m.replyMessages[:0]
	m.forwardedMessages = m.forwardedMessages[:0]
}

// ClearContext clears all context data
func (m *MockTelebotContext) ClearContext() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.contextData = make(map[string]interface{})
}

// SetAutoReply configures automatic replies
func (m *MockTelebotContext) SetAutoReply(enabled bool, replyText string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.autoReply = enabled
	m.replyText = replyText
}

// GetMessageCount returns the number of messages of each type
func (m *MockTelebotContext) GetMessageCount() (send, reply, forward int) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return len(m.sentMessages), len(m.replyMessages), len(m.forwardedMessages)
}

// GetLastMessage returns the last sent message of any type
func (m *MockTelebotContext) GetLastMessage() *MockSentMessage {
	m.mu.RLock()
	defer m.mu.RUnlock()

	allMessages := m.GetSentMessages()
	if len(allMessages) == 0 {
		return nil
	}
	return &allMessages[len(allMessages)-1]
}

// GetLastMessageOfType returns the last sent message of a specific type
func (m *MockTelebotContext) GetLastMessageOfType(msgType string) *MockSentMessage {
	m.mu.RLock()
	defer m.mu.RUnlock()

	var messages []MockSentMessage
	switch msgType {
	case "send":
		messages = m.sentMessages
	case "reply":
		messages = m.replyMessages
	case "forward":
		messages = m.forwardedMessages
	default:
		return nil
	}

	if len(messages) == 0 {
		return nil
	}
	return &messages[len(messages)-1]
}

// AssertMessageSent asserts that a message was sent with specific content
func (m *MockTelebotContext) AssertMessageSent(expectedContent interface{}) bool {
	messages := m.GetSentMessages()
	for _, msg := range messages {
		if msg.Content == expectedContent {
			return true
		}
	}
	return false
}

// AssertMessageSentOfType asserts that a message of specific type was sent
func (m *MockTelebotContext) AssertMessageSentOfType(msgType string, expectedContent interface{}) bool {
	messages := m.GetSentMessagesByType(msgType)
	for _, msg := range messages {
		if msg.Content == expectedContent {
			return true
		}
	}
	return false
}

// CreateTestMessage creates a test message with common fields
func CreateTestMessage(text string, userID int64, chatID int64) *telebot.Message {
	return &telebot.Message{
		ID:   123,
		Text: text,
		Sender: &telebot.User{
			ID:        userID,
			Username:  "testuser",
			FirstName: "Test",
			LastName:  "User",
		},
		Chat: &telebot.Chat{
			ID:   chatID,
			Type: telebot.ChatPrivate,
		},
	}
}

// CreateGroupMessage creates a test group message
func CreateGroupMessage(text string, userID int64, chatID int64, chatType telebot.ChatType) *telebot.Message {
	return &telebot.Message{
		ID:   124,
		Text: text,
		Sender: &telebot.User{
			ID:        userID,
			Username:  "testuser",
			FirstName: "Test",
			LastName:  "User",
		},
		Chat: &telebot.Chat{
			ID:    chatID,
			Type:  chatType,
			Title: "Test Group",
		},
	}
}

// CreateReplyMessage creates a test reply message
func CreateReplyMessage(text string, originalID int, userID int64, chatID int64) *telebot.Message {
	return &telebot.Message{
		ID:   125,
		Text: text,
		Sender: &telebot.User{
			ID:        userID,
			Username:  "testuser",
			FirstName: "Test",
			LastName:  "User",
		},
		Chat: &telebot.Chat{
			ID:   chatID,
			Type: telebot.ChatPrivate,
		},
		ReplyTo: &telebot.Message{
			ID: originalID,
		},
		Unixtime: time.Now().Unix(),
	}
}

// MockTelebotFactory provides factory methods for creating test Telegram contexts
type MockTelebotFactory struct{}

// NewMockTelebotFactory creates a new mock Telegram factory
func NewMockTelebotFactory() *MockTelebotFactory {
	return &MockTelebotFactory{}
}

// CreateBasicContext creates a basic mock context with a simple message
func (f *MockTelebotFactory) CreateBasicContext(text string) *MockTelebotContext {
	ctx := NewMockTelebotContext()
	msg := CreateTestMessage(text, 456, 789)
	ctx.SetMessage(msg)
	return ctx
}

// CreateGroupContext creates a mock context for group chat testing
func (f *MockTelebotFactory) CreateGroupContext(text string, chatType telebot.ChatType) *MockTelebotContext {
	ctx := NewMockTelebotContext()
	msg := CreateGroupMessage(text, 456, 789, chatType)
	ctx.SetMessage(msg)
	return ctx
}

// CreateReplyContext creates a mock context for reply testing
func (f *MockTelebotFactory) CreateReplyContext(text string, originalID int64) *MockTelebotContext {
	ctx := NewMockTelebotContext()
	msg := CreateReplyMessage(text, int(originalID), 456, 789)
	ctx.SetMessage(msg)
	return ctx
}

// CreateErrorContext creates a mock context that returns errors
func (f *MockTelebotFactory) CreateErrorContext(text string, err error) *MockTelebotContext {
	ctx := NewMockTelebotContext()
	msg := CreateTestMessage(text, 456, 789)
	ctx.SetMessage(msg)
	ctx.SetError(err)
	return ctx
}
