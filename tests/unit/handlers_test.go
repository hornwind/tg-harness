package unit

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/tests"
	"github.com/hornwind/tg-harness/tests/unit/errors"
	"github.com/hornwind/tg-harness/tests/unit/factories"
	"github.com/hornwind/tg-harness/tests/unit/mocks"
	"github.com/stretchr/testify/assert"
	"go.uber.org/zap"
	"gopkg.in/telebot.v4"
)

// TestHandlerContext provides the complete testing environment for handlers
type TestHandlerContext struct {
	T              *testing.T
	Ctx            context.Context
	Logger         *zap.Logger
	Config         *tests.TestConfig
	MessageFactory *factories.MessageFactory
	ErrorFactory   *errors.ErrorFactory
	MockTelegram   *mocks.MockTelebotContext
	MockQueue      *mocks.MockQueueIntegration
	MockBackend    *mocks.MockOpenAIBackend
	MockRepository *mocks.MockRepository
	// No direct QueueIntegration in telebot package
	CleanupFuncs []func()
}

// NewTestHandlerContext creates a new handler test context
func NewTestHandlerContext(t *testing.T) *TestHandlerContext {
	config := tests.GetUnitTestConfig()
	helper := tests.NewTestHelper(t, config)

	ctx := &TestHandlerContext{
		T:              t,
		Ctx:            helper.CreateTestContext(),
		Logger:         helper.CreateTestLogger(config.LogLevel),
		Config:         config,
		MessageFactory: factories.NewMessageFactory(),
		ErrorFactory:   errors.NewErrorFactory(),
		CleanupFuncs:   make([]func(), 0),
	}

	// Setup mocks
	ctx.MockTelegram = mocks.NewMockTelebotContext()
	ctx.MockQueue = mocks.NewMockQueueIntegration()
	ctx.MockBackend = mocks.NewMockOpenAIBackend()
	ctx.MockRepository = mocks.NewMockRepository()

	// Register cleanup
	t.Cleanup(ctx.Cleanup)

	return ctx
}

// Cleanup runs all registered cleanup functions
func (h *TestHandlerContext) Cleanup() {
	for i := len(h.CleanupFuncs) - 1; i >= 0; i-- {
		h.CleanupFuncs[i]()
	}
	h.CleanupFuncs = h.CleanupFuncs[:0]

	// Clean up mocks
	if h.MockTelegram != nil {
		h.MockTelegram.ClearSentMessages()
		h.MockTelegram.ClearContext()
	}
	if h.MockQueue != nil {
		h.MockQueue.ClearAllQueues()
	}
	if h.MockBackend != nil {
		h.MockBackend.ClearCallHistory()
	}
	if h.MockRepository != nil {
		h.MockRepository.ClearAll()
	}
}

// AddCleanup registers a cleanup function
func (h *TestHandlerContext) AddCleanup(cleanup func()) {
	h.CleanupFuncs = append(h.CleanupFuncs, cleanup)
}

// CreateTestMessage creates a simple test message
func (h *TestHandlerContext) CreateTestMessage(text string, chatType telebot.ChatType) *telebot.Message {
	switch chatType {
	case telebot.ChatPrivate:
		return h.MessageFactory.CreateTextMessage(text)
	case telebot.ChatGroup, telebot.ChatSuperGroup:
		return h.MessageFactory.CreateGroupMessage(text, chatType)
	default:
		return h.MessageFactory.CreateTextMessage(text)
	}
}

// TestQueueIntegration tests basic queue functionality
func TestQueueIntegration(t *testing.T) {
	ctx := NewTestHandlerContext(t)

	// Setup mock queue capacity
	ctx.MockQueue.SetQueueCapacity(12345, 10)

	// Create a test message
	msg := ctx.CreateTestMessage("Hello bot", telebot.ChatPrivate)

	// Create carriage for queue submission
	carriage := &models.Carriage{
		ChatID:  msg.Chat.ID,
		MsgType: chatTypeToMsgType(msg.Chat.Type),
		Msg: &models.Message{
			ID:       msg.ID,
			Username: msg.Sender.Username,
			Role:     "user",
			Text:     msg.Text,
		},
	}

	// Test queue submission
	err := ctx.MockQueue.SendMessageToQueue(msg.Chat.ID, carriage)
	assert.NoError(t, err)

	// Verify message was submitted
	submissions := ctx.MockQueue.GetSubmittedMessages()
	assert.Len(t, submissions, 1)
	assert.True(t, submissions[0].Accepted)
	assert.Equal(t, carriage, submissions[0].Message)
}

// chatTypeToMsgType converts telebot.ChatType to models.MsgType
func chatTypeToMsgType(chatType telebot.ChatType) models.MsgType {
	switch chatType {
	case telebot.ChatPrivate:
		return models.MsgTypePrivate
	case telebot.ChatGroup:
		return models.MsgTypeGroup
	case telebot.ChatSuperGroup:
		return models.MsgTypeSupergroup
	case telebot.ChatChannel:
		return models.MsgTypeChannel
	default:
		return models.MsgTypePrivate
	}
}

// TestMessageCreation tests message factory functionality
func TestMessageCreation(t *testing.T) {
	ctx := NewTestHandlerContext(t)

	// Test basic text message
	textMsg := ctx.CreateTestMessage("Hello world", telebot.ChatPrivate)
	assert.NotNil(t, textMsg)
	assert.Equal(t, "Hello world", textMsg.Text)
	assert.NotNil(t, textMsg.Sender)
	assert.NotNil(t, textMsg.Chat)

	// Test group message
	groupMsg := ctx.CreateTestMessage("Hello group", telebot.ChatGroup)
	assert.NotNil(t, groupMsg)
	assert.Equal(t, "Hello group", groupMsg.Text)
	assert.Equal(t, telebot.ChatGroup, groupMsg.Chat.Type)

	// Test supergroup message
	superGroupMsg := ctx.CreateTestMessage("Hello supergroup", telebot.ChatSuperGroup)
	assert.NotNil(t, superGroupMsg)
	assert.Equal(t, "Hello supergroup", superGroupMsg.Text)
	assert.Equal(t, telebot.ChatSuperGroup, superGroupMsg.Chat.Type)
}

// TestErrorScenarios tests various error conditions
func TestErrorScenarios(t *testing.T) {
	ctx := NewTestHandlerContext(t)

	// Test basic error factory functionality
	timeoutErr := ctx.ErrorFactory.CreateTimeoutError()
	assert.Error(t, timeoutErr)
	assert.Contains(t, timeoutErr.Error(), "Timeout")

	connErr := ctx.ErrorFactory.CreateConnectionError()
	assert.Error(t, connErr)
	assert.Contains(t, connErr.Error(), "Connection")

	rateLimitErr := ctx.ErrorFactory.CreateRateLimitError()
	assert.Error(t, rateLimitErr)
	assert.Contains(t, rateLimitErr.Error(), "Rate limit")

	validationErr := ctx.ErrorFactory.CreateValidationError("Invalid input")
	assert.Error(t, validationErr)
	assert.Contains(t, validationErr.Error(), "Invalid input")
}

// TestMockTelegramContext tests Telegram mock functionality
func TestMockTelegramContext(t *testing.T) {
	ctx := NewTestHandlerContext(t)

	// Test message setting
	msg := ctx.CreateTestMessage("Test message", telebot.ChatPrivate)
	ctx.MockTelegram.SetMessage(msg)

	assert.Equal(t, msg, ctx.MockTelegram.Message())
	assert.Equal(t, msg.Sender, ctx.MockTelegram.Sender())
	assert.Equal(t, msg.Chat, ctx.MockTelegram.Chat())

	// Test sent messages tracking
	err := ctx.MockTelegram.Send("Test response")
	assert.NoError(t, err)

	sentMessages := ctx.MockTelegram.GetSentMessages()
	assert.Len(t, sentMessages, 1)
	assert.Equal(t, "Test response", sentMessages[0].Content)

	// Test cleanup
	ctx.MockTelegram.ClearSentMessages()
	sentMessages = ctx.MockTelegram.GetSentMessages()
	assert.Len(t, sentMessages, 0)
}

// TestMockOpenAIBackend tests OpenAI mock functionality
func TestMockOpenAIBackend(t *testing.T) {
	ctx := NewTestHandlerContext(t)

	// Test response setting
	ctx.MockBackend.SetResponse("Test AI response")

	// Create test messages for API call
	messages := []models.Message{
		{
			ID:       1,
			Username: "testuser",
			Role:     "user",
			Text:     "Hello",
		},
	}

	// Test chat completion
	response, err := ctx.MockBackend.ChatCompletion(ctx.Ctx, messages, nil)
	assert.NoError(t, err)
	assert.NotNil(t, response)
	assert.Equal(t, "Test AI response", response.Msg.Text)

	// Test call history
	callHistory := ctx.MockBackend.GetCallHistory()
	assert.Len(t, callHistory, 1)
	assert.Equal(t, "Test AI response", callHistory[0].Response.Msg.Text)
}

// TestMockRepository tests repository mock functionality
func TestMockRepository(t *testing.T) {
	ctx := NewTestHandlerContext(t)

	// Test data storage
	testData := []byte("test data")
	ctx.MockRepository.SetData("testbucket", "testkey", testData)

	// Test data retrieval
	retrievedData, err := ctx.MockRepository.Get("testbucket", "testkey")
	assert.NoError(t, err)
	assert.Equal(t, testData, retrievedData)

	// Test operation history
	operations := ctx.MockRepository.GetOperationHistory()
	assert.Len(t, operations, 1)
	assert.Equal(t, "GET", operations[0].Operation)
	assert.Equal(t, "testbucket", operations[0].Bucket)
	assert.Equal(t, "testkey", operations[0].Key)
}

// TestErrorFactory tests error creation functionality
func TestErrorFactory(t *testing.T) {
	ctx := NewTestHandlerContext(t)

	// Test timeout error
	timeoutErr := ctx.ErrorFactory.CreateTimeoutError()
	assert.Error(t, timeoutErr)
	assert.Contains(t, timeoutErr.Error(), "Timeout")

	// Test connection error
	connErr := ctx.ErrorFactory.CreateConnectionError()
	assert.Error(t, connErr)
	assert.Contains(t, connErr.Error(), "Connection")

	// Test rate limit error
	rateLimitErr := ctx.ErrorFactory.CreateRateLimitError()
	assert.Error(t, rateLimitErr)
	assert.Contains(t, rateLimitErr.Error(), "Rate limit")

	// Test validation error
	validationErr := ctx.ErrorFactory.CreateValidationError("Invalid input")
	assert.Error(t, validationErr)
	assert.Contains(t, validationErr.Error(), "Invalid input")
}

// TestSimpleMessageProcessing tests basic message processing workflow
func TestSimpleMessageProcessing(t *testing.T) {
	ctx := NewTestHandlerContext(t)

	// Setup queue
	ctx.MockQueue.SetQueueCapacity(12345, 10)

	// Create test message
	msg := ctx.CreateTestMessage("Hello bot", telebot.ChatPrivate)

	// Simulate message processing by creating carriage
	carriage := &models.Carriage{
		ChatID:  msg.Chat.ID,
		MsgType: chatTypeToMsgType(msg.Chat.Type),
		Msg: &models.Message{
			ID:       msg.ID,
			Username: msg.Sender.Username,
			Role:     "user",
			Text:     msg.Text,
		},
	}

	// Submit to queue (simulating handler behavior)
	err := ctx.MockQueue.SendMessageToQueue(msg.Chat.ID, carriage)
	assert.NoError(t, err)

	// Verify message was processed
	submissions := ctx.MockQueue.GetSubmittedMessages()
	assert.Len(t, submissions, 1)
	assert.True(t, submissions[0].Accepted)
	assert.Equal(t, carriage.ChatID, submissions[0].ChatID)
	assert.Equal(t, carriage.Msg.Username, submissions[0].Message.Msg.Username)
	assert.Equal(t, "Hello bot", submissions[0].Message.Msg.Text)
}
