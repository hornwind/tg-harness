package bboltstor

import "errors"

// Error definitions for LangChainGo ChatMessageHistory implementation
var (
	// Input validation errors
	ErrInvalidInput       = errors.New("invalid input parameters")
	ErrInvalidChatID      = errors.New("chat ID must be positive")
	ErrEmptyMessage       = errors.New("message content cannot be empty")
	ErrInvalidMessageType = errors.New("unsupported message type")

	// Conversion errors
	ErrConversionFailed = errors.New("message type conversion failed")

	// Storage errors
	ErrStorageFailed       = errors.New("storage operation failed")
	ErrBucketNotFound      = errors.New("chat bucket not found")
	ErrTransactionFailed   = errors.New("transaction operation failed")
	ErrSerializationFailed = errors.New("message serialization failed")

	// Context errors
	ErrContextCancelled = errors.New("operation canceled")
	ErrContextTimeout   = errors.New("operation timeout exceeded")

	// Session management errors
	ErrSessionQuotaExceeded = errors.New("chat session quota exceeded")
	ErrMaxMessagesExceeded  = errors.New("maximum messages per session exceeded")
)
