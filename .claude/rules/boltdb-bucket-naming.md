# BoltDB Bucket Naming Convention (CRITICAL)

**Chat buckets MUST use the EXACT Telegram ID as the bucket name - NO PREFIXES!**

```go
// CORRECT - Direct Telegram ID
bucketName := fmt.Sprintf("%d", chatID)  // "123456789"

// WRONG - Never add prefixes to chat buckets
bucketName := fmt.Sprintf("chat_%d", chatID)  // "chat_123456789" - FORBIDDEN!
bucketName := fmt.Sprintf("user_%d", chatID)  // "user_123456789" - FORBIDDEN!
```

**Why this matters:**
- All features (chat history, cron runs, context) share the SAME bucket namespace
- Using prefixes creates orphan buckets that break cross-feature compatibility
- Prefixes are ONLY allowed for NESTED buckets inside a chat bucket (e.g., `ctxA`, `ctxB`, `runs`)

**Example bucket structure:**
```
123456789/          <- Chat bucket = exact Telegram ID
├── ctxA/           <- Nested bucket (prefix OK inside)
├── ctxB/           <- Nested bucket (prefix OK inside)
└── runs/           <- Nested bucket (prefix OK inside)
```
