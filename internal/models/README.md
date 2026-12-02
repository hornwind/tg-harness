# Models Package

This package defines shared data structures and interfaces used across the application.

## Architecture Impact

The models package is consumed by:

- **AI Backends** (`internal/ai/`) - Neural processing and language model integration
- **Queue Pool** (`internal/queuepool/`) - Message transport and chat management
- **Repository** (`internal/repository/bboltstor/`) - Data persistence and context storage
- **Telegram Router** (`internal/tgrouter/`) - Message routing and handling
- **Configuration** (`pkg/config/`) - System configuration and validation

## Key Components

### Core Interfaces
- `Repository` - Data storage abstraction layer
- `ContextBucket` - Conversation context management

### Data Structures
- `Message` - Core message structure with metadata
- `Carriage` - Message transport container

## Modification Policy

Changes are allowed when necessary for the task. Before editing, explain the proposed
change, why it is needed, affected callers, and compatibility implications (including
persisted data where relevant), then obtain explicit user approval. Approval already
given for the same scope does not need to be requested again.

Make the smallest sufficient change and run the affected checks. Plan migrations only
when the change requires them.
