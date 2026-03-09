# Models Package

## ⚠️ CRITICAL WARNING - MODIFICATIONS STRICTLY PROHIBITED

This package contains the **core data structures and interfaces** that form the foundation of the entire application architecture. The models defined here are used throughout the system and any changes can have cascading effects across multiple components.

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

### STRICTLY PROHIBITED WITHOUT:
1. **Full architectural review** - Must be approved by system architects
2. **Impact analysis** - Comprehensive analysis of all affected components
3. **Test coverage** - Updated tests for all dependent systems
4. **Migration plan** - Strategy for existing data and configurations

### ALTERNATIVE APPROACHES:
- **Extension** - Create new packages that extend these interfaces
- **Composition** - Use composition patterns instead of modification
- **Adapters** - Implement adapter patterns for new data structures
- **Decorators** - Use decorator patterns to add functionality

## Violation Consequences

Modifying this package without proper review may result in:
- **Data corruption** or loss of conversation history
- **System instability** and application crashes
- **Breaking changes** in API contracts
- **Context loss** affecting AI conversations
- **Message processing** failures across the system

## Contact

If you believe modifications to this package are necessary:
1. Contact the system architecture team
2. Submit a detailed proposal with impact analysis
3. Wait for approval before making any changes

## Version History

This package has been stable since the architectural refactoring that introduced:
- Neural backend architecture
- Queue pool system
- Centralized configuration management

Any version changes must follow the strict modification policy outlined above.