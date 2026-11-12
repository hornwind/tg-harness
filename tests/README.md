# Core Business Logic Tests

This directory contains comprehensive test coverage for the OpenAI Telegram Bot's core business logic handlers, addressing the critical gaps identified in the Speckit Analysis Report.

## Overview

The test suite focuses on testing the three main handlers that deliver value to users:
- `aiStoreHandler` - Message storage handler
- `aiReplyHandler` - Reply message handler
- `aiNewGroupHandler` - New group handler

## Test Structure

```
tests/
├── unit/                          # Unit tests with mocks
│   ├── handlers_test.go           # Handler unit tests (US1)
│   ├── mocks/                     # Mock implementations
│   │   ├── telegram_mock.go       # Telegram API mocks (T006)
│   │   ├── openai_mock.go         # OpenAI API mocks (T007)
│   │   ├── queue_mock.go          # Queue system mocks (T008)
│   │   └── repository_mock.go     # Repository mocks (T009)
│   ├── factories/                 # Test data factories
│   │   └── message_factory.go     # Message factory (T010)
│   └── errors/                    # Error simulation
│       ├── error_factory.go       # Error factory (T011)
│       └── error_scenarios_test.go # Error scenarios (US3)
├── integration/                   # End-to-end integration tests
│   ├── message_flow_test.go       # Complete message flow (US2)
│   └── database_test.go           # Database integration (T023)
├── concurrent/                    # Concurrent processing tests
│   └── handler_test.go           # Concurrent processing (US4)
├── test_helpers.go               # Shared utilities (T012)
├── test_config.go               # Test configurations
└── README.md                    # This documentation (T042)
```

## Running Tests

### Quick Start

```bash
# Run all unit tests
make test-unit

# Run integration tests
make test-integration

# Run concurrent tests with race detection
make test-concurrent

# Run full test suite
make test-all

# Run tests with race detection
make test-race
```

### Individual Test Categories

```bash
# Unit tests only
go test ./tests/unit/... -v

# Integration tests only
go test ./tests/integration/... -v -tags=integration

# Concurrent tests only
go test ./tests/concurrent/... -v -race

# Performance benchmarks
make test-benchmark
```

### Coverage Reports

```bash
# Generate coverage report
make coverage

# Unit test coverage only
make coverage-unit

# Integration test coverage only
make coverage-integration

# View coverage summary
make coverage-summary
```

## Test Configuration

The test suite uses different configurations for different test types:

- **Unit Tests**: Use mocks, in-memory database, fast execution
- **Integration Tests**: Real database with temporary files, mock external APIs
- **Concurrent Tests**: Thread-safe mocks, race detection enabled
- **Performance Tests**: Minimal logging, optimized for benchmarking

See `test_config.go` for configuration details.

## Mock Implementations

### Telegram Bot Mock
- Location: `tests/unit/mocks/telegram_mock.go`
- Implements: MockTelebotContext interface
- Features: Message simulation, response capture, error injection

### OpenAI Backend Mock
- Location: `tests/unit/mocks/openai_mock.go`
- Implements: MockOpenAIBackend interface
- Features: Response configuration, delay simulation, error scenarios

### Queue System Mock
- Location: `tests/unit/mocks/queue_mock.go`
- Implements: MockQueueIntegration interface
- Features: Queue capacity control, message tracking, error simulation

### Repository Mock
- Location: `tests/unit/mocks/repository_mock.go`
- Implements: MockRepository interface
- Features: Data storage simulation, operation tracking, error injection

## Test Data Factories

The test suite uses factory patterns to create realistic test data:

### Message Factory
- Location: `tests/unit/factories/message_factory.go`
- Purpose: Creates test messages with realistic data
- Features: Different message types, user simulation, chat variations

### Error Factory
- Location: `tests/unit/errors/error_factory.go`
- Purpose: Creates various error scenarios
- Features: Network errors, API errors, system errors, custom errors

## User Stories Coverage

### US1: Handler Unit Tests (T013-T019)
**Goal**: Comprehensive unit tests for message handlers with >90% coverage

**What's tested**:
- All three main handlers (aiStoreHandler, aiReplyHandler, aiNewGroupHandler)
- Input validation and processing
- Error handling and edge cases
- External dependency interactions
- Performance benchmarks

**Files**:
- `tests/unit/handlers_test.go` - Main handler tests
- `internal/tgrouter/handler_*_test.go` - Specific handler tests

### US2: Integration Test Coverage (T020-T026)
**Goal**: End-to-end testing of complete message flows

**What's tested**:
- Complete message processing pipeline
- Database integration with bbolt
- Queue system integration
- Configuration loading and validation
- AI backend integration with mocks

**Files**:
- `tests/integration/message_flow_test.go` - End-to-end flow tests
- `tests/integration/database_test.go` - Database integration tests

### US3: Error Scenario Validation (T027-T033)
**Goal**: Comprehensive testing of error handling and graceful degradation

**What's tested**:
- OpenAI API failure scenarios (rate limits, outages, invalid responses)
- Telegram API failures (message sending failures)
- Database connection failures
- Configuration error handling
- Timeout and retry behavior
- Graceful degradation and recovery

**Files**:
- `tests/unit/errors/error_scenarios_test.go` - Error scenario tests

### US4: Performance Under Load (T034-T040)
**Goal**: Concurrent processing tests and performance validation

**What's tested**:
- Simultaneous message processing
- Race condition detection with `go test -race`
- Worker pool behavior under load
- Performance benchmarks for handler response times
- Queue capacity and throughput tests
- Concurrent processing stability

**Files**:
- `tests/concurrent/handler_test.go` - Concurrent processing tests

## Performance Targets

- **Handler Response Time**: <100ms (target), <200ms (acceptable)
- **Test Feedback Loop**: <5 seconds for unit test suite
- **Concurrent Processing**: No race conditions detected
- **Memory Usage**: Within acceptable limits for load testing

## Coverage Targets

- **Handler Package**: >90% line coverage
- **Service Package**: >85% line coverage
- **Overall Project**: >70% coverage
- **Critical Paths**: 100% coverage

## Error Scenarios Tested

### External Service Failures
- OpenAI API rate limits and timeouts
- Telegram API send failures
- Network connectivity issues
- Invalid API responses

### System Failures
- Database connection issues
- Queue system failures
- Configuration errors
- Memory pressure scenarios

### Edge Cases
- Empty or invalid messages
- Extremely long messages
- Special characters and encoding
- Concurrent access conflicts

## Best Practices

### Test Organization
- Each test focuses on a single behavior
- Table-driven tests for multiple scenarios
- Clear, descriptive test names
- Proper setup and cleanup

### Mock Usage
- Mock only external dependencies
- Keep mocks simple and focused
- Use dependency injection patterns
- Test both success and failure paths

### Data Management
- Use factory patterns for test data
- Isolate test data between test runs
- Clean up resources properly
- Use temporary directories for file-based tests

### Performance Testing
- Use Go's built-in benchmarking
- Include performance targets in tests
- Profile memory and CPU usage
- Monitor for regressions

## CI/CD Integration

The test suite is designed for CI/CD integration:

### GitHub Actions Example
```yaml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    - uses: actions/setup-go@v3
      with:
        go-version: 1.26
    - run: make ci-test
```

### CI Test Commands
```bash
# Fast CI tests (skip benchmarks)
make ci-test-fast

# Full CI test suite
make ci-test
```

## Troubleshooting

### Common Issues

1. **Race Detection Failures**
   ```bash
   # Run with race detection to identify issues
   go test ./... -race -v
   ```

2. **Timeout Issues**
   ```bash
   # Increase test timeout
   go test ./... -v -timeout=10m
   ```

3. **Database Issues**
   ```bash
   # Clear temporary databases
   rm -rf /tmp/test-*
   ```

### Debug Mode

Enable debug logging for troubleshooting:
```bash
LOG_LEVEL=debug go test ./tests/unit/... -v
```

### Single Test Debugging

Run a specific test for debugging:
```bash
go test ./tests/unit -v -run TestSpecificFunction
```

## Contributing

When adding new tests:

1. Follow existing patterns and conventions
2. Use appropriate mock implementations
3. Include both positive and negative test cases
4. Add coverage for new error scenarios
5. Update documentation as needed
6. Ensure tests pass in all environments

## Resources

- [Go Testing Documentation](https://golang.org/pkg/testing/)
- [Testify Documentation](https://github.com/stretchr/testify)
- [Effective Go Testing](https://golang.org/doc/testing)
- [Go Race Detector](https://golang.org/doc/articles/race_detector.html)

## Support

For questions about the test suite:
1. Check existing test files for examples
2. Review the contracts in `specs/003-core-business-logic-tests/contracts/`
3. Consult the implementation plan in `specs/003-core-business-logic-tests/plan.md`
4. Check the project issue tracker for known issues

This comprehensive test suite provides a solid foundation for ensuring the reliability and correctness of the OpenAI Telegram Bot's core business logic handlers.

## Standalone live verification: graphtools-e2e

`tests/graphtools-e2e/` is a standalone Go command (`package main`), not a test
suite: `go test ./...` never runs it. It drives all nine graphtools tools
through their real `Call` entry point against a fresh Memgraph container and
the real model, embedder, and reranker, and writes a committed evidence record
per run under `features/graphtools-testsuite/evidence/`.

Run it through the Makefile target that owns the container lifecycle:

    make graphtools-e2e

The full runbook (prerequisites, options, artifact layout, verdict tiers,
wall-time budget, stale-container recovery) is `tests/graphtools-e2e/README.md`.
Its offline glue unit tests run with `go test -race -count=1 ./tests/graphtools-e2e/`.
