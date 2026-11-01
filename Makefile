# OpenAI Telegram Bot Makefile
# Includes comprehensive test targets for core business logic

.PHONY: help build test test-unit test-integration test-concurrent test-all test-race test-benchmark fuzz coverage clean lint run

# Default target
help: ## Show this help message
	@echo "OpenAI Telegram Bot - Development Commands"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# Build targets
build: ## Build the application
	@echo "Building OpenAI Telegram Bot..."
	go build -o bin/openai-tgbot ./cmd/main.go

build-debug: ## Build the application with debug symbols
	@echo "Building OpenAI Telegram Bot (debug)..."
	go build -gcflags="all=-N -l" -o bin/openai-tgbot-debug ./cmd/main.go

# Test targets
test: test-unit ## Run unit tests (default)

test-unit: ## Run unit tests
	@echo "Running unit tests..."
	go test ./tests/unit/... -v -timeout=60s

test-unit-race: ## Run unit tests with race detection
	@echo "Running unit tests with race detection..."
	go test ./tests/unit/... -v -race -timeout=120s

test-unit-coverage: ## Run unit tests with coverage
	@echo "Running unit tests with coverage..."
	go test ./tests/unit/... -v -coverprofile=coverage-unit.out -timeout=60s
	go tool cover -html=coverage-unit.out -o coverage-unit.html
	@echo "Coverage report generated: coverage-unit.html"

test-integration: ## Run integration tests
	@echo "Running integration tests..."
	go test ./tests/integration/... -v -tags=integration -timeout=300s

test-integration-race: ## Run integration tests with race detection
	@echo "Running integration tests with race detection..."
	go test ./tests/integration/... -v -race -tags=integration -timeout=400s

test-concurrent: ## Run concurrent tests
	@echo "Running concurrent tests..."
	go test ./tests/concurrent/... -v -race -timeout=600s

test-concurrent-stress: ## Run concurrent stress tests
	@echo "Running concurrent stress tests..."
	go test ./tests/concurrent/... -v -race -count=5 -timeout=900s

test-all: ## Run all tests
	@echo "Running all test suites..."
	@echo "=== Unit Tests ==="
	$(MAKE) test-unit
	@echo "=== Integration Tests ==="
	$(MAKE) test-integration
	@echo "=== Concurrent Tests ==="
	$(MAKE) test-concurrent

test-race: ## Run all tests with race detection
	@echo "Running all tests with race detection..."
	@echo "=== Unit Tests (Race) ==="
	$(MAKE) test-unit-race
	@echo "=== Integration Tests (Race) ==="
	$(MAKE) test-integration-race
	@echo "=== Concurrent Tests (Race) ==="
	$(MAKE) test-concurrent

test-benchmark: ## Run performance benchmarks
	@echo "Running performance benchmarks..."
	go test ./... -bench=. -benchmem -run=^$$ -timeout=300s

test-benchmark-cpu: ## Run benchmarks with CPU profiling
	@echo "Running benchmarks with CPU profiling..."
	go test ./... -bench=. -benchmem -cpuprofile=cpu.prof -run=^$$ -timeout=300s
	@echo "CPU profile generated: cpu.prof"

test-benchmark-memory: ## Run benchmarks with memory profiling
	@echo "Running benchmarks with memory profiling..."
	go test ./... -bench=. -benchmem -memprofile=mem.prof -run=^$$ -timeout=300s
	@echo "Memory profile generated: mem.prof"

# Fuzz targets
# The trailing 2>&1 also forces make to route the line through the shell:
# make's optimized direct exec of the go binary fails with permission
# denied under WSL2, while shell-mediated exec works.
fuzz: ## Run the graphmemory boundary fuzz targets briefly (seed corpora also run in normal test mode)
	@echo "Running fuzz targets briefly..."
	go test -run '^FuzzToParam$$' -fuzz='^FuzzToParam$$' -fuzztime=5s ./internal/graphmemory/driver/ 2>&1
	go test -run '^FuzzToParamComposite$$' -fuzz='^FuzzToParamComposite$$' -fuzztime=5s ./internal/graphmemory/driver/ 2>&1
	go test -run '^FuzzAssertLabel$$' -fuzz='^FuzzAssertLabel$$' -fuzztime=5s ./internal/graphmemory/driver/ 2>&1
	go test -run '^FuzzValidateLabel$$' -fuzz='^FuzzValidateLabel$$' -fuzztime=5s ./internal/graphmemory/models/ 2>&1
	go test -run '^FuzzValidateGroupID$$' -fuzz='^FuzzValidateGroupID$$' -fuzztime=5s ./internal/graphmemory/models/ 2>&1

# Coverage targets
coverage: ## Generate comprehensive coverage report
	@echo "Generating comprehensive coverage report..."
	go test ./... -v -coverprofile=coverage-all.out -timeout=300s
	go tool cover -html=coverage-all.out -o coverage-all.html
	@echo "Comprehensive coverage report generated: coverage-all.html"

coverage-unit: test-unit-coverage ## Generate unit test coverage (alias)

coverage-integration: ## Generate integration test coverage
	@echo "Generating integration test coverage..."
	go test ./tests/integration/... -v -tags=integration -coverprofile=coverage-integration.out -timeout=300s
	go tool cover -html=coverage-integration.out -o coverage-integration.html
	@echo "Integration coverage report generated: coverage-integration.html"

coverage-summary: ## Show coverage summary
	@echo "Coverage Summary:"
	@echo "================"
	@if [ -f coverage-all.out ]; then \
		echo "Overall Coverage:"; \
		go tool cover -func=coverage-all.out | grep total; \
	fi
	@if [ -f coverage-unit.out ]; then \
		echo "Unit Test Coverage:"; \
		go tool cover -func=coverage-unit.out | grep total; \
	fi
	@if [ -f coverage-integration.out ]; then \
		echo "Integration Test Coverage:"; \
		go tool cover -func=coverage-integration.out | grep total; \
	fi

# CI targets
ci-test: ## Run CI test suite
	@echo "Running CI test suite..."
	$(MAKE) test-all
	$(MAKE) test-race
	$(MAKE) test-benchmark
	$(MAKE) coverage

ci-test-fast: ## Run fast CI tests (skip benchmarks and stress tests)
	@echo "Running fast CI tests..."
	$(MAKE) test-unit-race
	$(MAKE) test-integration
	$(MAKE) test-concurrent

# Development targets
run: ## Run the application
	@echo "Running OpenAI Telegram Bot..."
	go run ./cmd/main.go

run-debug: ## Run the application with debug logging
	@echo "Running OpenAI Telegram Bot (debug mode)..."
	LOG_LEVEL=debug go run ./cmd/main.go

dev-setup: ## Setup development environment
	@echo "Setting up development environment..."
	go mod download
	go mod tidy
	go install github.com/golangci/golangci-lint/cmd/golangci-lint@latest

# Quality targets
lint: ## Run linter
	@echo "Running linter..."
	golangci-lint run

fmt: ## Format Go code
	@echo "Formatting Go code..."
	go fmt ./...

vet: ## Run go vet
	@echo "Running go vet..."
	go vet ./...

check: fmt vet lint ## Run all code quality checks

# Clean targets
clean: ## Clean build artifacts
	@echo "Cleaning build artifacts..."
	rm -rf bin/
	rm -f *.prof
	rm -f coverage*.out
	rm -f coverage*.html
	rm -f /tmp/test-*
	go clean -testcache

clean-test: clean ## Clean test artifacts (alias)
clean-all: clean ## Clean all artifacts (alias)

# Development helper targets
test-watch: ## Watch files and run tests (requires entr)
	@echo "Watching for changes and running tests..."
	find . -name "*.go" | entr -r make test-unit

test-handler: ## Run handler-specific tests
	@echo "Running handler tests..."
	go test ./tests/unit -v -run "TestHandler" -timeout=60s

test-queue: ## Run queue-specific tests
	@echo "Running queue tests..."
	go test ./tests/unit -v -run "TestQueue" -timeout=60s

test-error: ## Run error scenario tests
	@echo "Running error scenario tests..."
	go test ./tests/unit -v -run "TestError" -timeout=60s

# Database test helpers
test-db-setup: ## Setup test database
	@echo "Setting up test database..."
	mkdir -p /tmp/openai-tgbot-test
	@echo "Test database directory created: /tmp/openai-tgbot-test"

test-db-cleanup: ## Cleanup test database
	@echo "Cleaning up test database..."
	rm -rf /tmp/openai-tgbot-test

# Performance targets
profile-cpu: ## Generate CPU profile for main application
	@echo "Generating CPU profile..."
	go build -o bin/openai-tgbot ./cmd/main.go
	./bin/openai-tgbot -cpuprofile=cpu.prof &
	@echo "CPU profiling started. Stop the application and run 'go tool pprof cpu.prof'"

profile-memory: ## Generate memory profile for main application
	@echo "Generating memory profile..."
	go build -o bin/openai-tgbot ./cmd/main.go
	./bin/openai-tgbot -memprofile=mem.prof &
	@echo "Memory profiling started. Stop the application and run 'go tool pprof mem.prof'"

# Documentation targets
doc-test: ## Generate test documentation
	@echo "Generating test documentation..."
	@if [ ! -f tests/README.md ]; then \
		echo "Creating test documentation..."; \
		touch tests/README.md; \
	fi
	@echo "Test documentation template created in tests/README.md"

# Quick development targets
quick-test: ## Quick test run for development
	@echo "Quick test run..."
	go test ./tests/unit/... -v -short -timeout=30s

quick-test-race: ## Quick test with race detection
	@echo "Quick test run with race detection..."
	go test ./tests/unit/... -v -short -race -timeout=60s

# Default help target for when no arguments are provided
.DEFAULT_GOAL := help