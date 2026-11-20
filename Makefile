# OpenAI Telegram Bot Makefile
# Includes comprehensive test targets for core business logic

.PHONY: help build test test-unit test-integration test-concurrent test-all test-race test-benchmark fuzz coverage clean lint run graphmemory-acceptance graphmemory-acceptance-falkordb graphmemory-acceptance-falkordb-shared graphmemory-acceptance-memgraph graphmemory-acceptance-memgraph-shared graphmemory-acceptance-neo4j graphmemory-acceptance-neo4j-shared graphtools-e2e

# Pinned server image digests, copied verbatim from
# features/graphmemory-db-backends/evidence/pins.md. A server cannot report
# its image digest over the protocol, so the environment pair is the identity
# check; override only after that manifest changes.
GRAPHMEMORY_FALKORDB_DIGEST ?= sha256:725b74d400124862c9e0f318c56bfb3c55b97cd7f301d9dfe8685980fb3c8195
GRAPHMEMORY_MEMGRAPH_DIGEST ?= sha256:a732421217951066e42f5749111bc3d0c7b51b12c756be04850d4dafa84cc05e
GRAPHMEMORY_NEO4J_DIGEST ?= sha256:7dbd307cc8f35d6a061cf71659d3d8f783c3db9e8c2f5bb9d54f77921931952a

# Default target
help: ## Show this help message
	@echo "OpenAI Telegram Bot - Development Commands"
	@echo ""
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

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
fuzz: ## Run the graphmemory boundary fuzz targets briefly (driver/models seed corpora also run in normal test mode; the conformance targets need the matrix env)
	@echo "Running fuzz targets briefly..."
	go test -run '^FuzzToParam$$' -fuzz='^FuzzToParam$$' -fuzztime=5s ./internal/graphmemory/driver/ 2>&1
	go test -run '^FuzzToParamComposite$$' -fuzz='^FuzzToParamComposite$$' -fuzztime=5s ./internal/graphmemory/driver/ 2>&1
	go test -run '^FuzzAssertLabel$$' -fuzz='^FuzzAssertLabel$$' -fuzztime=5s ./internal/graphmemory/driver/ 2>&1
	go test -run '^FuzzValidateLabel$$' -fuzz='^FuzzValidateLabel$$' -fuzztime=5s ./internal/graphmemory/models/ 2>&1
	go test -run '^FuzzValidateGroupID$$' -fuzz='^FuzzValidateGroupID$$' -fuzztime=5s ./internal/graphmemory/models/ 2>&1
	# The conformance property targets need the pinned servers AND the matrix
	# environment exported into the make process (GRAPHMEMORY_ACCEPTANCE=1
	# plus every provider endpoint/digest pair). Without that environment
	# these three lines skip and execute nothing; this target does not set it
	# for you. The acceptance targets start and stop their own servers, so
	# bring up one pinned server yourself and export the same variables before
	# exploring the value domain here.
	go test -run '^FuzzValueRoundTrip$$' -fuzz='^FuzzValueRoundTrip$$' -fuzztime=5s ./internal/ai/graphwire/conformance/ 2>&1
	go test -run '^FuzzIntegerBoundaryRoundTrip$$' -fuzz='^FuzzIntegerBoundaryRoundTrip$$' -fuzztime=5s ./internal/ai/graphwire/conformance/ 2>&1
	go test -run '^FuzzArrayRoundTrip$$' -fuzz='^FuzzArrayRoundTrip$$' -fuzztime=5s ./internal/ai/graphwire/conformance/ 2>&1

# Live provider acceptance stages
#
# Every target here runs in the acceptance posture: each provider it selects
# must be configured and reachable or the run fails. One database server runs
# at a time: a per-provider target runs one stage against one provider, and
# the all-provider target brings each provider up, runs both of its stages,
# tears it down, and only then moves to the next provider.
graphmemory-acceptance: ## Run both live stages for all three providers, one server at a time
	@echo "Running the live acceptance stages sequentially; one database server at a time."
	docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile falkordb down -v
	docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile falkordb up -d
	-$(MAKE) graphmemory-acceptance-falkordb
	@if rg -q '"exit_code": 0' features/graphmemory-db-backends/evidence/live-matrix/stage1/falkordb/summary.json && ! rg -q '"outcome": "failed"' features/graphmemory-db-backends/evidence/live-matrix/stage1/falkordb/summary.json; then $(MAKE) graphmemory-acceptance-falkordb-shared; else echo "falkordb core failed: shared stage skipped, support withheld"; fi
	docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile falkordb down -v
	docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph up -d
	-$(MAKE) graphmemory-acceptance-memgraph
	@if rg -q '"exit_code": 0' features/graphmemory-db-backends/evidence/live-matrix/stage1/memgraph/summary.json && ! rg -q '"outcome": "failed"' features/graphmemory-db-backends/evidence/live-matrix/stage1/memgraph/summary.json; then $(MAKE) graphmemory-acceptance-memgraph-shared; else echo "memgraph core failed: shared stage skipped, support withheld"; fi
	docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph down -v
	docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile neo4j up -d
	-$(MAKE) graphmemory-acceptance-neo4j
	@if rg -q '"exit_code": 0' features/graphmemory-db-backends/evidence/live-matrix/stage1/neo4j/summary.json && ! rg -q '"outcome": "failed"' features/graphmemory-db-backends/evidence/live-matrix/stage1/neo4j/summary.json; then $(MAKE) graphmemory-acceptance-neo4j-shared; else echo "neo4j core failed: shared stage skipped, support withheld"; fi
	docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile neo4j down -v
	@! rg -q '"outcome": "failed"' features/graphmemory-db-backends/evidence/live-matrix/stage1 features/graphmemory-db-backends/evidence/live-matrix/stage2

graphmemory-acceptance-falkordb: ## Run the core stage against FalkorDB only
	@echo "Running the live FalkorDB core stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=core \
	GRAPHMEMORY_PROVIDERS=falkordb \
	GRAPHMEMORY_TEST_ADDR=127.0.0.1:6390 \
	GRAPHMEMORY_TEST_DIGEST=$(GRAPHMEMORY_FALKORDB_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(CURDIR)/features/graphmemory-db-backends/evidence/live-matrix/stage1 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

graphmemory-acceptance-falkordb-shared: ## Run the shared stage against FalkorDB only
	@echo "Running the live FalkorDB shared stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=shared \
	GRAPHMEMORY_PROVIDERS=falkordb \
	GRAPHMEMORY_TEST_ADDR=127.0.0.1:6390 \
	GRAPHMEMORY_TEST_DIGEST=$(GRAPHMEMORY_FALKORDB_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(CURDIR)/features/graphmemory-db-backends/evidence/live-matrix/stage2 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

graphmemory-acceptance-memgraph: ## Run the core stage against Memgraph only
	@echo "Running the live Memgraph core stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=core \
	GRAPHMEMORY_PROVIDERS=memgraph \
	GRAPHMEMORY_MEMGRAPH_URI=bolt://127.0.0.1:7687 \
	GRAPHMEMORY_MEMGRAPH_DIGEST=$(GRAPHMEMORY_MEMGRAPH_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(CURDIR)/features/graphmemory-db-backends/evidence/live-matrix/stage1 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

graphmemory-acceptance-memgraph-shared: ## Run the shared stage against Memgraph only
	@echo "Running the live Memgraph shared stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=shared \
	GRAPHMEMORY_PROVIDERS=memgraph \
	GRAPHMEMORY_MEMGRAPH_URI=bolt://127.0.0.1:7687 \
	GRAPHMEMORY_MEMGRAPH_DIGEST=$(GRAPHMEMORY_MEMGRAPH_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(CURDIR)/features/graphmemory-db-backends/evidence/live-matrix/stage2 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

graphmemory-acceptance-neo4j: ## Run the core stage against Neo4j only
	@echo "Running the live Neo4j core stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=core \
	GRAPHMEMORY_PROVIDERS=neo4j \
	GRAPHMEMORY_NEO4J_URI=bolt://127.0.0.1:7688 \
	GRAPHMEMORY_NEO4J_DIGEST=$(GRAPHMEMORY_NEO4J_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(CURDIR)/features/graphmemory-db-backends/evidence/live-matrix/stage1 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

graphmemory-acceptance-neo4j-shared: ## Run the shared stage against Neo4j only
	@echo "Running the live Neo4j shared stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=shared \
	GRAPHMEMORY_PROVIDERS=neo4j \
	GRAPHMEMORY_NEO4J_URI=bolt://127.0.0.1:7688 \
	GRAPHMEMORY_NEO4J_DIGEST=$(GRAPHMEMORY_NEO4J_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(CURDIR)/features/graphmemory-db-backends/evidence/live-matrix/stage2 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

# graphtools end-to-end verification. Two deliberate differences from the
# graphmemory-acceptance orchestrator above: this target pre-cleans the
# memgraph profile (down -v BEFORE up -d) so a leftover container from a
# crashed run is never reused, and it propagates the command's true exit
# status (capture, tear down, exit) instead of ignoring recipe failures and
# deriving status from an evidence grep.
GRAPHTOOLS_E2E_ARGS ?=

# Memgraph binds TCP port 7687 within milliseconds of start but resets Bolt
# connections for roughly half a second afterwards, so a warm go build cache
# can connect inside that window and abort the run. The wait below therefore
# proves the endpoint answers a trivial query before the e2e command starts.
# Each probe runs under `timeout` so a server that holds the socket without
# answering cannot block the wait forever; that tool comes from GNU coreutils
# (busybox also ships it) and is assumed present on the host.
# The pre-clean runs first and, if it fails, `up -d` is skipped: starting a
# container on unproven-clean state would only mask the original failure.
graphtools-e2e: ## Run the graphtools live e2e verification on a fresh pre-cleaned Memgraph
	@status=0; \
	docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph down -v || { echo "graphtools-e2e: the pre-clean 'docker compose down -v' step failed, so the Memgraph state is not proven fresh and the run is aborted. Check 'docker info' and the compose file path, then rerun." >&2; status=1; }; \
	if [ $$status -eq 0 ]; then \
		docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph up -d || { echo "graphtools-e2e: the 'docker compose up -d' step failed, so Memgraph did not start and the run is aborted. Check 'docker compose --profile memgraph logs memgraph' and 'docker info', then rerun." >&2; status=1; }; \
	fi; \
	if [ $$status -eq 0 ]; then \
		cid=$$(docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph ps -q memgraph); \
		if [ -z "$$cid" ]; then \
			echo "graphtools-e2e: no Memgraph container id after 'up -d', so the Bolt endpoint cannot be probed. Check the compose file path and 'docker compose --profile memgraph ps' output, then rerun." >&2; \
			status=1; \
		else \
			echo "graphtools-e2e: waiting for Memgraph to answer a trivial query..."; \
			ready=0; \
			attempt=0; \
			while [ $$attempt -lt 60 ]; do \
				attempt=$$((attempt + 1)); \
				if [ $$attempt -gt 1 ]; then sleep 1; fi; \
				if timeout 5 docker exec "$$cid" sh -c 'echo "RETURN 1;" | mgconsole' >/dev/null 2>&1; then \
					ready=1; \
					break; \
				fi; \
			done; \
			if [ $$ready -eq 0 ]; then \
				echo "graphtools-e2e: Memgraph container $$cid did not answer the trivial query 'RETURN 1' within 60 attempts. The server opens port 7687 before it accepts Bolt traffic; check 'docker logs $$cid' and rerun." >&2; \
				status=1; \
			fi; \
		fi; \
	fi; \
	if [ $$status -eq 0 ]; then \
		GRAPHMEMORY_MEMGRAPH_DIGEST=$(GRAPHMEMORY_MEMGRAPH_DIGEST) \
		go run ./tests/graphtools-e2e/ $(GRAPHTOOLS_E2E_ARGS) || status=$$?; \
	fi; \
	docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph down -v; \
	exit $$status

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