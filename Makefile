# OpenAI Telegram Bot Makefile
# Includes comprehensive test targets for core business logic

.PHONY: help build test test-unit test-unit-race test-unit-coverage test-benchmark fuzz graphtools-e2e coverage coverage-unit coverage-summary run run-debug lint fmt vet check clean graphmemory-wait-falkordb graphmemory-wait-memgraph graphmemory-wait-neo4j graphmemory-acceptance graphmemory-acceptance-falkordb graphmemory-acceptance-falkordb-shared graphmemory-acceptance-memgraph graphmemory-acceptance-memgraph-shared graphmemory-acceptance-neo4j graphmemory-acceptance-neo4j-shared graphmemory-temporal-lane graphmemory-temporal-lane-falkordb graphmemory-temporal-lane-memgraph graphmemory-temporal-lane-neo4j graphmemory-falkordb-integration graphmemory-falkordb-ann-gate

# Pinned server image digests, matching the image pins in
# deployments/graphmemory/compose.yaml. A server cannot report its image
# digest over the protocol, so the endpoint/digest pair is the identity
# check; override only after the compose image pin changes.
GRAPHMEMORY_FALKORDB_DIGEST ?= sha256:725b74d400124862c9e0f318c56bfb3c55b97cd7f301d9dfe8685980fb3c8195
GRAPHMEMORY_MEMGRAPH_DIGEST ?= sha256:a732421217951066e42f5749111bc3d0c7b51b12c756be04850d4dafa84cc05e
GRAPHMEMORY_NEO4J_DIGEST ?= sha256:7dbd307cc8f35d6a061cf71659d3d8f783c3db9e8c2f5bb9d54f77921931952a

# Root directory for live conformance and temporal-lane evidence reports.
GRAPHMEMORY_EVIDENCE_ROOT ?= $(CURDIR)/bin/graphmemory-evidence

# Default target
help: ## Show this help message
	@echo "OpenAI Telegram Bot - Development Commands"
	@echo ""
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# Build targets
build: ## Build the application
	@echo "Building OpenAI Telegram Bot..."
	go build -o bin/openai-tgbot ./cmd/main.go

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

test-benchmark: ## Run performance benchmarks
	@echo "Running performance benchmarks..."
	go test ./... -bench=. -benchmem -run=^$$ -timeout=300s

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
	# for you. Bring up one pinned server yourself (for example the memgraph
	# profile of deployments/graphmemory/compose.yaml) and export the same
	# variables before exploring the value domain here.
	go test -run '^FuzzValueRoundTrip$$' -fuzz='^FuzzValueRoundTrip$$' -fuzztime=5s ./internal/ai/graphwire/conformance/ 2>&1
	go test -run '^FuzzIntegerBoundaryRoundTrip$$' -fuzz='^FuzzIntegerBoundaryRoundTrip$$' -fuzztime=5s ./internal/ai/graphwire/conformance/ 2>&1
	go test -run '^FuzzArrayRoundTrip$$' -fuzz='^FuzzArrayRoundTrip$$' -fuzztime=5s ./internal/ai/graphwire/conformance/ 2>&1

# Live graph database test targets (opt-in, one compose server at a time).
#
# Hidden readiness helpers: the servers accept TCP before they answer queries
# (Neo4j especially), so each start waits for a trivial query before tests run.
graphmemory-wait-falkordb:
	@cid=$$(docker compose -f deployments/graphmemory/compose.yaml --profile falkordb ps -q falkordb); \
	if [ -z "$$cid" ]; then \
		echo "graphmemory-wait-falkordb: no FalkorDB container id; start the compose falkordb profile and rerun." >&2; \
		exit 1; \
	fi; \
	ready=0; \
	attempt=0; \
	while [ $$attempt -lt 60 ]; do \
		attempt=$$((attempt + 1)); \
		if [ $$attempt -gt 1 ]; then sleep 1; fi; \
		if timeout 5 docker exec "$$cid" redis-cli PING 2>/dev/null | grep -q PONG; then \
			ready=1; \
			break; \
		fi; \
	done; \
	if [ $$ready -eq 0 ]; then \
		echo "graphmemory-wait-falkordb: FalkorDB container $$cid did not answer PING within 60 attempts." >&2; \
		exit 1; \
	fi

graphmemory-wait-memgraph:
	@cid=$$(docker compose -f deployments/graphmemory/compose.yaml --profile memgraph ps -q memgraph); \
	if [ -z "$$cid" ]; then \
		echo "graphmemory-wait-memgraph: no Memgraph container id; start the compose memgraph profile and rerun." >&2; \
		exit 1; \
	fi; \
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
		echo "graphmemory-wait-memgraph: Memgraph container $$cid did not answer 'RETURN 1' within 60 attempts." >&2; \
		exit 1; \
	fi

graphmemory-wait-neo4j:
	@cid=$$(docker compose -f deployments/graphmemory/compose.yaml --profile neo4j ps -q neo4j); \
	if [ -z "$$cid" ]; then \
		echo "graphmemory-wait-neo4j: no Neo4j container id; start the compose neo4j profile and rerun." >&2; \
		exit 1; \
	fi; \
	ready=0; \
	attempt=0; \
	while [ $$attempt -lt 60 ]; do \
		attempt=$$((attempt + 1)); \
		if [ $$attempt -gt 1 ]; then sleep 1; fi; \
		if timeout 10 docker exec "$$cid" cypher-shell -u neo4j -p neo4j 'RETURN 1' >/dev/null 2>&1; then \
			ready=1; \
			break; \
		fi; \
	done; \
	if [ $$ready -eq 0 ]; then \
		echo "graphmemory-wait-neo4j: Neo4j container $$cid did not answer 'RETURN 1' within 60 attempts." >&2; \
		exit 1; \
	fi

# Live provider conformance matrix (see internal/ai/graphwire/conformance).
#
# Every acceptance target runs in the acceptance posture: each selected
# provider must be configured and reachable or the run fails. One database
# server runs at a time; the all-provider target starts and stops each one.
graphmemory-acceptance: ## Run both live conformance stages for all three providers, one server at a time
	@rm -rf $(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix
	@echo "Running the live conformance stages sequentially; one database server at a time."
	docker compose -f deployments/graphmemory/compose.yaml --profile falkordb down -v
	docker compose -f deployments/graphmemory/compose.yaml --profile falkordb up -d
	$(MAKE) graphmemory-wait-falkordb
	-$(MAKE) graphmemory-acceptance-falkordb
	-@if rg -q '"exit_code": 0' $(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage1/falkordb/summary.json && ! rg -q '"outcome": "failed"' $(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage1/falkordb/summary.json; then $(MAKE) graphmemory-acceptance-falkordb-shared; else echo "falkordb core failed: shared stage skipped, support withheld"; fi
	docker compose -f deployments/graphmemory/compose.yaml --profile falkordb down -v
	docker compose -f deployments/graphmemory/compose.yaml --profile memgraph up -d
	$(MAKE) graphmemory-wait-memgraph
	-$(MAKE) graphmemory-acceptance-memgraph
	-@if rg -q '"exit_code": 0' $(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage1/memgraph/summary.json && ! rg -q '"outcome": "failed"' $(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage1/memgraph/summary.json; then $(MAKE) graphmemory-acceptance-memgraph-shared; else echo "memgraph core failed: shared stage skipped, support withheld"; fi
	docker compose -f deployments/graphmemory/compose.yaml --profile memgraph down -v
	docker compose -f deployments/graphmemory/compose.yaml --profile neo4j up -d
	$(MAKE) graphmemory-wait-neo4j
	-$(MAKE) graphmemory-acceptance-neo4j
	-@if rg -q '"exit_code": 0' $(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage1/neo4j/summary.json && ! rg -q '"outcome": "failed"' $(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage1/neo4j/summary.json; then $(MAKE) graphmemory-acceptance-neo4j-shared; else echo "neo4j core failed: shared stage skipped, support withheld"; fi
	docker compose -f deployments/graphmemory/compose.yaml --profile neo4j down -v
	@for stage in stage1 stage2; do \
		for provider in falkordb memgraph neo4j; do \
			summary=$(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/$$stage/$$provider/summary.json; \
			if [ ! -f "$$summary" ]; then \
				echo "conformance matrix failed: missing $$summary" >&2; \
				exit 1; \
			fi; \
		done; \
	done
	@for summary in $$(find $(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix -type f -name summary.json 2>/dev/null); do \
		if ! rg -q '"exit_code": 0' "$$summary" || rg -q '"outcome": "failed"' "$$summary"; then \
			echo "conformance matrix failed: $$summary records a failure; inspect the summaries under $(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix" >&2; \
			exit 1; \
		fi; \
	done

graphmemory-acceptance-falkordb: ## Run the core conformance stage against FalkorDB only
	@echo "Running the live FalkorDB core stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=core \
	GRAPHMEMORY_PROVIDERS=falkordb \
	GRAPHMEMORY_TEST_ADDR=127.0.0.1:6390 \
	GRAPHMEMORY_TEST_DIGEST=$(GRAPHMEMORY_FALKORDB_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage1 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

graphmemory-acceptance-falkordb-shared: ## Run the shared conformance stage against FalkorDB only
	@echo "Running the live FalkorDB shared stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=shared \
	GRAPHMEMORY_PROVIDERS=falkordb \
	GRAPHMEMORY_TEST_ADDR=127.0.0.1:6390 \
	GRAPHMEMORY_TEST_DIGEST=$(GRAPHMEMORY_FALKORDB_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage2 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

graphmemory-acceptance-memgraph: ## Run the core conformance stage against Memgraph only
	@echo "Running the live Memgraph core stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=core \
	GRAPHMEMORY_PROVIDERS=memgraph \
	GRAPHMEMORY_MEMGRAPH_URI=bolt://127.0.0.1:7687 \
	GRAPHMEMORY_MEMGRAPH_DIGEST=$(GRAPHMEMORY_MEMGRAPH_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage1 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

graphmemory-acceptance-memgraph-shared: ## Run the shared conformance stage against Memgraph only
	@echo "Running the live Memgraph shared stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=shared \
	GRAPHMEMORY_PROVIDERS=memgraph \
	GRAPHMEMORY_MEMGRAPH_URI=bolt://127.0.0.1:7687 \
	GRAPHMEMORY_MEMGRAPH_DIGEST=$(GRAPHMEMORY_MEMGRAPH_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage2 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

graphmemory-acceptance-neo4j: ## Run the core conformance stage against Neo4j only
	@echo "Running the live Neo4j core stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=core \
	GRAPHMEMORY_PROVIDERS=neo4j \
	GRAPHMEMORY_NEO4J_URI=bolt://127.0.0.1:7688 \
	GRAPHMEMORY_NEO4J_DIGEST=$(GRAPHMEMORY_NEO4J_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage1 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

graphmemory-acceptance-neo4j-shared: ## Run the shared conformance stage against Neo4j only
	@echo "Running the live Neo4j shared stage..."
	GRAPHMEMORY_ACCEPTANCE=1 \
	GRAPHMEMORY_STAGE=shared \
	GRAPHMEMORY_PROVIDERS=neo4j \
	GRAPHMEMORY_NEO4J_URI=bolt://127.0.0.1:7688 \
	GRAPHMEMORY_NEO4J_DIGEST=$(GRAPHMEMORY_NEO4J_DIGEST) \
	GRAPHMEMORY_EVIDENCE_DIR=$(GRAPHMEMORY_EVIDENCE_ROOT)/live-matrix/stage2 \
	go test -v -count=1 -timeout 60m ./internal/ai/graphwire/conformance/

# Temporal fact filter lane (see tests/graphmemory-temporal-lane).
graphmemory-temporal-lane-falkordb: ## Run the temporal fact filter lane against FalkorDB only
	@echo "Running the temporal fact filter lane against FalkorDB..."
	GRAPHMEMORY_TEMPORAL_LANE=1 \
	GRAPHMEMORY_PROVIDERS=falkordb \
	GRAPHMEMORY_TEST_ADDR=127.0.0.1:6390 \
	GRAPHMEMORY_LANE_REPORT_DIR=$(GRAPHMEMORY_EVIDENCE_ROOT)/temporal-lane/falkordb \
	go test -v -count=1 -timeout 30m -run '^TestTemporalLane$$' ./tests/graphmemory-temporal-lane/

graphmemory-temporal-lane-memgraph: ## Run the temporal fact filter lane against Memgraph only
	@echo "Running the temporal fact filter lane against Memgraph..."
	GRAPHMEMORY_TEMPORAL_LANE=1 \
	GRAPHMEMORY_PROVIDERS=memgraph \
	GRAPHMEMORY_MEMGRAPH_URI=bolt://127.0.0.1:7687 \
	GRAPHMEMORY_LANE_REPORT_DIR=$(GRAPHMEMORY_EVIDENCE_ROOT)/temporal-lane/memgraph \
	go test -v -count=1 -timeout 30m -run '^TestTemporalLane$$' ./tests/graphmemory-temporal-lane/

graphmemory-temporal-lane-neo4j: ## Run the temporal fact filter lane against Neo4j only
	@echo "Running the temporal fact filter lane against Neo4j..."
	GRAPHMEMORY_TEMPORAL_LANE=1 \
	GRAPHMEMORY_PROVIDERS=neo4j \
	GRAPHMEMORY_NEO4J_URI=bolt://127.0.0.1:7688 \
	GRAPHMEMORY_LANE_REPORT_DIR=$(GRAPHMEMORY_EVIDENCE_ROOT)/temporal-lane/neo4j \
	go test -v -count=1 -timeout 30m -run '^TestTemporalLane$$' ./tests/graphmemory-temporal-lane/

graphmemory-temporal-lane: ## Run the temporal fact filter lane against all three providers, one server at a time
	@status=0; \
	for provider in falkordb memgraph neo4j; do \
		echo "Running the temporal fact filter lane against $$provider..."; \
		docker compose -f deployments/graphmemory/compose.yaml --profile $$provider down -v || { echo "graphmemory-temporal-lane: pre-clean failed for $$provider" >&2; status=1; continue; }; \
		if docker compose -f deployments/graphmemory/compose.yaml --profile $$provider up -d && $(MAKE) graphmemory-wait-$$provider; then \
			$(MAKE) graphmemory-temporal-lane-$$provider || status=1; \
		else \
			echo "graphmemory-temporal-lane: $$provider did not start or become ready" >&2; \
			status=1; \
		fi; \
		docker compose -f deployments/graphmemory/compose.yaml --profile $$provider down -v || status=1; \
	done; \
	exit $$status

# Pinned-image FalkorDB integration tests in the graphmemory engine and the
# composite memory service. The tests skip themselves when the server env is
# unset; this target starts a fresh pinned FalkorDB, sets the env, runs them,
# and tears the container down. Packages run sequentially (-p 1) because each
# package's cleanup drops every graph key on the shared container.
graphmemory-falkordb-integration: ## Run pinned-image FalkorDB integration tests on a fresh FalkorDB
	@status=0; \
	docker compose -f deployments/graphmemory/compose.yaml --profile falkordb down -v || { echo "graphmemory-falkordb-integration: pre-clean failed; check 'docker info' and rerun." >&2; status=1; }; \
	if [ $$status -eq 0 ]; then \
		docker compose -f deployments/graphmemory/compose.yaml --profile falkordb up -d || { echo "graphmemory-falkordb-integration: FalkorDB did not start; check 'docker compose --profile falkordb logs falkordb' and rerun." >&2; status=1; }; \
	fi; \
	if [ $$status -eq 0 ]; then \
		$(MAKE) graphmemory-wait-falkordb || status=1; \
	fi; \
	if [ $$status -eq 0 ]; then \
		GRAPHMEMORY_TEST_ADDR=127.0.0.1:6390 \
		GRAPHMEMORY_TEST_DIGEST=$(GRAPHMEMORY_FALKORDB_DIGEST) \
		go test -v -count=1 -p 1 -timeout 60m -run '^TestIntegration' ./internal/graphmemory/... ./internal/ai/memory/... || status=$$?; \
	fi; \
	docker compose -f deployments/graphmemory/compose.yaml --profile falkordb down -v || status=1; \
	exit $$status

graphmemory-falkordb-ann-gate: ## Run the ANN release gate on a fresh pinned FalkorDB
	@status=0; \
	docker compose -f deployments/graphmemory/compose.yaml --profile falkordb down -v || { echo "graphmemory-falkordb-ann-gate: pre-clean failed; check 'docker info' and rerun." >&2; status=1; }; \
	if [ $$status -eq 0 ]; then \
		docker compose -f deployments/graphmemory/compose.yaml --profile falkordb up -d || { echo "graphmemory-falkordb-ann-gate: FalkorDB did not start; check 'docker compose --profile falkordb logs falkordb' and rerun." >&2; status=1; }; \
	fi; \
	if [ $$status -eq 0 ]; then \
		$(MAKE) graphmemory-wait-falkordb || status=1; \
	fi; \
	if [ $$status -eq 0 ]; then \
		cid=$$(docker compose -f deployments/graphmemory/compose.yaml --profile falkordb ps -q falkordb); \
		if [ -z "$$cid" ]; then \
			echo "graphmemory-falkordb-ann-gate: no FalkorDB container id after 'up -d'." >&2; \
			status=1; \
		else \
			GRAPHMEMORY_ANN_GATE=1 \
			GRAPHMEMORY_TEST_ADDR=127.0.0.1:6390 \
			GRAPHMEMORY_TEST_DIGEST=$(GRAPHMEMORY_FALKORDB_DIGEST) \
			GRAPHMEMORY_ANN_GATE_CONTAINER="$$cid" \
			go test -v -count=1 -timeout 60m -run '^TestANN' ./internal/graphmemory/search/anngate/ || status=$$?; \
		fi; \
	fi; \
	docker compose -f deployments/graphmemory/compose.yaml --profile falkordb down -v || status=1; \
	exit $$status

# graphtools end-to-end verification. This target pre-cleans the memgraph
# profile (down -v BEFORE up -d) so a leftover container from a crashed run
# is never reused, and it propagates the command's true exit status (capture,
# tear down, exit) instead of ignoring recipe failures and deriving status
# from an evidence grep.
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
	docker compose -f deployments/graphmemory/compose.yaml --profile memgraph down -v || { echo "graphtools-e2e: the pre-clean 'docker compose down -v' step failed, so the Memgraph state is not proven fresh and the run is aborted. Check 'docker info' and the compose file path, then rerun." >&2; status=1; }; \
	if [ $$status -eq 0 ]; then \
		docker compose -f deployments/graphmemory/compose.yaml --profile memgraph up -d || { echo "graphtools-e2e: the 'docker compose up -d' step failed, so Memgraph did not start and the run is aborted. Check 'docker compose --profile memgraph logs memgraph' and 'docker info', then rerun." >&2; status=1; }; \
	fi; \
	if [ $$status -eq 0 ]; then \
		cid=$$(docker compose -f deployments/graphmemory/compose.yaml --profile memgraph ps -q memgraph); \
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
	docker compose -f deployments/graphmemory/compose.yaml --profile memgraph down -v; \
	exit $$status

# Coverage targets
coverage: ## Generate comprehensive coverage report
	@echo "Generating comprehensive coverage report..."
	go test ./... -v -coverprofile=coverage-all.out -timeout=300s
	go tool cover -html=coverage-all.out -o coverage-all.html
	@echo "Comprehensive coverage report generated: coverage-all.html"

coverage-unit: test-unit-coverage ## Generate unit test coverage (alias)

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

# Development targets
run: ## Run the application
	@echo "Running OpenAI Telegram Bot..."
	go run ./cmd/main.go

run-debug: ## Run the application with debug logging
	@echo "Running OpenAI Telegram Bot (debug mode)..."
	go run ./cmd/main.go --log-level debug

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

# Default help target for when no arguments are provided
.DEFAULT_GOAL := help