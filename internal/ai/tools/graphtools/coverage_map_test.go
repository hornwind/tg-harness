package graphtools

import (
	"fmt"
	"reflect"
	"regexp"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
)

// The graph tools are proven at the storage-contract level: every tool is
// mapped to the exported memory service or shaper method it ultimately calls
// and to the case or test that proves that operation. No tool is invoked here.
// The relation below is hand-written; the two sets it must cover are
// enumerated at run time, so a new tool or a new service method fails the
// validator without anyone editing a list.

const coverageLifecycleOwner = "service"

type coverageKind string

const (
	coverageKindTool      coverageKind = "tool"
	coverageKindLifecycle coverageKind = "service-lifecycle"
)

// coverageRow maps one member of the storage contract to its proof. Proof
// names a conformance case as "<gate>:<TestFunction>" or a package test as
// "<package>:<TestFunction>".
type coverageRow struct {
	Tool   string
	Member string
	Kind   coverageKind
	Proof  string
	Notes  string
}

var toolCoverage = []coverageRow{
	{Tool: ToolNameAddMemory, Member: "Service.Submit", Kind: coverageKindTool,
		Proof: "AC-07:TestAC07_MarkerBeforeWritesMutationCounts",
		Notes: "add_memory writes the durable journal and never calls the graph"},
	{Tool: ToolNameSearchNodes, Member: "SearchShaper.SearchNodes", Kind: coverageKindTool,
		Proof: "AC-05:TestAC05_VectorOracleTriples",
		Notes: "recipe clone, envelope and budget live behind the shaper"},
	{Tool: ToolNameSearchNodes, Member: "Service.BeginCall", Kind: coverageKindTool,
		Proof: "graphtools:TestReadSeamContextCancelsAtGraceExpiry",
		Notes: "read calls join the service drain set; shared by the three read tools"},
	{Tool: ToolNameSearchNodes, Member: "Service.OpContext", Kind: coverageKindTool,
		Proof: "graphtools:TestReadSeamContextCancelsWithCallerAbandon",
		Notes: "grace-expiry cancellation reaches a blocked read; shared by the three read tools"},
	{Tool: ToolNameSearchNodes, Member: "Service.EndCall", Kind: coverageKindTool,
		Proof: "graphtools:TestSearchAndDeleteToolsDelegateTrustedGroup",
		Notes: "drain-set release after the seam returns; shared by the three read tools"},
	{Tool: ToolNameSearchMemoryFacts, Member: "SearchShaper.SearchMemoryFacts", Kind: coverageKindTool,
		Proof: "AC-05:TestAC05_LexicalScopesAndDeviations",
		Notes: "lexical scopes and the recorded per-provider deviations"},
	{Tool: ToolNameGetEpisodes, Member: "SearchShaper.ListEpisodes", Kind: coverageKindTool,
		Proof: "AC-06:TestAC06_AddEpisodeGraphFixture",
		Notes: "episode window read over the ingested corpus"},
	{Tool: ToolNameDeleteEntityEdge, Member: "Service.DeleteEntityEdge", Kind: coverageKindTool,
		Proof: "AC-04:TestAC04_ScopedDeletionIdempotent",
		Notes: "scoped delete, idempotent retry, gate acquisition"},
	{Tool: ToolNameGetEpisodeEntities, Member: "Service.GetEpisodeEntities", Kind: coverageKindTool,
		Proof: "memory:TestServiceGetEpisodeEntitiesAdmittedInBlockedChat",
		Notes: "admission plus scoped lookup; no conformance case calls the tool"},
	{Tool: ToolNameDeleteEpisode, Member: "Service.DeleteEpisode", Kind: coverageKindTool,
		Proof: "AC-06:TestAC06_ReAddRemovalTripletSagaCommunity",
		Notes: "removal lifecycle over the authored corpus"},
	{Tool: ToolNameAddTriplet, Member: "Service.AddTriplet", Kind: coverageKindTool,
		Proof: "AC-04:TestAC04_ConcurrentSameKeyAtomic",
		Notes: "gate, preflight and same-key atomicity"},
	{Tool: ToolNameDeleteEntityNode, Member: "Service.DeleteEntityNode", Kind: coverageKindTool,
		Proof: "graphtools:TestDeleteEntityNodeToolCountEnvelope",
		Notes: "count-only envelope, observed-success count, refusal and unknown-outcome errors"},
	{Tool: coverageLifecycleOwner, Member: "Service.Start", Kind: coverageKindLifecycle,
		Proof: "AC-02:TestAC02_RestartCancelClose",
		Notes: "startup effects and readiness before the first read"},
	{Tool: coverageLifecycleOwner, Member: "Service.Close", Kind: coverageKindLifecycle,
		Proof: "memory:TestLifecycleCloseDrainsActiveCallers",
		Notes: "ordered close with drain"},
	{Tool: coverageLifecycleOwner, Member: "Service.MutationsBlocked", Kind: coverageKindLifecycle,
		Proof: "AC-07:TestAC07_RestartRecoveryBlocksOnlyOwnChat",
		Notes: "blocked-chat query behind the mutation gate"},
	{Tool: coverageLifecycleOwner, Member: "Service.StopScheduling", Kind: coverageKindLifecycle,
		Proof: "memory:TestLifecycleCloseWaitsForSchedulerQuiescence",
		Notes: "scheduler stop before drain"},
	{Tool: coverageLifecycleOwner, Member: "Service.WaitIdle", Kind: coverageKindLifecycle,
		Proof: "memory:TestLifecycleCloseWaitsForSchedulerQuiescence",
		Notes: "scheduler quiescence before close"},
}

// proofPatterns accept the two citation forms: a conformance case and a
// graphtools or memory package test. A conformance key cannot be used here
// because the conformance package is not importable.
var proofPatterns = []*regexp.Regexp{
	regexp.MustCompile(`^(corpus|AC-0[1-8]|G3):Test[A-Za-z0-9_]+$`),
	regexp.MustCompile(`^(graphtools|memory):Test[A-Za-z0-9_]+$`),
}

// registeredToolNames enumerates the tool set through the production
// registration entry point, so a tool added to RegisterTools is covered
// without touching this file.
func registeredToolNames(t *testing.T) []string {
	t.Helper()
	var names []string
	err := RegisterTools(func(tool Tool) error {
		names = append(names, tool.Name())
		return nil
	}, testDeps(t))
	require.NoError(t, err, "registering the graph tools must succeed before coverage can be checked")
	return names
}

// contractMembers enumerates the exported method sets of the two types the
// tools call, rendered as "<Type>.<Method>". Pointer types carry the full
// method set; the value types would report a different, pointer-receiver-free
// set.
func contractMembers() []string {
	contracts := []reflect.Type{
		reflect.TypeFor[*memory.Service](),
		reflect.TypeFor[*memory.SearchShaper](),
	}
	var members []string
	for _, contract := range contracts {
		typeName := contract.Elem().Name()
		for method := range contract.Methods() {
			members = append(members, fmt.Sprintf("%s.%s", typeName, method.Name))
		}
	}
	return members
}

// mappedTools returns the tools the coverage table maps, in table order.
func mappedTools() []string {
	seen := make(map[string]struct{}, len(toolCoverage))
	var tools []string
	for _, row := range toolCoverage {
		if row.Kind != coverageKindTool {
			continue
		}
		if _, ok := seen[row.Tool]; ok {
			continue
		}
		seen[row.Tool] = struct{}{}
		tools = append(tools, row.Tool)
	}
	return tools
}

// mappedMembers returns the contract members the coverage table maps.
func mappedMembers() []string {
	members := make([]string, 0, len(toolCoverage))
	for _, row := range toolCoverage {
		members = append(members, row.Member)
	}
	return members
}

// coverageGaps returns the required names absent from covered, in required
// order. It is the single assertion body: the validator feeds it the real sets
// and a test feeds it a deliberately incomplete set, so the check is known to
// be able to fail.
func coverageGaps(covered, required []string) []string {
	present := make(map[string]struct{}, len(covered))
	for _, name := range covered {
		present[name] = struct{}{}
	}
	var gaps []string
	for _, name := range required {
		if _, ok := present[name]; !ok {
			gaps = append(gaps, name)
		}
	}
	return gaps
}

func TestToolCoverageMap(t *testing.T) {
	registered := registeredToolNames(t)
	members := contractMembers()

	t.Run("every_registered_tool_is_mapped", func(t *testing.T) {
		gaps := coverageGaps(mappedTools(), registered)
		assert.Empty(t, gaps,
			"registered graph tools have no coverage row: %v; map each one in the coverage table in coverage_map_test.go",
			gaps)
	})

	t.Run("every_contract_member_is_mapped", func(t *testing.T) {
		assert.Len(t, members, 17,
			"the contract enumeration must see the 14 memory service and 3 shaper methods; a reflection mistake would make every coverage check pass vacuously")
		gaps := coverageGaps(mappedMembers(), members)
		assert.Empty(t, gaps,
			"contract members have no coverage row: %v; map each one in the coverage table in coverage_map_test.go",
			gaps)
	})

	t.Run("no_row_names_an_unknown_tool", func(t *testing.T) {
		for _, row := range toolCoverage {
			if row.Tool == coverageLifecycleOwner {
				assert.Equal(t, coverageKindLifecycle, row.Kind,
					"the %q rows own the service lifetime and must use kind %q, otherwise they are counted as tools",
					coverageLifecycleOwner, coverageKindLifecycle)
				continue
			}
			assert.Contains(t, registered, row.Tool,
				"coverage row names an unknown tool %q; map the row to a tool registered by RegisterTools in the coverage table in coverage_map_test.go",
				row.Tool)
		}
	})

	t.Run("no_row_names_an_unknown_member", func(t *testing.T) {
		for _, row := range toolCoverage {
			assert.Contains(t, members, row.Member,
				"coverage row names an unknown contract member %q; map it to an exported Service or SearchShaper method in the coverage table in coverage_map_test.go",
				row.Member)
		}
	})

	t.Run("every_row_names_a_proof", func(t *testing.T) {
		for _, row := range toolCoverage {
			if row.Proof == "" {
				t.Errorf("coverage row for %q has no proof; cite the test that proves the storage operation in the coverage table in coverage_map_test.go", row.Member)
				continue
			}
			matched := slices.ContainsFunc(proofPatterns, func(pattern *regexp.Regexp) bool {
				return pattern.MatchString(row.Proof)
			})
			assert.True(t, matched,
				"coverage row for %q cites proof %q; cite a conformance case as <gate>:<TestFunction> or a package test as <package>:<TestFunction> in the coverage table in coverage_map_test.go",
				row.Member, row.Proof)
		}
	})

	t.Run("enumeration_sees_the_contract", func(t *testing.T) {
		assert.Len(t, registered, 9,
			"the registration enumeration must see all nine graph tools; an empty or partial set must fail here rather than let the coverage checks pass vacuously")
		assert.Contains(t, registered, ToolNameAddMemory)
		assert.Contains(t, registered, ToolNameAddTriplet)
		assert.Contains(t, members, "Service.Submit")
		assert.Contains(t, members, "Service.WaitIdle")
		assert.Contains(t, members, "SearchShaper.SearchNodes")
	})

	t.Run("gap_detection_reports_a_missing_member", func(t *testing.T) {
		assert.Equal(t, []string{"b"}, coverageGaps([]string{"a"}, []string{"a", "b"}))
		assert.Equal(t, []string{"a"}, coverageGaps(nil, []string{"a"}))
		assert.Empty(t, coverageGaps([]string{"a"}, nil),
			"an empty required set must produce no gap")
	})
}
