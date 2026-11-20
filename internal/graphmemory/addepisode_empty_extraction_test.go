package graphmemory

import (
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// The empty-extraction observability contract: an add that produces zero
// nodes and zero entity edges stays a success, but it must say so loudly,
// and every silently dropped extraction item must leave a warn and a
// counter. Identities and counts only: no episode content, entity names
// or fact text may appear in these log lines.
const (
	emptyExtractionWarnMsg  = "empty extraction: the episode produced no nodes and no entity edges"
	blankNameSkipWarnMsg    = "extracted entity has a blank name; the item is skipped"
	excludedTypeSkipWarnMsg = "extracted entity carries an excluded type; the item is skipped"
	blankEdgeSkipWarnMsg    = "extracted edge has a blank endpoint name or fact; the item is skipped"
)

// observedEnv builds the scripted env with an observer-backed engine
// logger, so warn emission is directly assertable. mutate applies extra
// configuration on top of the logger injection.
func observedEnv(t *testing.T, mutate func(*Config)) (*scriptedEnv, *observer.ObservedLogs) {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.Logger = &logging.Logger{SugaredLogger: zap.New(core).Sugar()}
		if mutate != nil {
			mutate(c)
		}
	}))
	return env, obs
}

// requireNoContentLeak pins the privacy rule on one log entry: no string
// field may carry any of the forbidden content fragments.
func requireNoContentLeak(t *testing.T, entry observer.LoggedEntry, forbidden ...string) {
	t.Helper()
	for key, value := range entry.ContextMap() {
		text, ok := value.(string)
		if !ok {
			continue
		}
		for _, fragment := range forbidden {
			if fragment != "" && strings.Contains(text, fragment) {
				t.Fatalf("log field %q leaks protected content %q", key, fragment)
			}
		}
	}
}

func TestAddEpisodeEmptyExtractionWarns(t *testing.T) {
	t.Parallel()
	env, obs := observedEnv(t, nil)
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[]}`

	req := env.request()
	res, err := env.g.AddEpisode(t.Context(), req)
	requireNoError(t, err)
	if len(res.Nodes) != 0 || len(res.Edges) != 0 {
		t.Fatalf("empty extraction produced nodes=%d edges=%d, want 0/0", len(res.Nodes), len(res.Edges))
	}

	warns := obs.FilterMessage(emptyExtractionWarnMsg).All()
	if len(warns) != 1 {
		t.Fatalf("empty-extraction warn count = %d, want 1", len(warns))
	}
	entry := warns[0]
	if entry.Level != zapcore.WarnLevel {
		t.Fatalf("empty-extraction level = %v, want warn", entry.Level)
	}
	fields := entry.ContextMap()
	if fields["episode_uuid"] != res.Episode.UUID {
		t.Fatalf("episode_uuid = %v, want the persisted episode UUID %s", fields["episode_uuid"], res.Episode.UUID)
	}
	if fields["content_length"] != int64(len(req.Content)) {
		t.Fatalf("content_length = %v, want %d", fields["content_length"], len(req.Content))
	}
	for key, want := range map[string]int64{
		"nodes_parsed": 0, "nodes_skipped": 0, "edges_parsed": 0, "edges_skipped": 0,
	} {
		if fields[key] != want {
			t.Fatalf("%s = %v, want %d", key, fields[key], want)
		}
	}
	requireNoContentLeak(t, entry, req.Content)
}

func TestAddEpisodeItemSkipsAreVisible(t *testing.T) {
	t.Parallel()

	// Excluding the built-in Entity keeps the custom Person type
	// extractable; an out-of-range type id falls back to Entity and hits
	// the exclusion skip.
	excludeEntity := func(c *Config) {
		c.CustomEntityTypes = map[string][]models.FieldDescriptor{"Person": {}}
		c.ExcludedEntityTypes = []string{"Entity"}
	}

	t.Run("all items skipped", func(t *testing.T) {
		t.Parallel()
		env, obs := observedEnv(t, excludeEntity)
		env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
			{"name":"   ","entity_type_id":0,"episode_indices":[0]},
			{"name":"Fallback Entity","entity_type_id":7,"episode_indices":[0]}]}`
		env.llm.responses["ExtractedEdges"] = `{"edges":[
			{"source_entity_name":"Ghost","target_entity_name":"","relation_type":"RELATES_TO","fact":"a fact with a blank target","episode_indices":[0]},
			{"source_entity_name":"Ghost","target_entity_name":"Other","relation_type":"RELATES_TO","fact":"   ","episode_indices":[0]}]}`

		res, err := env.add()
		requireNoError(t, err)
		if len(res.Nodes) != 0 || len(res.Edges) != 0 {
			t.Fatalf("all-skipped extraction produced nodes=%d edges=%d, want 0/0", len(res.Nodes), len(res.Edges))
		}

		blankNameWarns := obs.FilterMessage(blankNameSkipWarnMsg).All()
		if len(blankNameWarns) != 1 {
			t.Fatalf("blank-name warn count = %d, want 1", len(blankNameWarns))
		}
		if blankNameWarns[0].Level != zapcore.WarnLevel {
			t.Fatalf("blank-name level = %v, want warn", blankNameWarns[0].Level)
		}
		if got := blankNameWarns[0].ContextMap()["index"]; got != int64(0) {
			t.Fatalf("blank-name index = %v, want 0", got)
		}
		if got := blankNameWarns[0].ContextMap()["episode_uuid"]; got != res.Episode.UUID {
			t.Fatalf("blank-name episode_uuid = %v, want %s", got, res.Episode.UUID)
		}

		excludedWarns := obs.FilterMessage(excludedTypeSkipWarnMsg).All()
		if len(excludedWarns) != 1 {
			t.Fatalf("excluded-type warn count = %d, want 1", len(excludedWarns))
		}
		excludedFields := excludedWarns[0].ContextMap()
		if got := excludedFields["index"]; got != int64(1) {
			t.Fatalf("excluded-type index = %v, want 1", got)
		}
		if got := excludedFields["entity_type"]; got != "Entity" {
			t.Fatalf("excluded-type entity_type = %v, want the excluded fallback type Entity", got)
		}

		blankEdgeWarns := obs.FilterMessage(blankEdgeSkipWarnMsg).All()
		if len(blankEdgeWarns) != 2 {
			t.Fatalf("blank-edge warn count = %d, want 2", len(blankEdgeWarns))
		}
		for i, entry := range blankEdgeWarns {
			if got := entry.ContextMap()["index"]; got != int64(i) {
				t.Fatalf("blank-edge warn %d index = %v, want %d", i, got, i)
			}
		}

		// The aggregate warn carries the parsed/skipped counters.
		warns := obs.FilterMessage(emptyExtractionWarnMsg).All()
		if len(warns) != 1 {
			t.Fatalf("empty-extraction warn count = %d, want 1", len(warns))
		}
		fields := warns[0].ContextMap()
		for key, want := range map[string]int64{
			"nodes_parsed": 2, "nodes_skipped": 2, "edges_parsed": 2, "edges_skipped": 2,
		} {
			if fields[key] != want {
				t.Fatalf("%s = %v, want %d", key, fields[key], want)
			}
		}

		// Privacy: none of the new warns carries names or fact text.
		for _, entry := range slices.Concat(blankNameWarns, excludedWarns, blankEdgeWarns) {
			requireNoContentLeak(t, entry, "Fallback Entity", "Ghost", "Other", "a fact with a blank target")
		}
		requireNoContentLeak(t, warns[0], env.request().Content)

		// Skip behavior preserved: the episode persists, but no entity,
		// fact edge or MENTIONS write happens.
		for _, op := range env.store.writeOrder() {
			if op == "entity" || op == "relates" || op == "mentions" {
				t.Fatalf("all-skipped extraction must not write graph content, got write order %v", env.store.writeOrder())
			}
		}
		if !helperStoredEpisode(env.store, res.Episode.UUID) {
			t.Fatal("the episode itself must still persist on an empty extraction")
		}
	})

	t.Run("partial skips keep survivors", func(t *testing.T) {
		t.Parallel()
		env, obs := observedEnv(t, excludeEntity)
		env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
			{"name":"   ","entity_type_id":0,"episode_indices":[0]},
			{"name":"Fallback Entity","entity_type_id":7,"episode_indices":[0]},
			{"name":"Lin","entity_type_id":0,"episode_indices":[0]},
			{"name":"Vondelpark","entity_type_id":0,"episode_indices":[0]}]}`
		env.llm.responses["ExtractedEdges"] = `{"edges":[
			{"source_entity_name":"Lin","target_entity_name":"Vondelpark","relation_type":"RELATES_TO","fact":"Lin parked at Vondelpark","valid_at":"2026-02-01T08:30:00Z","episode_indices":[0]},
			{"source_entity_name":"Lin","target_entity_name":"Vondelpark","relation_type":"RELATES_TO","fact":"   ","episode_indices":[0]}]}`

		res, err := env.add()
		requireNoError(t, err)
		if len(res.Nodes) != 2 || len(res.Edges) != 1 {
			t.Fatalf("partial-skip extraction produced nodes=%d edges=%d, want 2/1", len(res.Nodes), len(res.Edges))
		}
		if got := obs.FilterMessage(blankNameSkipWarnMsg).Len(); got != 1 {
			t.Fatalf("blank-name warn count = %d, want 1", got)
		}
		if got := obs.FilterMessage(excludedTypeSkipWarnMsg).Len(); got != 1 {
			t.Fatalf("excluded-type warn count = %d, want 1", got)
		}
		if got := obs.FilterMessage(blankEdgeSkipWarnMsg).Len(); got != 1 {
			t.Fatalf("blank-edge warn count = %d, want 1", got)
		}
		if got := obs.FilterMessage(emptyExtractionWarnMsg).Len(); got != 0 {
			t.Fatalf("a surviving extraction must not emit the empty-extraction warn, got %d", got)
		}
	})
}

func TestAddEpisodeRichExtractionEmitsNoEmptyWarn(t *testing.T) {
	t.Parallel()
	env, obs := observedEnv(t, nil)
	res, err := env.add()
	requireNoError(t, err)
	if len(res.Nodes) == 0 || len(res.Edges) == 0 {
		t.Fatalf("the default corpus must extract content, got nodes=%d edges=%d", len(res.Nodes), len(res.Edges))
	}
	if got := obs.FilterMessage(emptyExtractionWarnMsg).Len(); got != 0 {
		t.Fatalf("rich extraction emitted %d empty-extraction warns, want 0", got)
	}
	for _, msg := range []string{blankNameSkipWarnMsg, excludedTypeSkipWarnMsg, blankEdgeSkipWarnMsg} {
		if got := obs.FilterMessage(msg).Len(); got != 0 {
			t.Fatalf("rich extraction emitted %d item-skip warns (%s), want 0", got, msg)
		}
	}
}
