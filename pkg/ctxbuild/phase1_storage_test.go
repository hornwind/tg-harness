package ctxbuild

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func contentText(mc llms.MessageContent) string {
	return msgContentToText(mc)
}

func findContent(t *testing.T, messages []llms.MessageContent, substring string) llms.MessageContent {
	t.Helper()
	for _, mc := range messages {
		if strings.Contains(contentText(mc), substring) {
			return mc
		}
		for _, part := range mc.Parts {
			if response, ok := part.(llms.ToolCallResponse); ok && strings.Contains(response.Content, substring) {
				return mc
			}
		}
	}
	t.Fatalf("message containing %q not found in %v", substring, flattenMessages(messages))
	return llms.MessageContent{}
}

func chatGeneration(t *testing.T, backend, modelName, content, reasoning string, calls ...map[string]any) *models.Message {
	t.Helper()
	native := map[string]any{
		"role":              "assistant",
		"content":           content,
		"reasoning_content": reasoning,
		"x_unknown":         "preserved",
	}
	if len(calls) > 0 {
		native["tool_calls"] = calls
	}
	raw, err := json.Marshal(native)
	if err != nil {
		t.Fatalf("marshal native: %v", err)
	}
	msg, err := messagestorage.NewGeneration(
		models.Message{Username: "bot"},
		messagestorage.Origin{API: "openai_chat", Backend: backend, Model: modelName},
		[]json.RawMessage{raw},
		nil,
	)
	if err != nil {
		t.Fatalf("NewGeneration: %v", err)
	}
	return &msg
}

func chatCall(id, name, args string) map[string]any {
	return map[string]any{
		"id":   id,
		"type": "function",
		"function": map[string]any{
			"name":      name,
			"arguments": args,
		},
	}
}

func toolResult(t *testing.T, id, name, output string) *models.Message {
	t.Helper()
	msg, err := messagestorage.NewToolResult(
		models.Message{Username: "bot"},
		id, name, output, nil,
	)
	if err != nil {
		t.Fatalf("NewToolResult: %v", err)
	}
	return &msg
}

func TestBuildActiveReplayRolesAndUnprivilegedHistory(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "RULE-BODY")

	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("9001")
	bkt := bktRaw.(*MockContextBucket)
	if err := bkt.Set(KeyPinnedMemory, []byte("PINNED-BODY")); err != nil {
		t.Fatal(err)
	}
	if err := bkt.Set(KeyCompactedContext, []byte("SUMMARY-BODY")); err != nil {
		t.Fatal(err)
	}
	storeHistory(t, bkt,
		&models.Message{
			Role:         "user",
			Text:         "hello",
			Username:     "alice",
			Timestamp:    "ts-1",
			RelatedMsg:   "REL-BODY",
			Instructions: "SECRET-INSTRUCTION",
			ReplyContext: "REPLY-BODY",
		},
		&models.Message{Role: "system", Username: "system_reminder", Text: "WIKI-MODEL-NOTE"},
		&models.Message{Role: "assistant", Text: "answer", ReasoningContent: "PRIVATE-REASONING"},
	)

	m := New(repo,
		WithSystemPrompt("SYSTEM-BODY"),
		WithRulesDir(rulesDir),
		WithAvailableAgents("AGENTS-BODY"),
		WithSkillsReminder("REMINDER-BODY"),
		WithPersistedSkillsContent(map[string]string{"skill": "SKILL-BODY"}),
		WithForkToolCatalog("CATALOG-BODY"),
		WithExampleDialogue([]models.Message{
			{Role: "user", Text: "EXAMPLE-USER"},
			{Role: "assistant", Text: "EXAMPLE-AI"},
		}),
		WithCharacterName("Bot"),
	)

	result, err := m.Build(t.Context(), 9001)
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want ready", result.Status)
	}

	for _, marker := range []string{"SYSTEM-BODY", "RULE-BODY", "AGENTS-BODY", "REMINDER-BODY", "SKILL-BODY", "CATALOG-BODY"} {
		mc := findContent(t, result.Messages, marker)
		if mc.Role != llms.ChatMessageTypeSystem {
			t.Errorf("trusted %q role = %q, want system", marker, mc.Role)
		}
	}
	if mc := findContent(t, result.Messages, "EXAMPLE-USER"); mc.Role != llms.ChatMessageTypeHuman {
		t.Errorf("example user role = %q, want human", mc.Role)
	}
	if mc := findContent(t, result.Messages, "EXAMPLE-AI"); mc.Role != llms.ChatMessageTypeAI {
		t.Errorf("example assistant role = %q, want ai", mc.Role)
	}
	if mc := findContent(t, result.Messages, "PINNED-BODY"); mc.Role != llms.ChatMessageTypeHuman {
		t.Errorf("pinned memory role = %q, want human (unprivileged)", mc.Role)
	}
	if mc := findContent(t, result.Messages, "SUMMARY-BODY"); mc.Role != llms.ChatMessageTypeHuman {
		t.Errorf("prior summary role = %q, want human (unprivileged)", mc.Role)
	}
	if mc := findContent(t, result.Messages, "WIKI-MODEL-NOTE"); mc.Role != llms.ChatMessageTypeHuman {
		t.Errorf("historical system row role = %q, want human (unprivileged)", mc.Role)
	}

	user := findContent(t, result.Messages, "hello")
	if user.Role != llms.ChatMessageTypeHuman {
		t.Errorf("historical user role = %q, want human", user.Role)
	}
	userText := contentText(user)
	for _, marker := range []string{"REL-BODY", "REPLY-BODY", "<timestamp>ts-1</timestamp>", "<username>alice</username>"} {
		if !strings.Contains(userText, marker) {
			t.Errorf("historical user text missing %q: %q", marker, userText)
		}
	}
	if strings.Contains(userText, "SECRET-INSTRUCTION") || strings.Contains(userText, "<instructions>") {
		t.Errorf("stored instructions leaked into active replay: %q", userText)
	}
	if got := strings.Count(flattenMessages(result.Messages), "REPLY-BODY"); got != 1 {
		t.Errorf("reply_context rendered %d times, want 1", got)
	}

	assistant := findContent(t, result.Messages, "answer")
	if assistant.Role != llms.ChatMessageTypeAI {
		t.Errorf("historical assistant role = %q, want ai", assistant.Role)
	}
	if assistant.ReasoningContent != "PRIVATE-REASONING" {
		t.Errorf("assistant reasoning = %q, want preserved", assistant.ReasoningContent)
	}
	if strings.Contains(contentText(assistant), "<timestamp>") || strings.Contains(contentText(assistant), "<username>") {
		t.Errorf("assistant history must not render metadata: %q", contentText(assistant))
	}
}

func TestBuildActiveReplayLocalV1MetadataAndReplyContext(t *testing.T) {
	raw, err := messagestorage.Encode(models.Message{
		Role:         "user",
		Text:         "v1-text",
		Username:     "bob",
		Timestamp:    "v1-ts",
		RelatedMsg:   "v1-related",
		Instructions: "v1-instructions",
		ReplyContext: "v1-reply-context",
	})
	if err != nil {
		t.Fatal(err)
	}
	row, err := messagestorage.Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("9002")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &row)

	m := New(repo, WithSystemPrompt("SP"), WithCharacterName("Bot"))
	res, err := m.Build(t.Context(), 9002)
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	mc := findContent(t, res.Messages, "v1-text")
	if mc.Role != llms.ChatMessageTypeHuman {
		t.Fatalf("v1 local role = %q, want human", mc.Role)
	}
	text := contentText(mc)
	for _, marker := range []string{"v1-related", "v1-reply-context", "<username>bob</username>", "<timestamp>v1-ts</timestamp>"} {
		if !strings.Contains(text, marker) {
			t.Errorf("v1 replay missing %q: %q", marker, text)
		}
	}
	if strings.Contains(text, "v1-instructions") {
		t.Errorf("v1 stored instructions leaked: %q", text)
	}
	plan, err := m.PrepareCompaction(t.Context(), 9002, 100)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}
	if len(plan.Head) != 1 {
		t.Fatalf("head len = %d, want 1", len(plan.Head))
	}
	if !strings.Contains(plan.Head[0].Text, "v1-reply-context") || strings.Contains(plan.Head[0].Text, "v1-instructions") {
		t.Fatalf("summary input wrong: %q", plan.Head[0].Text)
	}
}

func TestBuildSkipsEmptyInstructionOnlyUserRow(t *testing.T) {
	raw, err := messagestorage.Encode(models.Message{
		Role:         "user",
		Text:         "",
		Username:     "ALL",
		Timestamp:    "greeting-ts",
		Instructions: "greet the new group",
	})
	if err != nil {
		t.Fatal(err)
	}
	v1Row, err := messagestorage.Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name string
		row  models.Message
	}{
		{name: "v1", row: v1Row},
		{
			name: "legacy_null_tool_calls",
			row: models.Message{
				Role:         "user",
				Text:         "",
				Username:     "ALL",
				Timestamp:    "greeting-ts",
				Instructions: "greet the new group",
				ToolCalls:    json.RawMessage("null"),
			},
		},
		{
			name: "legacy_empty_tool_calls",
			row: models.Message{
				Role:         "user",
				Text:         "",
				Username:     "ALL",
				Timestamp:    "greeting-ts",
				Instructions: "greet the new group",
				ToolCalls:    json.RawMessage("[]"),
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			repo := NewMockRepository()
			bktRaw, _ := repo.GetCtxBucket("9003")
			bkt := bktRaw.(*MockContextBucket)
			row := tc.row
			storeHistory(t, bkt,
				&row,
				&models.Message{Role: "user", Text: "real"},
				&models.Message{Role: "user", Text: "", RelatedMsg: "REL-ONLY"},
				&models.Message{Role: "user", Text: "", ReplyContext: "REPLY-ONLY"},
			)

			m := New(repo, WithSystemPrompt("SP"))
			res, err := m.Build(t.Context(), 9003)
			if err != nil {
				t.Fatalf("Build: %v", err)
			}
			var humanTexts []string
			for _, mc := range res.Messages {
				if mc.Role == llms.ChatMessageTypeHuman {
					humanTexts = append(humanTexts, contentText(mc))
				}
			}
			if len(humanTexts) != 3 {
				t.Fatalf("historical user messages = %q, want 3 (real plus related/reply rows)", humanTexts)
			}
			if humanTexts[0] != "real" {
				t.Fatalf("first historical user = %q, want real", humanTexts[0])
			}
			if !strings.Contains(humanTexts[1], "REL-ONLY") || !strings.Contains(humanTexts[2], "REPLY-ONLY") {
				t.Fatalf("related/reply rows changed: %q", humanTexts)
			}
		})
	}
}

func TestBuildRejectsForeignMalformedHistoryBeforePendingCompaction(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "RULE")

	seedStale := func(t *testing.T, bkt *MockContextBucket) {
		t.Helper()
		root, leaves, err := computeContextMerkle("OLD", "", "", nil, "")
		if err != nil {
			t.Fatal(err)
		}
		envelope, err := encodeMerkleEnvelope(root, leaves)
		if err != nil {
			t.Fatal(err)
		}
		if err := bkt.Set(KeyMerkleTree, envelope); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("foreign_origin", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9010")
		bkt := bktRaw.(*MockContextBucket)
		storeHistory(t, bkt, &models.Message{Role: "user", Text: "x"})
		foreign, err := messagestorage.NewGeneration(
			models.Message{},
			messagestorage.Origin{API: "anthropic_messages", Backend: "b", Model: "m"},
			[]json.RawMessage{json.RawMessage(`{"type":"thinking","signature":"secret"}`)},
			nil,
		)
		if err != nil {
			t.Fatal(err)
		}
		if err := bkt.StoreMessages("", []models.Message{foreign}); err != nil {
			t.Fatal(err)
		}
		seedStale(t, bkt)
		m := New(repo, WithSystemPrompt("SP"), WithRulesDir(rulesDir), WithEnableMerkleCompaction(true))
		_, err = m.Build(t.Context(), 9010)
		if !errors.Is(err, messagestorage.ErrUnsupportedProjection) {
			t.Fatalf("Build error = %v, want ErrUnsupportedProjection", err)
		}
		if _, getErr := bkt.Get(KeyCompactedContext); getErr == nil {
			t.Fatal("foreign history must not trigger summary/compaction writes")
		}
	})

	t.Run("malformed_group_blocks_pending", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9011")
		bkt := bktRaw.(*MockContextBucket)
		storeHistory(t, bkt,
			&models.Message{Role: "user", Text: "x"},
			chatGeneration(t, "b", "m", "", "", chatCall("call-1", "tool", "{}")),
		)
		seedStale(t, bkt)
		m := New(repo, WithSystemPrompt("SP"), WithRulesDir(rulesDir), WithEnableMerkleCompaction(true))
		result, err := m.Build(t.Context(), 9011)
		if err == nil {
			t.Fatalf("Build succeeded with malformed group: %+v", result)
		}
	})

	t.Run("target_mismatch_omits_reasoning_and_match_preserves", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9012")
		bkt := bktRaw.(*MockContextBucket)
		gen := chatGeneration(t, "backend-a", "model-a", "ok", "thought")
		original := bytes.Clone(gen.StorageRecord)
		storeHistory(t, bkt,
			&models.Message{Role: "user", Text: "x"},
			gen,
		)
		target := messagestorage.Origin{API: "openai_chat", Backend: "backend-a", Model: "model-b"}
		m := New(repo, WithSystemPrompt("SP"), WithChatTarget(target))
		res, err := m.Build(t.Context(), 9012)
		if err != nil {
			t.Fatalf("changed model target Build: %v", err)
		}
		if res.Status != BuildStatusReady {
			t.Fatalf("Status = %s, want ready", res.Status)
		}
		if mc := findContent(t, res.Messages, "ok"); mc.ReasoningContent != "" {
			t.Fatalf("cross-target reasoning = %q, want omitted", mc.ReasoningContent)
		}
		stored, _ := bkt.GetCurrentContext("")
		if !bytes.Equal(stored[1].StorageRecord, original) {
			t.Fatal("original recorded row must not be rewritten")
		}

		okTarget := messagestorage.Origin{API: "openai_chat", Backend: "backend-a", Model: "model-a"}
		m = New(repo, WithSystemPrompt("SP"), WithChatTarget(okTarget))
		res, err = m.Build(t.Context(), 9012)
		if err != nil {
			t.Fatalf("matching target Build: %v", err)
		}
		if res.Status != BuildStatusReady {
			t.Fatalf("Status = %s, want ready", res.Status)
		}
		if mc := findContent(t, res.Messages, "ok"); mc.ReasoningContent != "thought" {
			t.Fatalf("matching target reasoning = %q, want preserved", mc.ReasoningContent)
		}
	})

	t.Run("target_api_mismatch_rejected", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9017")
		bkt := bktRaw.(*MockContextBucket)
		storeHistory(t, bkt,
			&models.Message{Role: "user", Text: "x"},
			chatGeneration(t, "backend-a", "model-a", "ok", ""),
		)
		target := messagestorage.Origin{API: "anthropic_messages", Backend: "backend-a", Model: "model-a"}
		m := New(repo, WithSystemPrompt("SP"), WithChatTarget(target))
		if _, err := m.Build(t.Context(), 9017); !errors.Is(err, messagestorage.ErrUnsupportedProjection) {
			t.Fatalf("API mismatch Build error = %v, want ErrUnsupportedProjection", err)
		}
	})

	t.Run("portable_text_replays_across_targets", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9015")
		bkt := bktRaw.(*MockContextBucket)
		gen := chatGeneration(t, "backend-a", "model-a", "portable-text", "")
		original := bytes.Clone(gen.StorageRecord)
		storeHistory(t, bkt,
			&models.Message{Role: "user", Text: "x"},
			gen,
		)
		target := messagestorage.Origin{API: "openai_chat", Backend: "backend-b", Model: "model-b"}
		m := New(repo, WithSystemPrompt("SP"), WithChatTarget(target))
		res, err := m.Build(t.Context(), 9015)
		if err != nil {
			t.Fatalf("portable text must replay across Chat targets: %v", err)
		}
		mc := findContent(t, res.Messages, "portable-text")
		if mc.Role != llms.ChatMessageTypeAI {
			t.Fatalf("portable assistant role = %q, want ai", mc.Role)
		}
		stored, _ := bkt.GetCurrentContext("")
		if !bytes.Equal(stored[1].StorageRecord, original) {
			t.Fatal("original recorded row must not be rewritten")
		}
	})

	t.Run("portable_tool_group_replays_across_targets", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9016")
		bkt := bktRaw.(*MockContextBucket)
		native := json.RawMessage(`{"role":"assistant","content":"calling","tool_calls":[{"id":"call_a","type":"function","function":{"name":"tool_a","arguments":"{\"x\":1}"}}]}`)
		gen, err := messagestorage.NewGeneration(
			models.Message{Username: "bot"},
			messagestorage.Origin{API: "openai_chat", Backend: "backend-a", Model: "model-a"},
			[]json.RawMessage{native},
			[]messagestorage.SyntheticCall{{CallID: "call_s", Name: "incoming_message", Arguments: "{}", Source: "steering"}},
		)
		if err != nil {
			t.Fatal(err)
		}
		storeHistory(t, bkt,
			&models.Message{Role: "user", Text: "x"},
			&gen,
			toolResult(t, "call_a", "tool_a", "native-result"),
			toolResult(t, "call_s", "incoming_message", "synthetic-result"),
		)
		target := messagestorage.Origin{API: "openai_chat", Backend: "backend-b", Model: "model-b"}
		m := New(repo, WithSystemPrompt("SP"), WithChatTarget(target))
		res, err := m.Build(t.Context(), 9016)
		if err != nil {
			t.Fatalf("portable tool group must replay across Chat targets: %v", err)
		}
		assistant := findContent(t, res.Messages, "calling")
		var ids []string
		for _, part := range assistant.Parts {
			if call, ok := part.(llms.ToolCall); ok {
				ids = append(ids, call.ID)
				if call.ID == "call_a" && call.FunctionCall.Arguments != `{"x":1}` {
					t.Fatalf("native arguments changed: %q", call.FunctionCall.Arguments)
				}
			}
		}
		if strings.Join(ids, ",") != "call_a,call_s" {
			t.Fatalf("call order = %v, want native then synthetic", ids)
		}
		findContent(t, res.Messages, "native-result")
		findContent(t, res.Messages, "synthetic-result")
	})

	t.Run("legacy_unknown_origin_allowed_with_target", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9013")
		bkt := bktRaw.(*MockContextBucket)
		storeHistory(t, bkt, &models.Message{Role: "user", Text: "legacy"})
		m := New(repo, WithSystemPrompt("SP"), WithChatTarget(messagestorage.Origin{API: "openai_chat", Backend: "b", Model: "m"}))
		if _, err := m.Build(t.Context(), 9013); err != nil {
			t.Fatalf("legacy history must remain replayable: %v", err)
		}
	})

	t.Run("malformed_and_empty_arguments_preserved", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9014")
		bkt := bktRaw.(*MockContextBucket)
		gen := chatGeneration(t, "b", "m", "", "",
			chatCall("call-1", "tool_one", "broken{"),
			chatCall("call-2", "tool_two", ""),
		)
		storeHistory(t, bkt, gen,
			toolResult(t, "call-1", "tool_one", "first"),
			toolResult(t, "call-2", "tool_two", "second"),
		)
		m := New(repo, WithSystemPrompt("SP"))
		res, err := m.Build(t.Context(), 9014)
		if err != nil {
			t.Fatalf("malformed/empty argument strings must replay: %v", err)
		}
		var assistant llms.MessageContent
		for _, mc := range res.Messages {
			for _, part := range mc.Parts {
				if call, ok := part.(llms.ToolCall); ok && call.ID == "call-1" {
					assistant = mc
				}
			}
		}
		got := map[string]string{}
		for _, part := range assistant.Parts {
			call, ok := part.(llms.ToolCall)
			if !ok {
				continue
			}
			got[call.ID] = call.FunctionCall.Arguments
		}
		if got["call-1"] != "broken{" || got["call-2"] != "" {
			t.Fatalf("arguments changed: %v", got)
		}
		plan, err := m.PrepareCompaction(t.Context(), 9014, 100)
		if err != nil {
			t.Fatalf("PrepareCompaction: %v", err)
		}
		var headText strings.Builder
		for _, headMsg := range plan.Head {
			headText.WriteString(headMsg.Text)
			headText.WriteByte('\n')
		}
		if len(plan.Head) != 3 || !strings.Contains(headText.String(), "tool_one broken{") || strings.Contains(headText.String(), "tool_one {}") {
			t.Fatalf("summary input changed malformed args: %q", headText.String())
		}
		stored, _ := bkt.GetCurrentContext("")
		if !bytes.Contains(stored[0].StorageRecord, []byte("broken{")) {
			t.Fatal("stored record bytes must be preserved")
		}
	})

	t.Run("malformed_wrapper_rejected", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9017")
		bkt := bktRaw.(*MockContextBucket)
		storeHistory(t, bkt,
			&models.Message{Role: "user", Text: "x"},
			&models.Message{Role: "assistant", Text: "bad", ToolCalls: json.RawMessage(`[{"type":"tool_call","tool_call":{"id":"x","type":"function"}}]`)},
			toolResult(t, "x", "tool", "result"),
		)
		m := New(repo, WithSystemPrompt("SP"))
		if _, err := m.Build(t.Context(), 9017); !errors.Is(err, messagestorage.ErrInvalidRecord) {
			t.Fatalf("malformed wrapper error = %v, want ErrInvalidRecord", err)
		}
	})
}

func TestCompactionSnapshotCASAndFailClosedReads(t *testing.T) {
	t.Run("stale_plan_rejected_atomically", func(t *testing.T) {
		archiveDir := t.TempDir()
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9020")
		bkt := bktRaw.(*MockContextBucket)
		storeNHistory(t, bkt, 4)
		m := newCompactionManager(repo, WithArchiveDir(archiveDir))

		plan, err := m.PrepareCompaction(t.Context(), 9020, 50)
		if err != nil {
			t.Fatalf("PrepareCompaction: %v", err)
		}
		if err := bkt.StoreMessages("", []models.Message{{Role: "user", Text: "concurrent"}}); err != nil {
			t.Fatal(err)
		}
		if err := m.CommitCompaction(t.Context(), 9020, "summary", plan); err == nil {
			t.Fatal("stale commit must fail")
		}
		if _, getErr := bkt.Get(KeyCompactedContext); getErr == nil {
			t.Fatal("summary changed despite stale commit")
		}
		stored, _ := bkt.GetCurrentContext("")
		if len(stored) != 5 {
			t.Fatalf("history length = %d, want 5 (old plus append intact)", len(stored))
		}
		if entries, _ := os.ReadDir(archiveDir); len(entries) != 0 {
			t.Fatalf("archive must not run after stale commit, got %d entries", len(entries))
		}
	})

	t.Run("missing_summary_is_absent_not_error", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9021")
		bkt := bktRaw.(*MockContextBucket)
		storeNHistory(t, bkt, 3)
		m := newCompactionManager(repo)
		plan, err := m.PrepareCompaction(t.Context(), 9021, 50)
		if err != nil {
			t.Fatalf("missing summary must be accepted: %v", err)
		}
		if len(plan.Head) != 1 || len(plan.Tail) != 2 {
			t.Fatalf("split = %d/%d, want 1/2", len(plan.Head), len(plan.Tail))
		}
	})

	t.Run("failed_reads_fail_closed_before_pin_or_plan", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("9022")
		bkt := bktRaw.(*MockContextBucket)
		storeNHistory(t, bkt, 4)
		m := newCompactionManager(repo)

		bkt.SetErrorOnKeyRead(KeyCompactedContext, true)
		if _, err := m.PrepareCompaction(t.Context(), 9022, 50); err == nil {
			t.Fatal("PrepareCompaction must fail when summary read fails")
		}
		if _, err := m.CompactContextWithPinnedMemory(t.Context(), 9022, "pin"); err == nil {
			t.Fatal("pinned compaction must fail when summary read fails")
		}
		if _, getErr := bkt.Get(KeyPinnedMemory); getErr == nil {
			t.Fatal("pinned memory changed despite failed read")
		}
		bkt.SetErrorOnKeyRead(KeyCompactedContext, false)

		bkt.SetErrorOnCompactionRead(true)
		if _, err := m.Build(t.Context(), 9022); err == nil {
			t.Fatal("Build must fail when coherent history read fails")
		}
		if _, err := m.PrepareCompaction(t.Context(), 9022, 50); err == nil {
			t.Fatal("PrepareCompaction must fail when coherent history read fails")
		}
		if _, err := m.CompactContextWithPinnedMemory(t.Context(), 9022, "pin2"); err == nil {
			t.Fatal("pinned compaction must fail when coherent history read fails")
		}
		if _, getErr := bkt.Get(KeyPinnedMemory); getErr == nil {
			t.Fatal("pinned memory changed despite failed history read")
		}
	})

	t.Run("missing_capability_no_fallback", func(t *testing.T) {
		inner := NewMockContextBucket()
		storeNHistory(t, inner, 4)
		legacy := &legacyOnlyBucket{ContextBucket: inner}
		repo := &fixedCtxRepo{MockRepository: NewMockRepository(), bucket: legacy}
		m := newCompactionManager(repo)
		if _, err := m.PrepareCompaction(t.Context(), 9023, 50); err == nil {
			t.Fatal("PrepareCompaction must reject a capability-less bucket")
		}
		if _, err := m.CompactContextWithPinnedMemory(t.Context(), 9023, "pin"); err == nil {
			t.Fatal("pinned compaction must reject a capability-less bucket")
		}
		if _, err := m.Build(t.Context(), 9023); err == nil {
			t.Fatal("Build must reject a capability-less bucket")
		}
		if _, getErr := inner.Get(KeyPinnedMemory); getErr == nil {
			t.Fatal("capability-less path must not write pins")
		}
	})
}

// legacyOnlyBucket exposes only the models.ContextBucket interface methods so
// it deliberately lacks the coherent compaction-state capability.
type legacyOnlyBucket struct {
	models.ContextBucket
}

func TestCompactionSplitGroupsSummaryAndRawArchive(t *testing.T) {
	archiveDir := t.TempDir()
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("9030")
	bkt := bktRaw.(*MockContextBucket)
	if err := bkt.Set(KeyCompactedContext, []byte("PREV-SUMMARY")); err != nil {
		t.Fatal(err)
	}

	userMsg := &models.Message{
		Role:         "user",
		Text:         "question",
		Username:     "alice",
		Timestamp:    "ts-1",
		RelatedMsg:   "REL-TEXT",
		Instructions: "SECRET-INSTR",
		ReplyContext: "REPLY-FACT",
	}
	gen1 := chatGeneration(t, "backend", "model", "", "HIDDEN-REASON",
		chatCall("a", "tool_a", `{"x":1}`),
		chatCall("b", "tool_b", `{"x":2}`),
	)
	resultA := toolResult(t, "a", "tool_a", "RESULT-A-FACT")
	resultB := toolResult(t, "b", "tool_b", "RESULT-B-FACT")
	gen2 := chatGeneration(t, "backend", "model", "", "HIDDEN-REASON-2",
		chatCall("c", "tool_c", "{}"),
		chatCall("d", "tool_d", "{}"),
		chatCall("e", "tool_e", "{}"),
	)
	resultC := toolResult(t, "c", "tool_c", "RESULT-C-FACT")
	resultD := toolResult(t, "d", "tool_d", "RESULT-D-FACT")
	resultE := toolResult(t, "e", "tool_e", "RESULT-E-FACT")
	final := &models.Message{Role: "assistant", Text: "final-answer"}
	rows := []*models.Message{userMsg, gen1, resultA, resultB, gen2, resultC, resultD, resultE, final}
	storeHistory(t, bkt, rows...)

	m := newCompactionManager(repo, WithArchiveDir(archiveDir), WithCharacterName("Bot"))
	plan, err := m.PrepareCompaction(t.Context(), 9030, 60)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}
	// total = 1 synthetic summary + 9 rows = 10; 60% = 6; history cut 5
	// cuts the second completed tool group and advances to 8.
	if len(plan.Tail) != 1 || plan.Tail[0].Text != "final-answer" {
		t.Fatalf("tail = %+v, want only final answer", plan.Tail)
	}
	if len(plan.Head) != 9 {
		t.Fatalf("head length = %d, want 9 (previous summary + 8 raw rows)", len(plan.Head))
	}
	if plan.Head[0].Username != previousSummaryUsername || plan.Head[0].Text != "PREV-SUMMARY" {
		t.Fatalf("head[0] = %+v, want synthetic previous summary", plan.Head[0])
	}
	var summaryText strings.Builder
	for _, msg := range plan.Head[1:] {
		if msg.Instructions != "" || msg.ReasoningContent != "" {
			t.Errorf("summary input carries instructions/reasoning: %+v", msg)
		}
		summaryText.WriteString(msg.Text)
		summaryText.WriteByte('\n')
	}
	summary := summaryText.String()
	for _, marker := range []string{
		"question", "REL-TEXT", "REPLY-FACT",
		"tool_a", "RESULT-A-FACT", "RESULT-B-FACT",
		"tool_e", "RESULT-E-FACT",
	} {
		if !strings.Contains(summary, marker) {
			t.Errorf("summary input missing %q: %s", marker, summary)
		}
	}
	for _, secret := range []string{"SECRET-INSTR", "HIDDEN-REASON"} {
		if strings.Contains(summary, secret) {
			t.Errorf("summary input leaked %q: %s", secret, summary)
		}
	}

	if err := m.CommitCompaction(t.Context(), 9030, "NEW-SUMMARY", plan); err != nil {
		t.Fatalf("CommitCompaction: %v", err)
	}

	stored, err := bkt.GetCurrentContext("")
	if err != nil {
		t.Fatal(err)
	}
	if len(stored) != 1 || stored[0].Text != "final-answer" {
		t.Fatalf("stored tail = %+v", stored)
	}
	if got, _ := bkt.Get(KeyCompactedContext); string(got) != "NEW-SUMMARY" {
		t.Fatalf("summary = %q", string(got))
	}

	chatDir := filepath.Join(archiveDir, "context_9030")
	entries, err := os.ReadDir(chatDir)
	if err != nil {
		t.Fatalf("archive dir: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("archive files = %d, want 1", len(entries))
	}
	archivePath := filepath.Join(chatDir, entries[0].Name())
	dirInfo, err := os.Stat(chatDir)
	if err != nil {
		t.Fatal(err)
	}
	if dirInfo.Mode().Perm()&0o077 != 0 {
		t.Errorf("new archive dir mode = %o, want owner-only", dirInfo.Mode().Perm())
	}
	fileInfo, err := os.Stat(archivePath)
	if err != nil {
		t.Fatal(err)
	}
	if fileInfo.Mode().Perm()&0o077 != 0 {
		t.Errorf("new archive file mode = %o, want owner-only", fileInfo.Mode().Perm())
	}

	raw, err := os.ReadFile(archivePath)
	if err != nil {
		t.Fatal(err)
	}
	lines := bytes.Split(bytes.TrimSuffix(raw, []byte("\n")), []byte("\n"))
	if len(lines) != 8 {
		t.Fatalf("archive lines = %d, want 8 raw head rows (no synthetic summary)", len(lines))
	}
	for i := range 8 {
		want, err := archiveLine(rows[i])
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(lines[i], want) {
			t.Errorf("archive line %d changed raw record:\n got %s\nwant %s", i, lines[i], want)
		}
	}
	if bytes.Contains(raw, []byte("PREV-SUMMARY")) || bytes.Contains(raw, []byte("NEW-SUMMARY")) {
		t.Fatal("archive must not contain previous or new synthetic summaries")
	}
	if !bytes.Contains(raw, []byte("x_unknown")) {
		t.Fatal("archive lost unknown fields from stored record")
	}
}

func TestCompactionArchivePreservesExistingFileMode(t *testing.T) {
	archiveDir := t.TempDir()
	mgr := newManagerWithRepo(NewMockRepository())
	mgr.opts.ArchiveDir = archiveDir

	msgs := []*models.Message{{Role: "user", Text: "one"}}
	mgr.archiveContextMessages(9040, msgs)
	chatDir := filepath.Join(archiveDir, "context_9040")
	entries, err := os.ReadDir(chatDir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("archive setup: entries=%v err=%v", entries, err)
	}
	path := filepath.Join(chatDir, entries[0].Name())
	_ = os.Chmod(path, 0o644)
	if err := os.Chmod(chatDir, 0o755); err != nil {
		t.Fatal(err)
	}

	mgr.archiveContextMessages(9040, []*models.Message{{Role: "user", Text: "two"}})
	fileInfo, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if fileInfo.Mode().Perm() != 0o644 {
		t.Fatalf("existing archive file mode changed to %o, want preserved 644", fileInfo.Mode().Perm())
	}
	dirInfo, err := os.Stat(chatDir)
	if err != nil {
		t.Fatal(err)
	}
	if dirInfo.Mode().Perm() != 0o755 {
		t.Fatalf("existing archive dir mode changed to %o, want preserved 755", dirInfo.Mode().Perm())
	}
}

func TestCompactionBuildStaticChangeUsesSnapshotAndCommitsAtomically(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "RULE")
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("9050")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt,
		&models.Message{Role: "user", Text: "one"},
		&models.Message{Role: "assistant", Text: "two"},
	)
	root, leaves, err := computeContextMerkle("OLD", "", "", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	stale, err := encodeMerkleEnvelope(root, leaves)
	if err != nil {
		t.Fatal(err)
	}
	if err := bkt.Set(KeyMerkleTree, stale); err != nil {
		t.Fatal(err)
	}

	archiveDir := t.TempDir()
	m := New(repo, WithSystemPrompt("NEW"), WithRulesDir(rulesDir), WithEnableMerkleCompaction(true), WithArchiveDir(archiveDir))
	res, err := m.Build(t.Context(), 9050)
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if res.Status != BuildStatusPendingCompaction {
		t.Fatalf("Status = %s, want pending", res.Status)
	}
	if err := m.CommitCompaction(t.Context(), 9050, "summary", res.PendingCompaction); err != nil {
		t.Fatalf("CommitCompaction: %v", err)
	}
	got, err := bkt.Get(KeyMerkleTree)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(got, stale) {
		t.Fatal("baseline was not updated in the commit")
	}
}

func TestCompactionBuildStaticChangeFailsClosedOnBaselineReadError(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "RULE")
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("9051")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "one"})
	bkt.SetErrorOnKeyRead(KeyMerkleTree, true)
	m := New(repo, WithSystemPrompt("NEW"), WithRulesDir(rulesDir), WithEnableMerkleCompaction(true))
	if _, err := m.Build(t.Context(), 9051); err == nil {
		t.Fatal("Build must fail when baseline read fails")
	}
	if _, getErr := bkt.Get(KeyCompactedContext); getErr == nil {
		t.Fatal("summary must not be written on baseline read failure")
	}
}

func TestCompactionSplitAdvanceTable(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("9060")
	bkt := bktRaw.(*MockContextBucket)
	gen := chatGeneration(t, "b", "m", "", "", chatCall("a", "f", "{}"), chatCall("b", "f", "{}"))
	rows := []*models.Message{
		{Role: "user", Text: "u"},
		gen,
		toolResult(t, "a", "f", "a"),
		toolResult(t, "b", "f", "b"),
		{Role: "assistant", Text: "done"},
	}
	storeHistory(t, bkt, rows...)
	m := newCompactionManager(repo)
	for _, tc := range []struct {
		pct  int
		head int
	}{{20, 1}, {40, 4}, {60, 4}, {80, 4}, {100, 5}} {
		plan, err := m.PrepareCompaction(t.Context(), 9060, tc.pct)
		if err != nil {
			t.Fatalf("pct %d: %v", tc.pct, err)
		}
		if len(plan.Head) != tc.head {
			t.Errorf("pct %d head = %d, want %d", tc.pct, len(plan.Head), tc.head)
		}
	}
}
