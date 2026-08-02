package ctxbuild

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// emptyRulesIndex returns a non-nil index with no rules. Shared by the
// empty-string-dir, missing-dir, and no-markdown-files code paths so they
// cannot drift.
func emptyRulesIndex() *RulesIndex {
	return &RulesIndex{
		Rules: []Rule{},
	}
}

// loadRulesIndex loads rule files from dir (top-level *.md only), sorts them
// lexically by filename, and returns the sorted index.
//
// Empty/missing dir returns an empty index (no error).
// An unreadable file is a hard actionable error (fail closed) -- it is never
// silently skipped, because serving context under a partial rule set would
// silently change the injected rules without the merkle gate noticing.
func loadRulesIndex(dir string, logger *logging.Logger) (*RulesIndex, error) {
	if dir == "" {
		return emptyRulesIndex(), nil
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		// Directory set but missing/unreadable -- warn, return empty, no error.
		if logger != nil {
			logger.WithString("rulesDir", dir).
				WithError(err).
				Warn("rules directory not accessible, no rules will be injected")
		}
		return emptyRulesIndex(), nil
	}

	// Filter to *.md (top-level only; subdirectories are skipped).
	var names []string
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		if !strings.HasSuffix(entry.Name(), ".md") {
			continue
		}
		names = append(names, entry.Name())
	}

	// Sort lexically by filename (D7: rule10.md before rule2.md).
	slices.Sort(names)

	rules := make([]Rule, 0, len(names))
	for _, name := range names {
		fullPath := filepath.Join(dir, name)
		content, err := os.ReadFile(fullPath)
		if err != nil {
			return nil, rulesLoadError(name, dir, err)
		}
		rules = append(rules, Rule{
			Name:    strings.TrimSuffix(name, ".md"),
			Content: string(content),
		})
	}

	return &RulesIndex{
		Rules: rules,
	}, nil
}

// rulesToMessages converts a RulesIndex into system messages in the injection
// format (spec line 482). Each rule becomes one message:
//
//	<rule name="RULE_NAME">
//	CONTENT
//	</rule>
//
// Rules are emitted in sorted order. A nil or empty index returns nil so the
// caller can treat the result as "no rules to inject".
func rulesToMessages(idx *RulesIndex) []*models.Message {
	if idx == nil || len(idx.Rules) == 0 {
		return nil
	}
	msgs := make([]*models.Message, 0, len(idx.Rules))
	for _, r := range idx.Rules {
		msgs = append(msgs, &models.Message{
			Role: "system",
			Text: fmt.Sprintf("<rule name=\"%s\">\n%s\n</rule>", r.Name, r.Content),
		})
	}
	return msgs
}
