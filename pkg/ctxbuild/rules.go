package ctxbuild

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// computeRulesSHA computes a deterministic SHA-256 hex digest over the ordered
// concatenation of rules. Each rule contributes the logical pre-image
// "<name>\n---\n<content>\n===\n" (load-bearing separators from spec line 447).
// An empty (or nil) slice yields the hash of zero bytes -- the constant
// baseline for "no rules configured".
func computeRulesSHA(rules []Rule) string {
	h := sha256.New()
	for _, r := range rules {
		fmt.Fprintf(h, "%s\n---\n%s\n===\n", r.Name, r.Content)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// emptyRulesIndex returns a non-nil index with no rules and the constant empty
// SHA. Shared by the empty-string-dir, missing-dir, and no-markdown-files
// code paths so they cannot drift.
func emptyRulesIndex() *RulesIndex {
	return &RulesIndex{
		Rules: []Rule{},
		SHA:   computeRulesSHA(nil),
	}
}

// loadRulesIndex loads rule files from dir (top-level *.md only), sorts them
// lexically by filename, and computes the deterministic SHA-256 digest.
//
// Empty/missing dir returns an empty index with a constant SHA (no error).
// An unreadable file is a hard actionable error (fail closed) -- it is never
// silently skipped, because recomputing the SHA over only the readable subset
// would silently serve context under an untracked rule set.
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
		SHA:   computeRulesSHA(rules),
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
