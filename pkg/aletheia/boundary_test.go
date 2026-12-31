package aletheia

import (
	"fmt"
	"go/parser"
	"go/token"
	"os"
	"strings"
	"testing"
)

// TestProductionImportBoundary parses every non-test Go file in this package
// and rejects production imports that would couple the solver to application
// adapters, global runtime state or its own model client or scheduler.
func TestProductionImportBoundary(t *testing.T) {
	forbidden := []string{
		"github.com/hornwind/tg-harness/internal/ai/agents",
		"github.com/hornwind/tg-harness/internal/ai/tools",
		"github.com/hornwind/tg-harness/internal/ai/requeststate",
		"github.com/hornwind/tg-harness/internal/queuepool",
		"github.com/hornwind/tg-harness/internal/repository",
		"github.com/hornwind/tg-harness/internal/messagestorage",
		"github.com/hornwind/tg-harness/pkg/ctxbuild",
		"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai",
		"github.com/alitto/pond",
	}
	substringForbidden := []string{"telebot", "telegram"}

	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatalf("read package directory: %v", err)
	}
	fset := token.NewFileSet()
	parsed := 0
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, name, nil, parser.ImportsOnly)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		parsed++
		for _, imp := range file.Imports {
			path := strings.Trim(imp.Path.Value, `"`)
			for _, prefix := range forbidden {
				if path == prefix || strings.HasPrefix(path, fmt.Sprintf("%s/", prefix)) {
					t.Errorf("%s imports forbidden production dependency %q", name, path)
				}
			}
			for _, fragment := range substringForbidden {
				if strings.Contains(path, fragment) {
					t.Errorf("%s imports forbidden Telegram dependency %q", name, path)
				}
			}
		}
	}
	if parsed == 0 {
		t.Fatal("parsed no production Go files")
	}
}
