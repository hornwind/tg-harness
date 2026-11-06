package search

import (
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// Episode and community scope take no filters: no such filter type may
// exist in this package's exported surface, and the filter-suffixed
// surface is exactly the four owned names. Asserted against the parsed
// package sources so the check is compile-level, not name-based.
func TestNoFilterTypesForEpisodeOrCommunity(t *testing.T) {
	t.Parallel()
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	exported := map[string]bool{}
	for _, entry := range entries {
		name := entry.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(token.NewFileSet(), name, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		for _, decl := range file.Decls {
			gen, ok := decl.(*ast.GenDecl)
			if !ok {
				continue
			}
			for _, spec := range gen.Specs {
				typeSpec, ok := spec.(*ast.TypeSpec)
				if !ok || !typeSpec.Name.IsExported() {
					continue
				}
				exported[typeSpec.Name.Name] = true
			}
		}
	}
	for _, forbidden := range []string{"SearchFilters", "PropertyFilter", "EpisodeSearchFilter", "CommunitySearchFilter"} {
		if exported[forbidden] {
			t.Errorf("exported type %s must not exist: episode and community scopes take no filters and property filters are dropped", forbidden)
		}
	}
	for name := range exported {
		if strings.HasSuffix(name, "Filter") && !slices.Contains([]string{"DateFilter", "EdgeSearchFilter", "Filter", "NodeSearchFilter"}, name) {
			t.Errorf("unexpected exported filter type %s: every filter-suffixed type must be one of the four owned names", name)
		}
	}
}

// A null-check operator without a date is valid; a value operator
// without one is a validation error.
func TestDateFilterValidation(t *testing.T) {
	t.Parallel()
	if err := (DateFilter{Op: DateIsNull}).Validate(); err != nil {
		t.Errorf("nil date with IS NULL must be valid, got %v", err)
	}
	if err := (DateFilter{Op: DateIsNotNull}).Validate(); err != nil {
		t.Errorf("nil date with IS NOT NULL must be valid, got %v", err)
	}
	err := (DateFilter{Op: DateGt}).Validate()
	if err == nil {
		t.Fatal("nil date with > must be a validation error")
	}
	if graphErr, ok := errors.AsType[*grapherr.Error](err); !ok || graphErr.Kind != grapherr.KindValidation {
		t.Errorf("want a validation-kind error, got %v", err)
	}
	bad := &EdgeSearchFilter{ValidAt: [][]DateFilter{{{Op: DateEq}}}}
	if err := bad.Validate(); err == nil {
		t.Error("EdgeSearchFilter.Validate must reject a value operator without a date")
	}
}
