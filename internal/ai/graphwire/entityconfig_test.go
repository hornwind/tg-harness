package graphwire

import (
	"errors"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/pkg/config"
)

func TestValidateEntityTypes(t *testing.T) {
	t.Parallel()
	const (
		nameCap        = 64
		descriptionCap = 4096
	)
	oneValid := []config.GraphMemoryEntityTypeConfig{{Name: "Person", Description: "A real person"}}
	tests := []struct {
		name     string
		list     []config.GraphMemoryEntityTypeConfig
		excluded []string
		wantErr  bool
	}{
		{name: "empty list and empty exclusions are valid"},
		{name: "typical valid list", list: []config.GraphMemoryEntityTypeConfig{
			{Name: "Person", Description: "A real person"},
			{Name: "Place", Description: "A location"},
		}},
		{name: "excluding the built-in Entity is valid", list: oneValid, excluded: []string{"Entity"}},
		{name: "excluding a configured custom name is valid", list: oneValid, excluded: []string{"Person"}},
		{name: "values exactly at caps are valid", list: []config.GraphMemoryEntityTypeConfig{
			{Name: strings.Repeat("a", nameCap), Description: strings.Repeat("d", descriptionCap)},
		}},
		{name: "Entity as a custom name is rejected", list: []config.GraphMemoryEntityTypeConfig{
			{Name: "Entity", Description: "the fallback type"},
		}, wantErr: true},
		{name: "unsafe label is rejected", list: []config.GraphMemoryEntityTypeConfig{
			{Name: "not a label"},
		}, wantErr: true},
		{name: "duplicate names are rejected", list: []config.GraphMemoryEntityTypeConfig{
			{Name: "Person"},
			{Name: "Person"},
		}, wantErr: true},
		{name: "oversized name is rejected", list: []config.GraphMemoryEntityTypeConfig{
			{Name: strings.Repeat("a", nameCap+1)},
		}, wantErr: true},
		{name: "oversized description is rejected", list: []config.GraphMemoryEntityTypeConfig{
			{Name: "Person", Description: strings.Repeat("d", descriptionCap+1)},
		}, wantErr: true},
		{name: "duplicate exclusions are rejected", list: oneValid, excluded: []string{"Person", "Person"}, wantErr: true},
		{name: "unknown exclusion is rejected", list: oneValid, excluded: []string{"Ghost"}, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			err := ValidateEntityTypes(tt.list, tt.excluded, nameCap, descriptionCap)
			if !tt.wantErr {
				if err != nil {
					t.Fatalf("ValidateEntityTypes: unexpected error: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatal("ValidateEntityTypes: expected a validation error, got nil")
			}
			e, ok := errors.AsType[*grapherr.Error](err)
			if !ok {
				t.Fatalf("ValidateEntityTypes: error is %T, want *grapherr.Error", err)
			}
			if e.Kind != grapherr.KindValidation {
				t.Fatalf("ValidateEntityTypes: kind = %d, want KindValidation", e.Kind)
			}
		})
	}
}
