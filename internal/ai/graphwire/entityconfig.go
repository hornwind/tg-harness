package graphwire

import (
	"fmt"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/pkg/config"
)

const opValidateEntityTypes = "graphwire-validate-entity-types"

// ValidateEntityTypes checks the decoded custom entity-type list and the
// global exclusion list against the entity-type configuration semantics
// before anything is converted into engine maps: names are safe labels,
// unique, and never the built-in Entity label; names and descriptions fit
// their byte caps; excluded names are unique and each is the built-in
// Entity or a configured custom name. An empty list is valid and keeps
// the built-in Entity type. Caps are measured in UTF-8 bytes; the walk
// stays in decoded order so the error names the first offending entry.
func ValidateEntityTypes(list []config.GraphMemoryEntityTypeConfig, excluded []string, nameCap, descriptionCap int) error {
	seen := make(map[string]struct{}, len(list))
	for _, entry := range list {
		if entry.Name == "Entity" {
			return grapherr.NewValidationError(opValidateEntityTypes, fmt.Sprintf(
				"custom entity type %q collides with the built-in Entity label reserved for the fallback type; rename the custom type",
				entry.Name))
		}
		if err := models.ValidateLabel(entry.Name); err != nil {
			return grapherr.NewValidationError(opValidateEntityTypes, fmt.Sprintf(
				"custom entity type %q is not a safe label: %s",
				entry.Name, err.Error()))
		}
		if _, dup := seen[entry.Name]; dup {
			return grapherr.NewValidationError(opValidateEntityTypes, fmt.Sprintf(
				"custom entity type %q is configured more than once; custom entity type names must be unique",
				entry.Name))
		}
		if len(entry.Name) > nameCap {
			return grapherr.NewValidationError(opValidateEntityTypes, fmt.Sprintf(
				"custom entity type name %q is %d bytes, over the %d-byte limit; shorten the name",
				entry.Name, len(entry.Name), nameCap))
		}
		if len(entry.Description) > descriptionCap {
			return grapherr.NewValidationError(opValidateEntityTypes, fmt.Sprintf(
				"custom entity type %q has a %d-byte description, over the %d-byte limit; shorten the description",
				entry.Name, len(entry.Description), descriptionCap))
		}
		seen[entry.Name] = struct{}{}
	}
	seenExcluded := make(map[string]struct{}, len(excluded))
	for _, name := range excluded {
		if _, dup := seenExcluded[name]; dup {
			return grapherr.NewValidationError(opValidateEntityTypes, fmt.Sprintf(
				"entity type %q is excluded more than once; excluded entity type names must be unique",
				name))
		}
		if name != "Entity" {
			if _, known := seen[name]; !known {
				return grapherr.NewValidationError(opValidateEntityTypes, fmt.Sprintf(
					"excluded entity type %q is neither the built-in Entity nor a configured custom entity type; remove it from the exclusions or configure the type",
					name))
			}
		}
		seenExcluded[name] = struct{}{}
	}
	return nil
}
