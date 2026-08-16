package memorygraph

import (
	"github.com/stretchr/testify/assert"
	"testing"
)

func TestValidationWithGoPlaygroundValidator(t *testing.T) {
	tests := []struct {
		name        string
		entity      *Entity
		expectError bool
		description string
	}{
		{
			name: "valid entity",
			entity: &Entity{
				ID:           "user-123",
				Name:         "Alice Johnson",
				EntityType:   "person",
				Observations: []string{"joined chat", "asked question"},
			},
			expectError: false,
			description: "Entity with all required fields should be valid",
		},
		{
			name: "valid entity with empty observations",
			entity: &Entity{
				ID:           "team-456",
				Name:         "Development Team",
				EntityType:   "group",
				Observations: []string{},
			},
			expectError: false,
			description: "Entity with empty observations slice should be valid",
		},
		{
			name: "invalid entity - missing ID",
			entity: &Entity{
				ID:           "",
				Name:         "Alice Johnson",
				EntityType:   "person",
				Observations: []string{"joined chat"},
			},
			expectError: true,
			description: "Entity with empty ID should fail validation",
		},
		{
			name: "invalid entity - missing name",
			entity: &Entity{
				ID:           "user-123",
				Name:         "",
				EntityType:   "person",
				Observations: []string{"joined chat"},
			},
			expectError: true,
			description: "Entity with empty name should fail validation",
		},
		{
			name: "invalid entity - missing entity type",
			entity: &Entity{
				ID:           "user-123",
				Name:         "Alice Johnson",
				EntityType:   "",
				Observations: []string{"joined chat"},
			},
			expectError: true,
			description: "Entity with empty entity type should fail validation",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.entity.Validate()

			if tt.expectError {
				assert.Error(t, err, tt.description)
				assert.Contains(t, err.Error(), "failed on the 'required' tag", tt.description)
			} else {
				assert.NoError(t, err, tt.description)
			}
		})
	}
}

func TestRelationValidationWithGoPlaygroundValidator(t *testing.T) {
	tests := []struct {
		name        string
		relation    *Relation
		expectError bool
		description string
	}{
		{
			name: "valid relation",
			relation: &Relation{
				ID:           "rel-123",
				FromEntityID: "user-123",
				ToEntityID:   "team-456",
				RelationType: "member_of",
			},
			expectError: false,
			description: "Relation with required fields should be valid",
		},
		{
			name: "valid relation without relation type",
			relation: &Relation{
				ID:           "rel-456",
				FromEntityID: "user-123",
				ToEntityID:   "team-456",
				RelationType: "",
			},
			expectError: false,
			description: "Relation without relation type should be valid",
		},
		{
			name: "invalid relation - missing ID",
			relation: &Relation{
				ID:           "",
				FromEntityID: "user-123",
				ToEntityID:   "team-456",
				RelationType: "member_of",
			},
			expectError: true,
			description: "Relation with empty ID should fail validation",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.relation.Validate()

			if tt.expectError {
				assert.Error(t, err, tt.description)
			} else {
				assert.NoError(t, err, tt.description)
			}
		})
	}
}

func TestObservationValidationWithGoPlaygroundValidator(t *testing.T) {
	tests := []struct {
		name        string
		observation *Observation
		expectError bool
		description string
	}{
		{
			name: "valid observation",
			observation: &Observation{
				ID:       "obs-123",
				EntityID: "user-123",
				Content:  "expressed interest in machine learning",
			},
			expectError: false,
			description: "Observation with all fields should be valid",
		},
		{
			name: "invalid observation - missing ID",
			observation: &Observation{
				ID:       "",
				EntityID: "user-123",
				Content:  "expressed interest in machine learning",
			},
			expectError: true,
			description: "Observation with empty ID should fail validation",
		},
		{
			name: "invalid observation - missing entity ID",
			observation: &Observation{
				ID:       "obs-123",
				EntityID: "",
				Content:  "expressed interest in machine learning",
			},
			expectError: true,
			description: "Observation with empty entity ID should fail validation",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.observation.Validate()

			if tt.expectError {
				assert.Error(t, err, tt.description)
			} else {
				assert.NoError(t, err, tt.description)
			}
		})
	}
}
