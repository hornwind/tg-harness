package memorygraph

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestEntity_Validate(t *testing.T) {
	tests := []struct {
		name    string
		entity  *Entity
		wantErr bool
		errMsg  string
	}{
		{
			name: "valid entity",
			entity: &Entity{
				ID:           "user-123",
				Name:         "Alice Johnson",
				EntityType:   "person",
				Observations: []string{"joined chat", "asked question"},
			},
			wantErr: false,
		},
		{
			name: "valid entity with empty observations",
			entity: &Entity{
				ID:           "team-456",
				Name:         "Development Team",
				EntityType:   "group",
				Observations: []string{},
			},
			wantErr: false,
		},
		{
			name: "invalid entity - empty ID",
			entity: &Entity{
				ID:           "",
				Name:         "Alice Johnson",
				EntityType:   "person",
				Observations: []string{"joined chat"},
			},
			wantErr: true,
			errMsg:  "Entity.ID",
		},
		{
			name: "invalid entity - empty name",
			entity: &Entity{
				ID:           "user-123",
				Name:         "",
				EntityType:   "person",
				Observations: []string{"joined chat"},
			},
			wantErr: true,
			errMsg:  "Entity.Name",
		},
		{
			name: "invalid entity - empty entity type",
			entity: &Entity{
				ID:           "user-123",
				Name:         "Alice Johnson",
				EntityType:   "",
				Observations: []string{"joined chat"},
			},
			wantErr: true,
			errMsg:  "Entity.EntityType",
		},
		{
			name: "invalid entity - all required fields empty",
			entity: &Entity{
				ID:           "",
				Name:         "",
				EntityType:   "",
				Observations: []string{"observation"},
			},
			wantErr: true,
			errMsg:  "Entity.ID",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.entity.Validate()
			if (err != nil) != tt.wantErr {
				t.Errorf("Entity.Validate() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if tt.wantErr && tt.errMsg != "" {
				if !strings.Contains(err.Error(), tt.errMsg) {
					t.Errorf("Entity.Validate() error message = %q, want to contain %q", err.Error(), tt.errMsg)
				}
			}
		})
	}
}

func TestEntity_MarshalJSON(t *testing.T) {
	tests := []struct {
		name    string
		entity  *Entity
		want    string
		wantErr bool
	}{
		{
			name: "complete entity",
			entity: &Entity{
				ID:           "user-123",
				Name:         "Alice Johnson",
				EntityType:   "person",
				Observations: []string{"joined chat", "asked question"},
			},
			want:    `{"id":"user-123","name":"Alice Johnson","entity_type":"person","observations":["joined chat","asked question"]}`,
			wantErr: false,
		},
		{
			name: "entity with empty observations",
			entity: &Entity{
				ID:           "team-456",
				Name:         "Development Team",
				EntityType:   "group",
				Observations: []string{},
			},
			want:    `{"id":"team-456","name":"Development Team","entity_type":"group","observations":[]}`,
			wantErr: false,
		},
		{
			name: "minimal entity",
			entity: &Entity{
				ID:           "entity-789",
				Name:         "Test Entity",
				EntityType:   "test",
				Observations: []string{},
			},
			want:    `{"id":"entity-789","name":"Test Entity","entity_type":"test","observations":[]}`,
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := json.Marshal(tt.entity)
			if (err != nil) != tt.wantErr {
				t.Errorf("Entity.MarshalJSON() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !reflect.DeepEqual(got, []byte(tt.want)) {
				t.Errorf("Entity.MarshalJSON() = %v, want %v", string(got), tt.want)
			}
		})
	}
}

func TestEntity_UnmarshalJSON(t *testing.T) {
	tests := []struct {
		name    string
		data    string
		want    *Entity
		wantErr bool
	}{
		{
			name: "complete entity",
			data: `{"id":"user-123","name":"Alice Johnson","entity_type":"person","observations":["joined chat","asked question"]}`,
			want: &Entity{
				ID:           "user-123",
				Name:         "Alice Johnson",
				EntityType:   "person",
				Observations: []string{"joined chat", "asked question"},
			},
			wantErr: false,
		},
		{
			name: "entity with empty observations",
			data: `{"id":"team-456","name":"Development Team","entity_type":"group","observations":[]}`,
			want: &Entity{
				ID:           "team-456",
				Name:         "Development Team",
				EntityType:   "group",
				Observations: []string{},
			},
			wantErr: false,
		},
		{
			name:    "invalid json",
			data:    `{"id":"user-123","name":"Alice Johnson","entity_type":"person","observations":["joined chat","asked question"`,
			want:    nil,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var entity Entity
			err := json.Unmarshal([]byte(tt.data), &entity)
			if (err != nil) != tt.wantErr {
				t.Errorf("Entity.UnmarshalJSON() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !tt.wantErr && !reflect.DeepEqual(&entity, tt.want) {
				t.Errorf("Entity.UnmarshalJSON() = %v, want %v", &entity, tt.want)
			}
		})
	}
}

func TestEntity_String(t *testing.T) {
	tests := []struct {
		name   string
		entity *Entity
		want   string
	}{
		{
			name: "entity with observations",
			entity: &Entity{
				ID:           "user-123",
				Name:         "Alice Johnson",
				EntityType:   "person",
				Observations: []string{"joined chat", "asked question"},
			},
			want: "Entity{ID: user-123, Name: Alice Johnson, Type: person, Observations: 2}",
		},
		{
			name: "entity with empty observations",
			entity: &Entity{
				ID:           "team-456",
				Name:         "Development Team",
				EntityType:   "group",
				Observations: []string{},
			},
			want: "Entity{ID: team-456, Name: Development Team, Type: group, Observations: 0}",
		},
		{
			name: "nil observations slice",
			entity: &Entity{
				ID:           "entity-789",
				Name:         "Test Entity",
				EntityType:   "test",
				Observations: nil,
			},
			want: "Entity{ID: entity-789, Name: Test Entity, Type: test, Observations: 0}",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.entity.String(); got != tt.want {
				t.Errorf("Entity.String() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestEntity_JSONRoundTrip(t *testing.T) {
	tests := []struct {
		name   string
		entity *Entity
	}{
		{
			name: "complete entity",
			entity: &Entity{
				ID:           "user-123",
				Name:         "Alice Johnson",
				EntityType:   "person",
				Observations: []string{"joined chat", "asked question"},
			},
		},
		{
			name: "entity with empty observations",
			entity: &Entity{
				ID:           "team-456",
				Name:         "Development Team",
				EntityType:   "group",
				Observations: []string{},
			},
		},
		{
			name: "minimal entity",
			entity: &Entity{
				ID:           "entity-789",
				Name:         "Test Entity",
				EntityType:   "test",
				Observations: nil,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Marshal to JSON
			data, err := json.Marshal(tt.entity)
			if err != nil {
				t.Fatalf("Failed to marshal: %v", err)
			}

			// Unmarshal back to struct
			var roundTrip Entity
			if err := json.Unmarshal(data, &roundTrip); err != nil {
				t.Fatalf("Failed to unmarshal: %v", err)
			}

			// Compare original and round-trip
			if !reflect.DeepEqual(tt.entity, &roundTrip) {
				t.Errorf("Round-trip mismatch: original=%v, roundTrip=%v", tt.entity, roundTrip)
			}
		})
	}
}

func TestRelation_Validate(t *testing.T) {
	tests := []struct {
		name     string
		relation *Relation
		wantErr  bool
		errMsg   string
	}{
		{
			name: "valid relation",
			relation: &Relation{
				ID:           "rel-123",
				FromEntityID: "user-456",
				ToEntityID:   "team-789",
				RelationType: "member_of",
			},
			wantErr: false,
		},
		{
			name: "valid relation with empty relation type",
			relation: &Relation{
				ID:           "rel-456",
				FromEntityID: "entity-1",
				ToEntityID:   "entity-2",
				RelationType: "",
			},
			wantErr: false, // RelationType is optional
		},
		{
			name: "invalid relation - empty ID",
			relation: &Relation{
				ID:           "",
				FromEntityID: "user-456",
				ToEntityID:   "team-789",
				RelationType: "member_of",
			},
			wantErr: true,
			errMsg:  "Relation.ID",
		},
		{
			name: "invalid relation - empty from entity ID",
			relation: &Relation{
				ID:           "rel-123",
				FromEntityID: "",
				ToEntityID:   "team-789",
				RelationType: "member_of",
			},
			wantErr: true,
			errMsg:  "Relation.FromEntityID",
		},
		{
			name: "invalid relation - empty to entity ID",
			relation: &Relation{
				ID:           "rel-123",
				FromEntityID: "user-456",
				ToEntityID:   "",
				RelationType: "member_of",
			},
			wantErr: true,
			errMsg:  "Relation.ToEntityID",
		},
		{
			name: "invalid relation - all required fields empty",
			relation: &Relation{
				ID:           "",
				FromEntityID: "",
				ToEntityID:   "",
				RelationType: "some_type",
			},
			wantErr: true,
			errMsg:  "Relation.ID",
		},
		{
			name: "invalid relation - same entity for from and to",
			relation: &Relation{
				ID:           "rel-123",
				FromEntityID: "entity-456",
				ToEntityID:   "entity-456",
				RelationType: "self_relation",
			},
			wantErr: false, // This is allowed (no validation prevents self-relation)
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.relation.Validate()
			if (err != nil) != tt.wantErr {
				t.Errorf("Relation.Validate() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if tt.wantErr && tt.errMsg != "" {
				if !strings.Contains(err.Error(), tt.errMsg) {
					t.Errorf("Relation.Validate() error message = %q, want to contain %q", err.Error(), tt.errMsg)
				}
			}
		})
	}
}

func TestObservation_Validate(t *testing.T) {
	tests := []struct {
		name        string
		observation *Observation
		wantErr     bool
		errMsg      string
	}{
		{
			name: "valid observation",
			observation: &Observation{
				ID:       "obs-123",
				EntityID: "user-456",
				Content:  "joined the chat room",
			},
			wantErr: false,
		},
		{
			name: "valid observation with empty content",
			observation: &Observation{
				ID:       "obs-456",
				EntityID: "user-456",
				Content:  "",
			},
			wantErr: true, // Content is required
			errMsg:  "Observation.Content",
		},
		{
			name: "invalid observation - empty ID",
			observation: &Observation{
				ID:       "",
				EntityID: "user-456",
				Content:  "joined the chat room",
			},
			wantErr: true,
			errMsg:  "Observation.ID",
		},
		{
			name: "invalid observation - empty entity ID",
			observation: &Observation{
				ID:       "obs-123",
				EntityID: "",
				Content:  "joined the chat room",
			},
			wantErr: true,
			errMsg:  "Observation.EntityID",
		},
		{
			name: "invalid observation - all required fields empty",
			observation: &Observation{
				ID:       "",
				EntityID: "",
				Content:  "some content",
			},
			wantErr: true,
			errMsg:  "Observation.ID",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.observation.Validate()
			if (err != nil) != tt.wantErr {
				t.Errorf("Observation.Validate() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if tt.wantErr && tt.errMsg != "" {
				if !strings.Contains(err.Error(), tt.errMsg) {
					t.Errorf("Observation.Validate() error message = %q, want to contain %q", err.Error(), tt.errMsg)
				}
			}
		})
	}
}

func TestRelation_MarshalJSON(t *testing.T) {
	tests := []struct {
		name     string
		relation *Relation
		want     string
		wantErr  bool
	}{
		{
			name: "complete relation",
			relation: &Relation{
				ID:           "rel-123",
				FromEntityID: "user-456",
				ToEntityID:   "team-789",
				RelationType: "member_of",
			},
			want:    `{"id":"rel-123","from_entity":"user-456","to_entity":"team-789","relation_type":"member_of"}`,
			wantErr: false,
		},
		{
			name: "relation with empty relation type",
			relation: &Relation{
				ID:           "rel-456",
				FromEntityID: "entity-1",
				ToEntityID:   "entity-2",
				RelationType: "",
			},
			want:    `{"id":"rel-456","from_entity":"entity-1","to_entity":"entity-2","relation_type":""}`,
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := json.Marshal(tt.relation)
			if (err != nil) != tt.wantErr {
				t.Errorf("Relation.MarshalJSON() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !reflect.DeepEqual(got, []byte(tt.want)) {
				t.Errorf("Relation.MarshalJSON() = %v, want %v", string(got), tt.want)
			}
		})
	}
}

func TestObservation_MarshalJSON(t *testing.T) {
	tests := []struct {
		name        string
		observation *Observation
		want        string
		wantErr     bool
	}{
		{
			name: "complete observation",
			observation: &Observation{
				ID:       "obs-123",
				EntityID: "user-456",
				Content:  "joined the chat room",
			},
			want:    `{"id":"obs-123","entity_id":"user-456","content":"joined the chat room"}`,
			wantErr: false,
		},
		{
			name: "observation with empty content",
			observation: &Observation{
				ID:       "obs-456",
				EntityID: "user-456",
				Content:  "",
			},
			want:    `{"id":"obs-456","entity_id":"user-456","content":""}`,
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := json.Marshal(tt.observation)
			if (err != nil) != tt.wantErr {
				t.Errorf("Observation.MarshalJSON() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !reflect.DeepEqual(got, []byte(tt.want)) {
				t.Errorf("Observation.MarshalJSON() = %v, want %v", string(got), tt.want)
			}
		})
	}
}

func TestRelation_String(t *testing.T) {
	tests := []struct {
		name     string
		relation *Relation
		want     string
	}{
		{
			name: "complete relation",
			relation: &Relation{
				ID:           "rel-123",
				FromEntityID: "user-456",
				ToEntityID:   "team-789",
				RelationType: "member_of",
			},
			want: "Relation{ID: rel-123, From: user-456, To: team-789, Type: member_of}",
		},
		{
			name: "relation with empty fields",
			relation: &Relation{
				ID:           "rel-456",
				FromEntityID: "",
				ToEntityID:   "",
				RelationType: "",
			},
			want: "Relation{ID: rel-456, From: , To: , Type: }",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.relation.String(); got != tt.want {
				t.Errorf("Relation.String() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestObservation_String(t *testing.T) {
	tests := []struct {
		name        string
		observation *Observation
		want        string
	}{
		{
			name: "complete observation",
			observation: &Observation{
				ID:       "obs-123",
				EntityID: "user-456",
				Content:  "joined the chat room",
			},
			want: "Observation{ID: obs-123, Entity: user-456, Content: joined the chat room}",
		},
		{
			name: "observation with empty content",
			observation: &Observation{
				ID:       "obs-456",
				EntityID: "user-456",
				Content:  "",
			},
			want: "Observation{ID: obs-456, Entity: user-456, Content: }",
		},
		{
			name: "observation with empty fields",
			observation: &Observation{
				ID:       "obs-789",
				EntityID: "",
				Content:  "some content",
			},
			want: "Observation{ID: obs-789, Entity: , Content: some content}",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.observation.String(); got != tt.want {
				t.Errorf("Observation.String() = %q, want %q", got, tt.want)
			}
		})
	}
}
