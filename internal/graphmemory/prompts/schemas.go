// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package prompts

import "github.com/hornwind/tg-harness/internal/graphmemory/llm"

// Fixed response schemas of the built-in prompts, matching the pinned
// response models: property order, descriptions, titles, requiredness,
// nullability and array item structure are frozen. Serializing any of
// them reproduces the pinned schema JSON byte for byte (see the
// schemas.json parity fixture).

// ExtractedEntitiesSchema is the response schema of the node extraction
// prompts.
func ExtractedEntitiesSchema() *llm.Schema {
	return &llm.Schema{
		Name: "ExtractedEntities",
		Defs: []llm.Def{{
			Name: "ExtractedEntity",
			Properties: []llm.Property{
				{Name: "name", Type: "string", Required: true, Title: "Name",
					Description: "Name of the extracted entity"},
				{Name: "entity_type_id", Type: "integer", Required: true, Title: "Entity Type Id",
					Description: "ID of the classified entity type. Must be one of the provided entity_type_id integers."},
				{Name: "episode_indices", Type: "array", Title: "Episode Indices",
					Description: "List of episode numbers (0-indexed) this entity was extracted from. When processing a single episode, this should be [0].",
					Items:       &llm.Items{Type: "integer"}},
			},
		}},
		Properties: []llm.Property{{
			Name: "extracted_entities", Type: "array", Required: true, Title: "Extracted Entities",
			Description: "List of extracted entities",
			Items:       &llm.Items{Ref: "ExtractedEntity"},
		}},
	}
}

// ExtractedEdgesSchema is the response schema of the edge extraction
// prompt.
func ExtractedEdgesSchema() *llm.Schema {
	return &llm.Schema{
		Name: "ExtractedEdges",
		Defs: []llm.Def{{
			Name: "Edge",
			Properties: []llm.Property{
				{Name: "source_entity_name", Type: "string", Required: true, Title: "Source Entity Name",
					Description: "The name of the source entity from the ENTITIES list"},
				{Name: "target_entity_name", Type: "string", Required: true, Title: "Target Entity Name",
					Description: "The name of the target entity from the ENTITIES list"},
				{Name: "relation_type", Type: "string", Required: true, Title: "Relation Type",
					Description: "The type of relationship between the entities, in SCREAMING_SNAKE_CASE (e.g., WORKS_AT, LIVES_IN, IS_FRIENDS_WITH)"},
				{Name: "fact", Type: "string", Required: true, Title: "Fact",
					Description: "A natural language description of the relationship between the entities, paraphrased from the source text"},
				{Name: "valid_at", Type: "string", Nullable: true, HasDefault: true, Title: "Valid At",
					Description: "The date and time when the relationship or assertion described by the edge fact became true or was established. Future-tense plans/promises use the statement reference time, not the future occurrence date. Use ISO 8601 format (YYYY-MM-DDTHH:MM:SS.SSSSSSZ)"},
				{Name: "invalid_at", Type: "string", Nullable: true, HasDefault: true, Title: "Invalid At",
					Description: "The date and time when the relationship described by the edge fact stopped being true or ended. Soft deadlines are not invalid_at values. Use ISO 8601 format (YYYY-MM-DDTHH:MM:SS.SSSSSSZ)"},
				{Name: "episode_indices", Type: "array", Title: "Episode Indices",
					Description: "List of episode numbers (0-indexed) that this fact was derived from. When processing a single episode, this should be [0].",
					Items:       &llm.Items{Type: "integer"}},
			},
		}},
		Properties: []llm.Property{{
			Name: "edges", Type: "array", Required: true, Title: "Edges",
			Items: &llm.Items{Ref: "Edge"},
		}},
	}
}

// CombinedExtractionSchema is the response schema of the combined node
// and edge extraction prompt.
func CombinedExtractionSchema() *llm.Schema {
	return &llm.Schema{
		Name:        "CombinedExtraction",
		Description: "Combined node and edge extraction response.",
		Defs: []llm.Def{
			{
				Name:        "CombinedEntity",
				Description: "Entity extracted by the combined node+edge extraction prompt.",
				Properties: []llm.Property{
					{Name: "name", Type: "string", Required: true, Title: "Name",
						Description: "Name of the extracted entity"},
					{Name: "entity_type_id", Type: "integer", Required: true, Title: "Entity Type Id",
						Description: "ID of the classified entity type. Must be one of the provided entity_type_id integers."},
				},
			},
			{
				Name:        "CombinedFact",
				Description: "Relationship fact extracted by the combined node+edge extraction prompt.",
				Properties: []llm.Property{
					{Name: "source_entity_name", Type: "string", Required: true, Title: "Source Entity Name",
						Description: "The name of the source entity. MUST exactly match an entity `name` in extracted_entities (including value-like endpoints such as versions)."},
					{Name: "target_entity_name", Type: "string", Required: true, Title: "Target Entity Name",
						Description: "The name of the target entity. MUST exactly match an entity `name` in extracted_entities (including value-like endpoints such as versions)."},
					{Name: "relation_type", Type: "string", Required: true, Title: "Relation Type",
						Description: "The type of relationship between the entities, in SCREAMING_SNAKE_CASE (e.g., WORKS_AT, LIVES_IN, IS_FRIENDS_WITH)"},
					{Name: "fact", Type: "string", Required: true, Title: "Fact",
						Description: "A self-contained natural language description of the relationship, paraphrased from the source text with all specific details preserved"},
					{Name: "episode_indices", Type: "array", Title: "Episode Indices",
						Description: "List of episode numbers (0-indexed) that this fact was derived from. When processing a single episode, this should be [0].",
						Items:       &llm.Items{Type: "integer"}},
				},
			},
		},
		Properties: []llm.Property{
			{Name: "extracted_entities", Type: "array", Required: true, Title: "Extracted Entities",
				Description: "List of extracted entities",
				Items:       &llm.Items{Ref: "CombinedEntity"}},
			{Name: "edges", Type: "array", Required: true, Title: "Edges",
				Description: "List of extracted relationship facts",
				Items:       &llm.Items{Ref: "CombinedFact"}},
		},
	}
}

// edgeTimestampsProperties is the shared temporal-bounds property pair
// of the single-fact and batch timestamp schemas.
func edgeTimestampsProperties() []llm.Property {
	return []llm.Property{
		{Name: "valid_at", Type: "string", Nullable: true, HasDefault: true, Title: "Valid At",
			Description: "When the fact became true. Future-tense plans/promises use the reference time, not the future occurrence date. ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z)"},
		{Name: "invalid_at", Type: "string", Nullable: true, HasDefault: true, Title: "Invalid At",
			Description: "When the fact stopped being true. Soft deadlines are not invalid_at values. ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z)"},
	}
}

// EdgeTimestampsSchema is the response schema of the single-fact
// timestamp prompt.
func EdgeTimestampsSchema() *llm.Schema {
	return &llm.Schema{
		Name:        "EdgeTimestamps",
		Description: "Temporal bounds extracted from a fact.",
		Properties:  edgeTimestampsProperties(),
	}
}

// BatchEdgeTimestampsSchema is the response schema of the batch
// timestamp prompt.
func BatchEdgeTimestampsSchema() *llm.Schema {
	return &llm.Schema{
		Name:        "BatchEdgeTimestamps",
		Description: "Temporal bounds for a batch of facts.",
		Defs: []llm.Def{{
			Name:        "EdgeTimestamps",
			Description: "Temporal bounds extracted from a fact.",
			Properties:  edgeTimestampsProperties(),
		}},
		Properties: []llm.Property{{
			Name: "timestamps", Type: "array", Required: true, Title: "Timestamps",
			Description: "Timestamps for each fact, in the same order as the input facts",
			Items:       &llm.Items{Ref: "EdgeTimestamps"},
		}},
	}
}

// NodeDuplicateSchema is the response schema of the single-node dedupe
// prompt: the resolution item definition rendered as a top-level
// schema.
func NodeDuplicateSchema() *llm.Schema {
	def := nodeDuplicateDef()
	return &llm.Schema{Name: def.Name, Properties: def.Properties}
}

// NodeResolutionsSchema is the response schema of the batch node dedupe
// prompt.
func NodeResolutionsSchema() *llm.Schema {
	return &llm.Schema{
		Name: "NodeResolutions",
		Defs: []llm.Def{nodeDuplicateDef()},
		Properties: []llm.Property{{
			Name: "entity_resolutions", Type: "array", Required: true, Title: "Entity Resolutions",
			Description: "List of resolved nodes",
			Items:       &llm.Items{Ref: "NodeDuplicate"},
		}},
	}
}

// nodeDuplicateDef is the shared resolution-item definition of the two
// node dedupe schemas.
func nodeDuplicateDef() llm.Def {
	return llm.Def{
		Name: "NodeDuplicate",
		Properties: []llm.Property{
			{Name: "id", Type: "integer", Required: true, Title: "Id",
				Description: "integer id of the entity"},
			{Name: "name", Type: "string", Required: true, Title: "Name",
				Description: "Name of the entity. Should be the most complete and descriptive name of the entity. Do not include any JSON formatting in the Entity name such as {}."},
			{Name: "duplicate_candidate_id", Type: "integer", Required: true, Title: "Duplicate Candidate Id",
				Description: "candidate_id of the matching EXISTING ENTITY, or -1 if no duplicate exists."},
		},
	}
}

// EdgeDuplicateSchema is the response schema of the edge dedupe prompt.
func EdgeDuplicateSchema() *llm.Schema {
	return &llm.Schema{
		Name: "EdgeDuplicate",
		Properties: []llm.Property{
			{Name: "duplicate_facts", Type: "array", Required: true, Title: "Duplicate Facts",
				Description: "List of idx values of duplicate facts (only from EXISTING FACTS range). Empty list if none.",
				Items:       &llm.Items{Type: "integer"}},
			{Name: "contradicted_facts", Type: "array", Required: true, Title: "Contradicted Facts",
				Description: "List of idx values of contradicted facts (from full idx range). Empty list if none.",
				Items:       &llm.Items{Type: "integer"}},
		},
	}
}

// SummarizedEntitiesSchema is the response schema of the batch summary
// prompts.
func SummarizedEntitiesSchema() *llm.Schema {
	return &llm.Schema{
		Name: "SummarizedEntities",
		Defs: []llm.Def{{
			Name: "SummarizedEntity",
			Properties: []llm.Property{
				{Name: "name", Type: "string", Required: true, Title: "Name",
					Description: "Name of the entity being summarized"},
				{Name: "summary", Type: "string", Required: true, Title: "Summary",
					Description: "Updated summary for the entity"},
			},
		}},
		Properties: []llm.Property{{
			Name: "summaries", Type: "array", Required: true, Title: "Summaries",
			Description: "List of entity summaries. Only include entities that need summary updates.",
			Items:       &llm.Items{Ref: "SummarizedEntity"},
		}},
	}
}

// SummarySchema is the response schema of the summary prompts.
func SummarySchema() *llm.Schema {
	return &llm.Schema{
		Name: "Summary",
		Properties: []llm.Property{{
			Name: "summary", Type: "string", Required: true, Title: "Summary",
			Description: "Summary containing the important information about the entity. Under 1000 characters",
		}},
	}
}

// SummaryDescriptionSchema is the response schema of the summary
// description prompt.
func SummaryDescriptionSchema() *llm.Schema {
	return &llm.Schema{
		Name: "SummaryDescription",
		Properties: []llm.Property{{
			Name: "description", Type: "string", Required: true, Title: "Description",
			Description: "One sentence description of the provided summary",
		}},
	}
}
