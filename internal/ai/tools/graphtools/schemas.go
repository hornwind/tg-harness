package graphtools

import (
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Tool descriptions state mechanics, caps, result shape, and honest
// outcome semantics only: never when the character should recall or
// write, never second-person prose, never scope or chat identity.
const addMemoryDescription = `Asynchronously store one character-authored episode in this chat's durable graph memory. Requires name (max 256 UTF-8 bytes) and text (max 32768 UTF-8 bytes); optional source_description (max 2048 UTF-8 bytes) is stored as provenance. Optional reference_time (ISO-8601 date or date-time; a value without an offset means UTC) supplies the episode's reference and event time and the extraction context; it does not guarantee a dated fact edge, as extraction may leave validity bounds unset. Acceptance means the episode and its processing sequence are durably recorded in the local journal for asynchronous graph processing; it does not mean processing finished and does not guarantee search visibility. New data can take several minutes to appear in search. Each call generates a fresh episode UUID returned on acceptance; repeating identical content records a new episode, not a deduplicated one. When the journal is full, this call waits for capacity before acceptance; caller cancellation, its deadline, or service shutdown can end that wait without recording the episode. Validation failures or blocked chats return a definite not-accepted error. An acceptance-unknown error carries the UUID and means the write may already be durable; do not resubmit it blindly.`

const searchNodesDescription = `Search entity nodes in this chat's graph memory by text. Requires a nonblank query of at most 2048 UTF-8 bytes. Returns a capped list of matching nodes with their names and summaries; an empty list means no processed episode produced a matching node. Results reflect asynchronously processed memory, not every accepted episode, and carry no snapshot-isolation guarantee.`

const searchMemoryFactsDescription = `Search relationship facts in this chat's graph memory by text. Requires a nonblank query of at most 2048 UTF-8 bytes. Without temporal arguments the search returns currently valid facts as of the search, each with its relation name when available, text, endpoint names or missing-name indicators, supporting episode UUIDs, and valid_at/invalid_at bounds. Each result includes validity_status evaluated from its stored interval at the response's exact evaluated_at instant. The response basis is as_of when an effective as_of was supplied, otherwise server_time, including explicit validity-range searches and include_invalidated=true. Status is ended when a known end is at or before evaluated_at, not_started when a known start is later, within_stored_bounds when a known start has arrived and the end is absent or later, and unknown when bounds are insufficient or the interval is inconsistent. Equal or inverted start/end bounds are inconsistent. A future end does not mean ended. Status describes stored interval evidence and does not establish factual certainty. Optional comparison_pairs link returned facts about the same source and relation with different wording, choosing at most one earlier counterpart per result. These unverified hints may describe compatible preferences, relationships, or attributed accounts. Compare their text, dates, qualifiers, and supporting episodes before drawing conclusions. temporal_overlap is overlap only when known bounds establish overlap, and unknown otherwise; proven disjoint periods are excluded. Absence of a pair does not establish consistency, and result-budget clipping may omit all pairs. Temporal arguments change that default: valid_at_after, valid_at_before, invalid_at_after, invalid_at_before, or as_of replace the current-only filter with the requested validity window; include_invalidated=true lifts validity admission entirely and wins over as_of and the validity bounds, which are then ignored for that call; created_at_after and created_at_before compose with every rule instead of replacing it. Bounds are inclusive: a *_after bound matches at or after the instant, a *_before bound matches at or before it. Timestamps accept ISO-8601 date-time or date-only form; a value without an offset means UTC, and a date-only value means midnight UTC. A date-only *_before bound therefore includes only that midnight instant, not the rest of the day; to cover a whole day's end supply an explicit time. created_at bounds measure graph-creation (processing) time: when the fact was written into the graph, which happens asynchronously after the episode is accepted, not the moment the episode was sent. Facts with an unknown stored valid_at pass the valid_at bounds because a missing start abstains; such inclusion is recall, not evidence the fact was valid in the window. Temporal filters evaluate the stored validity intervals. Results come from a ranked candidate sample, not an exhaustive scan; an empty result means nothing matched within the returned ranked window, a partial result means the window did not surface every match, and an empty or partial result is not proof that no matching fact exists; scan_limited marks the sample-window case. Endpoint names resolve inside this chat's group only.`

const getEpisodesDescription = `List this chat's stored memory episodes, newest first. Each entry carries its UUID, name, creation time, source description, and, when the stored body is available, the episode text itself. Episodes are historical context: records as they were authored, not current facts. An episode stored without a body carries no text. Optional limit is a positive integer; omitted uses 10, and values above 50 are capped at 50. Optional before and after bound the listing by episode reference time (the event time supplied at ingestion, defaulting to acceptance time), both inclusive: before closes the window at its instant, after drops episodes referenced earlier than it. A value without an offset means UTC; a date alone means midnight UTC, so to include a whole day's end pass an explicit time on that date. The default window closes at the current moment, so future-referenced episodes stay invisible until then or until before covers their reference time. Entries display creation time while filtering uses reference time. When several episodes share both reference and creation times at the limit boundary, which of them fill the limit is not specified.`

const deleteEntityEdgeDescription = `Delete exactly one relationship edge from this chat's graph memory by its canonical UUID, as returned by search_memory_facts. Returns the deleted count, 0 or 1; a missing or out-of-scope UUID deletes nothing and reveals no existence information. Deletion is idempotent per UUID: retrying the same UUID returns 0 once the edge is gone. If the deletion may have reached the graph but its result could not be confirmed, the call fails with an unknown-outcome error instead of a count; retrying the same UUID afterwards is safe. The delete is edge-only: node summaries and stored episode text can retain the fact's content, and an already accepted queued write can create a matching edge afterwards.`

// deleteEntityNodeDescription is the destructive-surface contract: what is
// deleted, who may call it, when it is refused, what happens to membership
// edges, and how the count and the unknown outcome must be read. It carries
// no chat identity and no second-person recall or write instruction.
const deleteEntityNodeDescription = `Delete exactly one entity node from this chat's graph memory by its canonical UUID, as returned by search_nodes. This operation is destructive and main-scope only: one node is targeted per call and there is no bulk form. The deletion is refused, with an actionable error naming the reason, while any episode still mentions the node or any fact edge still connects it; delete those episodes or facts first. An unattributed node is deleted together with its remaining membership edges; episodes and facts the node never supported are untouched. Returns the deleted count, 0 or 1; a missing, already deleted, or out-of-scope UUID deletes nothing and reveals no existence information. The count records an observed deletion, not an affected-row confirmation: a concurrent deletion by another actor still reports 1. If the deletion may have reached the graph but its result could not be confirmed, the call fails with an unknown-outcome error instead of a count; retrying the same UUID afterwards is safe.`

// Parameter schemas as native literals at package level so the maps are
// allocated once and shared by every declaration.
var (
	addMemoryParameters = map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": map[string]any{
				"type":        "string",
				"description": "Short episode name, max 256 UTF-8 bytes, non-blank.",
			},
			"text": map[string]any{
				"type":        "string",
				"description": "Full episode text as authored, max 32768 UTF-8 bytes, non-blank.",
			},
			"source_description": map[string]any{
				"type":        "string",
				"description": "Optional provenance note, max 2048 UTF-8 bytes; stored verbatim, not shown to extraction prompts as guidance.",
			},
			"reference_time": map[string]any{
				"type":        "string",
				"description": "Optional episode reference/event time, ISO-8601 date or date-time; a value without an offset means UTC. Supplies extraction context; does not guarantee a dated fact edge.",
			},
		},
		"required":             []string{"name", "text"},
		"additionalProperties": false,
	}

	searchNodesParameters = map[string]any{
		"type": "object",
		"properties": map[string]any{
			"query": map[string]any{
				"type":        "string",
				"description": "Search text, max 2048 UTF-8 bytes, non-blank.",
			},
		},
		"required":             []string{"query"},
		"additionalProperties": false,
	}

	searchMemoryFactsParameters = map[string]any{
		"type": "object",
		"properties": map[string]any{
			"query": map[string]any{
				"type":        "string",
				"description": "Search text, max 2048 UTF-8 bytes, non-blank.",
			},
			"valid_at_after": map[string]any{
				"type":        "string",
				"description": "Inclusive lower bound on stored valid_at: matches facts beginning at or after this instant; a fact with unknown valid_at passes. ISO-8601 date-time or date-only; no offset means UTC.",
			},
			"valid_at_before": map[string]any{
				"type":        "string",
				"description": "Inclusive upper bound on stored valid_at: matches facts beginning at or before this instant; a fact with unknown valid_at passes. ISO-8601 date-time or date-only; no offset means UTC.",
			},
			"invalid_at_after": map[string]any{
				"type":        "string",
				"description": "Inclusive lower bound on stored invalid_at: matches facts ending at or after this instant; a never-ended fact (no invalid_at) passes. ISO-8601 date-time or date-only; no offset means UTC.",
			},
			"invalid_at_before": map[string]any{
				"type":        "string",
				"description": "Inclusive upper bound on stored invalid_at: matches facts ending at or before this instant; a never-ended fact (no invalid_at) does not pass. ISO-8601 date-time or date-only; no offset means UTC.",
			},
			"as_of": map[string]any{
				"type":        "string",
				"description": "Point-in-time instant replacing the current-only filter: admits facts whose stored valid window covers it, with valid_at null or at or before it and invalid_at null or strictly after it (a fact beginning exactly at the instant is included, one ending exactly at it is excluded); rejected with an actionable error when combined with explicit validity bounds unless include_invalidated=true. ISO-8601 date-time or date-only; no offset means UTC.",
			},
			"created_at_after": map[string]any{
				"type":        "string",
				"description": "Inclusive lower bound on graph-creation (processing) time: when the fact was written into the graph, which follows episode acceptance asynchronously. Composes with the validity rule. ISO-8601 date-time or date-only; no offset means UTC.",
			},
			"created_at_before": map[string]any{
				"type":        "string",
				"description": "Inclusive upper bound on graph-creation (processing) time: when the fact was written into the graph, which follows episode acceptance asynchronously. Composes with the validity rule. ISO-8601 date-time or date-only; no offset means UTC.",
			},
			"include_invalidated": map[string]any{
				"type":        "boolean",
				"description": "True lifts validity admission entirely and wins over as_of and the validity bounds, which are ignored for the call; created_at bounds still compose.",
			},
		},
		"required":             []string{"query"},
		"additionalProperties": false,
	}

	getEpisodesParameters = map[string]any{
		"type": "object",
		"properties": map[string]any{
			"limit": map[string]any{
				"type":        "integer",
				"minimum":     1,
				"description": "Maximum episodes to return; omitted uses 10; values above 50 are capped at 50.",
			},
			"before": map[string]any{
				"type":        "string",
				"description": "Optional inclusive upper bound on episode reference time, ISO-8601 date or date-time; no offset means UTC, a date alone means midnight UTC. Closes the listing window at this instant; omitted closes at the current moment.",
			},
			"after": map[string]any{
				"type":        "string",
				"description": "Optional inclusive lower bound on episode reference time, ISO-8601 date or date-time; no offset means UTC, a date alone means midnight UTC. Drops episodes whose reference time is earlier than this instant.",
			},
		},
		"required":             []string{},
		"additionalProperties": false,
	}

	deleteEntityEdgeParameters = map[string]any{
		"type": "object",
		"properties": map[string]any{
			"edge_uuid": map[string]any{
				"type":        "string",
				"description": "Canonical UUID of the edge to delete, as returned by search_memory_facts.",
			},
		},
		"required":             []string{"edge_uuid"},
		"additionalProperties": false,
	}

	deleteEntityNodeParameters = map[string]any{
		"type": "object",
		"properties": map[string]any{
			"node_uuid": map[string]any{
				"type":        "string",
				"description": "Canonical UUID of the node to delete, as returned by search_nodes.",
			},
		},
		"required":             []string{"node_uuid"},
		"additionalProperties": false,
	}
)

func addMemoryDeclaration() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        ToolNameAddMemory,
			Description: addMemoryDescription,
			Parameters:  addMemoryParameters,
		},
	}
}

func searchNodesDeclaration() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        ToolNameSearchNodes,
			Description: searchNodesDescription,
			Parameters:  searchNodesParameters,
		},
	}
}

func searchMemoryFactsDeclaration() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        ToolNameSearchMemoryFacts,
			Description: searchMemoryFactsDescription,
			Parameters:  searchMemoryFactsParameters,
		},
	}
}

func getEpisodesDeclaration() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        ToolNameGetEpisodes,
			Description: getEpisodesDescription,
			Parameters:  getEpisodesParameters,
		},
	}
}

func deleteEntityEdgeDeclaration() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        ToolNameDeleteEntityEdge,
			Description: deleteEntityEdgeDescription,
			Parameters:  deleteEntityEdgeParameters,
		},
	}
}

func deleteEntityNodeDeclaration() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        ToolNameDeleteEntityNode,
			Description: deleteEntityNodeDescription,
			Parameters:  deleteEntityNodeParameters,
		},
	}
}
