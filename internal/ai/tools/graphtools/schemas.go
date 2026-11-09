package graphtools

import (
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Tool descriptions state mechanics, caps, result shape, and honest
// outcome semantics only: never when the character should recall or
// write, never second-person prose, never scope or chat identity.
const addMemoryDescription = `Store one character-authored episode in this chat's durable graph memory. Requires name (max 256 UTF-8 bytes) and text (max 32768 UTF-8 bytes); optional source_description (max 2048 UTF-8 bytes) is stored as provenance. Acceptance means the episode and its processing sequence are durably recorded in the local journal for asynchronous graph processing; it does not mean processing finished and does not guarantee search visibility. Each call generates a fresh episode UUID returned on acceptance; repeating identical content records a new episode, not a deduplicated one. Validation or quota failures return a definite not-accepted error. An acceptance-unknown error carries the UUID and means the write may already be durable; do not resubmit it blindly.`

const searchNodesDescription = `Search entity nodes in this chat's graph memory by text. Requires a nonblank query of at most 2048 UTF-8 bytes. Returns a capped list of matching nodes with their names and summaries; an empty list means no processed episode produced a matching node. Results reflect asynchronously processed memory, not every accepted episode, and carry no snapshot-isolation guarantee.`

const searchMemoryFactsDescription = `Search relationship facts in this chat's graph memory by text. Requires a nonblank query of at most 2048 UTF-8 bytes. Returns currently valid facts as of the search, each with its text, endpoint names or missing-name indicators, supporting episode UUIDs, and valid_at/invalid_at bounds. Results come from a ranked candidate sample, not an exhaustive scan; eligible facts below the sample window can be omitted, and scan_limited marks that case. Endpoint names resolve inside this chat's group only.`

const getEpisodesDescription = `List this chat's stored memory episodes, newest first. Each entry carries its UUID, name, creation time, source description, and, when the stored body is available, the episode text itself. Episodes are historical context: records as they were authored, not current facts. An episode stored without a body carries no text. Optional limit is a positive integer; omitted uses 10, and values above 50 are capped at 50.`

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
