// Package parallel is the single source of truth for which registry tools
// may execute concurrently inside one tool-call round.
//
// This is a leaf package: it imports nothing from internal/ so that both
// msghandler and the orchestrator can consume it without import cycles.
//
// Substring footgun: matching is case-insensitive SUBSTRING, not exact
// equality. A listed entry matches every tool whose name contains it, so
// adding an entry that happens to be a substring of another tool's name
// silently makes that tool parallel too. Before adding an entry, check it
// is not contained in any tool name that must stay sequential.
//
// The tools named agent, orchestrator_status, and orchestrator_stop are
// deliberately NOT listed: they are ack-only/fast tools that must stay
// sequential. No listed substring is contained in those names - preserve
// that property when editing the list.
package parallel

import "strings"

// Substrings lists the substrings that mark a tool call as safe for parallel
// execution. A tool call whose lowercased name contains any of these
// (lowercased) substrings runs concurrently; all other tool calls run inline
// in original order. Responses are always appended to history in tool-call
// order.
var Substrings = []string{
	"delegate_task",
	"vision_analyze",
	"websearch",
	"wiki_query",
	"read_text_file",
	"directory_tree",
	"get_file_info",
	"list_allowed_directories",
	"list_directory",
	"read_multiple_text_files",
	"search_files_content",
	"list_directory_with_sizes",
	"head_file",
	"tail_file",
	"read_file_lines",
	"read_file",
	"read_multiple_files",
	"directory_size",
	"search_files",
	"find_empty_directories",
	"calculate_directory_size",
	"find_duplicate_files",
	"lightpanda_search",
	"lightpanda_markdown",
	"lightpanda_html",
	"lightpanda_links",
	"lightpanda_evaluate",
	"lightpanda_extract",
	"lightpanda_tree",
	"lightpanda_nodeDetails",
	"lightpanda_structuredData",
	"lightpanda_getUrl",
	"lightpanda_getCookies",
}

// Matches reports whether the named tool may run in parallel with others in
// the same round. Matching is a case-insensitive substring check against
// Substrings.
func Matches(name string) bool {
	lowered := strings.ToLower(name)
	for _, substr := range Substrings {
		if strings.Contains(lowered, strings.ToLower(substr)) {
			return true
		}
	}
	return false
}
