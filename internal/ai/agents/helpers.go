package agents

import (
	"sort"
	"strings"
)

// FormatAgentsMetadata formats agent metadata into a human-readable string
// for system prompt injection.
//
// Output format: "- name: description\n" for each agent
// Returns empty string if no agents are available.
//
// This mirrors the FormatSkillsMetadata pattern used in msghandler.
func FormatAgentsMetadata(agentMeta []AgentMeta) string {
	if len(agentMeta) == 0 {
		return ""
	}

	sort.Slice(agentMeta, func(i, j int) bool { return agentMeta[i].Name < agentMeta[j].Name })

	var sb strings.Builder
	for _, meta := range agentMeta {
		sb.WriteString("- ")
		sb.WriteString(meta.Name)
		sb.WriteString(": ")
		sb.WriteString(meta.Description)
		sb.WriteString("\n")
	}
	return sb.String()
}
