package sessioncompact

// CompactionCount reports how many working-history replacements this session
// has committed. Failed, ineffective, deferred and rejected attempts do not
// count, and commits that miss the soft target or retain the same message
// count are still committed replacements. The getter is safe to call while the
// execution worker runs and has no side effects.
func (s *Session) CompactionCount() int {
	s.statsMu.Lock()
	defer s.statsMu.Unlock()
	return s.effectiveAttempts
}

// SummaryUsage reports token usage accumulated across this session's counted
// summary calls. Each Reported flag is true only when every counted call
// reported that counter; a false flag may accompany a positive partial sum.
// The zero value is returned when no summary call was counted. The getter is
// safe to call while the execution worker runs and has no side effects.
func (s *Session) SummaryUsage() SummaryUsage {
	s.statsMu.Lock()
	defer s.statsMu.Unlock()
	return SummaryUsage{
		PromptTokens:       s.summaryPromptTokens,
		CompletionTokens:   s.summaryCompletionTokens,
		TotalTokens:        s.summaryTotalTokens,
		PromptReported:     s.summaryPromptComplete,
		CompletionReported: s.summaryCompletionComplete,
		TotalReported:      s.summaryTotalComplete,
	}
}
