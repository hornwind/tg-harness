// Package parameterscaling provides scalable parameter adjustment
// for LLM inference based on context window utilization.
//
// # Overview
//
// As conversation context fills up, LLMs may experience quality degradation
// including repetition loops, hallucinations, and incoherence. This library
// provides configurable algorithms to dynamically adjust parameters
// (temperature, frequency penalty, presence penalty, top_p) based on
// current context utilization.
//
// # Context Utilization
//
// The fundamental metric for all scaling calculations:
//
//	U = CurrentTokens / MaxTokens
//
// Where U is clamped to [0.0, 1.0].
//
// # Example Usage
//
//	tempScaler := &LinearScaler{}
//	freqScaler := &PowerScaler{Degree: 3.0}
//
//	// At 75% context utilization:
//	temp := tempScaler.Scale(1.0, 0.5, 0.75)  // Returns 0.625
//	freq := freqScaler.Scale(0.0, 1.5, 0.75)  // Returns ~0.633
package parameterscaling
