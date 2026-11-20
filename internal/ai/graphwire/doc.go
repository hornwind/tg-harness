// Package graphwire adapts bot infrastructure (LLM backends, embedder
// clients) to the seam interfaces expected by the internal/graphmemory
// library. Each adapter translates calls and field values and adds no
// policy of its own. The package holds adapters only: there is no runtime
// wiring here, and explicit construction of the graph memory system lives
// in the constructor.
package graphwire
