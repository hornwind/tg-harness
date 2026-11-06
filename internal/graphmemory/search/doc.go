// Package search holds the search substrate of the graph memory package:
// the per-scope filter surface, the retrieval contracts, the exact/ANN
// eligibility rule, recipe composition and the rerankers. The concrete
// FalkorDB-backed searcher and its statements live in the adapter package;
// this package sees only the consumer-owned seams.
package search
