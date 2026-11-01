// Package search holds the search substrate of the graph memory package:
// the per-scope filter surface, fulltext query sanitization, the
// exact/ANN dispatch with the distance-to-similarity transform, the
// filtered brute-force path, breadth-first edge expansion and the
// concrete FalkorDB-backed searcher. Recipe composition and rerankers
// layer on top of the Searcher seam defined here.
package search
