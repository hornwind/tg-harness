// Package driver holds the typed repositories, FalkorDB execution, graph
// views, index readiness and lifecycle, and the persistence and search
// adapters over the pinned client. Layers above it work through typed
// repositories and consumer-owned search seams; statements stay here.
// It imports models and search.
package driver
