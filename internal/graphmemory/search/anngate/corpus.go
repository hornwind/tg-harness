// Package anngate produces the ANN release-gate evidence: a deterministic
// frozen corpus and query set, the frozen-file loader, and the live-server
// target verification helper. It is measurement infrastructure only - it
// never runs in production - and it touches the search surface solely
// through the public Searcher seam.
package anngate

import (
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// KeepAllScore is the minimum-score value that drops nothing on either
// similarity path (scores live in [0, 1]), so gate measurements are pure
// top-k retrieval with no threshold mixed in.
const KeepAllScore = -1.0

// RNG stream identifiers: every random purpose draws from its own PCG
// stream seeded by the spec seed, so adding a purpose never shifts another
// purpose's draws and regeneration stays byte-stable.
const (
	streamCenters = 1
	streamVectors = 2
	streamQueries = 3
	streamPerturb = 4
)

// GenSpec fully determines generation. Replaying a spec together with the
// recorded perturbation rounds (QuerySet.Perturbed) reproduces the frozen
// corpus and query files byte for byte, without any server.
//
// Geometry: each group carries CentersPerGroup unit gaussian centers; a
// vector is its cluster center plus isotropic gaussian noise whose total
// norm is VectorNoise, normalized to unit length, then quantized to
// Quantum-sized steps. Production embeddings cluster by topic, so a
// clustered corpus measures production-like recall; a uniform sphere would
// put nearly every neighbor at the same distance and measure a
// pathological case instead.
type GenSpec struct {
	Version         string  `json:"version"`
	Seed            int64   `json:"seed"`
	Dim             int     `json:"dim"`
	Groups          int     `json:"groups"`
	VectorsPerGroup int     `json:"vectors_per_group"`
	CentersPerGroup int     `json:"centers_per_group"`
	QueriesPerGroup int     `json:"queries_per_group"`
	VectorNoise     float64 `json:"vector_noise"` // total noise norm mixed into each vector's center
	QueryNoise      float64 `json:"query_noise"`  // total noise norm mixed into each query's center
	Quantum         float64 `json:"quantum"`      // stored components are integer multiples of this step
}

// Validate rejects specs that cannot generate a usable corpus, naming the
// offending field so the caller can fix the spec rather than guess.
func (s GenSpec) Validate() error {
	positive := []struct {
		name  string
		value int
	}{
		{"dim", s.Dim},
		{"groups", s.Groups},
		{"vectors_per_group", s.VectorsPerGroup},
		{"centers_per_group", s.CentersPerGroup},
		{"queries_per_group", s.QueriesPerGroup},
	}
	for _, field := range positive {
		if field.value <= 0 {
			return fmt.Errorf("corpus spec field %s must be positive, got %d: fix the spec before generating", field.name, field.value)
		}
	}
	if s.Version == "" {
		return fmt.Errorf("corpus spec version is empty: set a version string so the frozen files carry their identity")
	}
	if s.VectorNoise <= 0 || s.QueryNoise <= 0 {
		return fmt.Errorf("corpus spec vector_noise %v and query_noise %v must both be positive: zero spread would collapse every cluster onto its center", s.VectorNoise, s.QueryNoise)
	}
	if s.Quantum <= 0 {
		return fmt.Errorf("corpus spec quantum %v must be positive: stored components are multiples of the quantum", s.Quantum)
	}
	return nil
}

// Corpus is the frozen vector corpus in fixed insertion order: Vectors[i]
// is named IDs[i] and belongs to GroupIDs[i]. Several vectors share each
// group, so a group-scoped query always has many eligible vectors.
type Corpus struct {
	Spec     GenSpec
	IDs      []string
	Vectors  [][]float32
	GroupIDs []string
}

// QueryVec is one frozen similarity query in the ingestion shape: scoped
// to its group, no filter fields.
type QueryVec struct {
	ID     string
	Vector []float32
	Group  string
}

// QuerySet is the frozen query set in file order. Perturbed records, per
// query ID, how many deterministic perturbation rounds were needed to
// reach a tie-free exact target; it is empty when the first pass was
// already tie-free. Regeneration replays exactly these rounds.
type QuerySet struct {
	Spec      GenSpec
	Queries   []QueryVec
	Perturbed map[string]int
}

// Generate builds the corpus and queries deterministically from a
// validated spec. Generate assumes the spec passed Validate; an invalid
// spec yields unspecified output, not an error.
func Generate(spec GenSpec) (Corpus, QuerySet) {
	compNoise := spec.VectorNoise / math.Sqrt(float64(spec.Dim))
	compQueryNoise := spec.QueryNoise / math.Sqrt(float64(spec.Dim))

	rngCenters := rand.New(rand.NewPCG(uint64(spec.Seed), streamCenters))
	centers := make([][][]float64, spec.Groups)
	for g := range spec.Groups {
		centers[g] = make([][]float64, spec.CentersPerGroup)
		for c := range centers[g] {
			center := gauss(rngCenters, spec.Dim)
			normalize(center)
			centers[g][c] = center
		}
	}

	total := spec.Groups * spec.VectorsPerGroup
	corpus := Corpus{
		Spec:     spec,
		IDs:      make([]string, total),
		Vectors:  make([][]float32, total),
		GroupIDs: make([]string, total),
	}
	rngVectors := rand.New(rand.NewPCG(uint64(spec.Seed), streamVectors))
	i := 0
	for g := range spec.Groups {
		group := fmt.Sprintf("g%d", g)
		for range spec.VectorsPerGroup {
			center := centers[g][i%spec.CentersPerGroup]
			v := make([]float64, spec.Dim)
			for d := range v {
				v[d] = center[d] + compNoise*rngVectors.NormFloat64()
			}
			normalize(v)
			corpus.IDs[i] = fmt.Sprintf("ann-%05d", i)
			corpus.Vectors[i] = fromQuant(quantize(v, spec.Quantum), spec.Quantum)
			corpus.GroupIDs[i] = group
			i++
		}
	}

	queries := QuerySet{
		Spec:    spec,
		Queries: make([]QueryVec, 0, spec.Groups*spec.QueriesPerGroup),
	}
	rngQueries := rand.New(rand.NewPCG(uint64(spec.Seed), streamQueries))
	for g := range spec.Groups {
		group := fmt.Sprintf("g%d", g)
		for j := range spec.QueriesPerGroup {
			center := centers[g][(j+g)%spec.CentersPerGroup]
			v := make([]float64, spec.Dim)
			for d := range v {
				v[d] = center[d] + compQueryNoise*rngQueries.NormFloat64()
			}
			normalize(v)
			queries.Queries = append(queries.Queries, QueryVec{
				ID:     fmt.Sprintf("q-g%d-%02d", g, j),
				Vector: fromQuant(quantize(v, spec.Quantum), spec.Quantum),
				Group:  group,
			})
		}
	}
	return corpus, queries
}

// Perturb applies one round of small deterministic jitter to a query so a
// tied exact target separates. The jitter stream is keyed by the spec seed
// and the query ID, so replaying the recorded rounds reproduces the frozen
// bytes exactly. The jitter touches a handful of coordinates by tens of
// quanta - large enough to split an exact-distance tie, small next to the
// query noise - then renormalizes and requantizes.
func Perturb(spec GenSpec, q QueryVec) QueryVec {
	hash := fnv.New64a()
	_, _ = hash.Write([]byte(q.ID))
	rng := rand.New(rand.NewPCG(uint64(spec.Seed)^(hash.Sum64()|1), streamPerturb))
	v := make([]float64, len(q.Vector))
	for d := range v {
		v[d] = float64(q.Vector[d])
	}
	for range 16 {
		d := rng.IntN(len(v))
		units := rng.IntN(61) - 30
		v[d] += float64(units) * spec.Quantum
	}
	normalize(v)
	return QueryVec{ID: q.ID, Group: q.Group, Vector: fromQuant(quantize(v, spec.Quantum), spec.Quantum)}
}

// BuildFromSpec regenerates the corpus and queries for one spec and
// replays the recorded perturbation rounds, reproducing the frozen content
// without any server. It is the regeneration path the frozen-file check
// uses to prove byte identity.
func BuildFromSpec(spec GenSpec, perturbed map[string]int) (Corpus, QuerySet) {
	corpus, queries := Generate(spec)
	for i := range queries.Queries {
		for range perturbed[queries.Queries[i].ID] {
			queries.Queries[i] = Perturb(spec, queries.Queries[i])
		}
	}
	queries.Perturbed = perturbed
	return corpus, queries
}

// GroupNames returns the distinct group IDs in corpus order.
func (c Corpus) GroupNames() []string {
	names := make([]string, 0, c.Spec.Groups)
	for _, group := range c.GroupIDs {
		if len(names) == 0 || names[len(names)-1] != group {
			names = append(names, group)
		}
	}
	return names
}

// GroupIndices returns the insertion-order indices of one group's vectors,
// or nil when the group is unknown.
func (c Corpus) GroupIndices(group string) []int {
	var idxs []int
	for i, g := range c.GroupIDs {
		if g == group {
			idxs = append(idxs, i)
		}
	}
	return idxs
}

// VerifyTargets checks every query's exact search against the
// already-seeded corpus graphs: the result must be nonempty and its
// returned scores strictly decreasing at full float precision across a
// fetch width of k+1 (two neighboring equal scores are a tie, which makes
// the exact target set ill-defined). exactFor supplies the exact-route
// searcher bound to a query's group. It returns the violating query IDs in
// file order; an empty slice means every target is usable.
func VerifyTargets(ctx context.Context, exactFor func(group string) search.Searcher, queries QuerySet, k int) ([]string, error) {
	var violations []string
	for _, q := range queries.Queries {
		rows, err := exactFor(q.Group).EdgeCandidates(ctx, search.MethodCosineSimilarity, search.Query{Embedding: q.Vector}, k+1, KeepAllScore, nil)
		if err != nil {
			return nil, fmt.Errorf("exact baseline search failed for query %s: %v; check the server connection and the seeded corpus before verifying targets", q.ID, err)
		}
		if len(rows) == 0 {
			violations = append(violations, q.ID)
			continue
		}
		for i := 1; i < len(rows); i++ {
			if rows[i-1].Score == rows[i].Score {
				violations = append(violations, q.ID)
				break
			}
		}
	}
	return violations, nil
}

// Frozen-file shapes. Components are stored as integer quantum counts so
// the encoding is compact and byte-stable; the arrays are the only large
// payloads, and the files are written compact (no indentation) to keep the
// frozen artifacts small.
type (
	corpusFile struct {
		Spec    GenSpec     `json:"spec"`
		Vectors []vectorRow `json:"vectors"`
	}
	vectorRow struct {
		ID    string  `json:"id"`
		Group string  `json:"group"`
		Quant []int32 `json:"quant"`
	}
	queriesFile struct {
		Spec      GenSpec        `json:"spec"`
		Perturbed map[string]int `json:"perturbed"`
		Queries   []queryRow     `json:"queries"`
	}
	queryRow struct {
		ID    string  `json:"id"`
		Group string  `json:"group"`
		Quant []int32 `json:"quant"`
	}
)

// WriteFiles writes the corpus and query sets as the frozen JSON files
// corpus.json and queries.json under dir, creating the directory when
// missing. The output is a pure function of the content: rewriting the
// same corpus and queries produces identical bytes.
func WriteFiles(c Corpus, q QuerySet, dir string) error {
	if c.Spec != q.Spec {
		return fmt.Errorf("corpus spec %v and query spec %v disagree: freeze both from one generation call", c.Spec.Version, q.Spec.Version)
	}
	cf := corpusFile{Spec: c.Spec, Vectors: make([]vectorRow, len(c.Vectors))}
	for i := range c.Vectors {
		cf.Vectors[i] = vectorRow{ID: c.IDs[i], Group: c.GroupIDs[i], Quant: quantizeF32(c.Vectors[i], c.Spec.Quantum)}
	}
	qf := queriesFile{Spec: q.Spec, Perturbed: map[string]int{}, Queries: make([]queryRow, len(q.Queries))}
	for id, rounds := range q.Perturbed {
		qf.Perturbed[id] = rounds
	}
	for i, query := range q.Queries {
		qf.Queries[i] = queryRow{ID: query.ID, Group: query.Group, Quant: quantizeF32(query.Vector, q.Spec.Quantum)}
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("cannot create the frozen-file directory %s: %v; check the path and permissions", dir, err)
	}
	for name, payload := range map[string]any{"corpus.json": cf, "queries.json": qf} {
		data, err := json.Marshal(payload)
		if err != nil {
			return fmt.Errorf("cannot encode %s: %v; the frozen files carry only plain numbers and strings", name, err)
		}
		data = append(data, '\n')
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			return fmt.Errorf("cannot write %s under %s: %v; check the path and permissions", name, dir, err)
		}
	}
	return nil
}

// Load reads the frozen corpus.json and queries.json under dir and
// reconstructs the corpus and query set, cross-checking the two files so a
// half-updated freeze fails loudly instead of measuring mismatched data.
func Load(dir string) (Corpus, QuerySet, error) {
	var cf corpusFile
	if err := readJSON(filepath.Join(dir, "corpus.json"), &cf); err != nil {
		return Corpus{}, QuerySet{}, err
	}
	var qf queriesFile
	if err := readJSON(filepath.Join(dir, "queries.json"), &qf); err != nil {
		return Corpus{}, QuerySet{}, err
	}
	if cf.Spec != qf.Spec {
		return Corpus{}, QuerySet{}, fmt.Errorf("frozen files disagree: corpus.json records spec version %q, queries.json %q; regenerate both files together", cf.Spec.Version, qf.Spec.Version)
	}
	spec := cf.Spec
	if len(cf.Vectors) != spec.Groups*spec.VectorsPerGroup {
		return Corpus{}, QuerySet{}, fmt.Errorf("corpus.json carries %d vectors, the spec promises %d groups x %d: the file does not match its own spec", len(cf.Vectors), spec.Groups, spec.VectorsPerGroup)
	}
	if len(qf.Queries) != spec.Groups*spec.QueriesPerGroup {
		return Corpus{}, QuerySet{}, fmt.Errorf("queries.json carries %d queries, the spec promises %d groups x %d: the file does not match its own spec", len(qf.Queries), spec.Groups, spec.QueriesPerGroup)
	}
	corpus := Corpus{Spec: spec, IDs: make([]string, len(cf.Vectors)), Vectors: make([][]float32, len(cf.Vectors)), GroupIDs: make([]string, len(cf.Vectors))}
	for i, row := range cf.Vectors {
		if len(row.Quant) != spec.Dim {
			return Corpus{}, QuerySet{}, fmt.Errorf("corpus vector %s carries %d components, the spec dimension is %d: the file does not match its own spec", row.ID, len(row.Quant), spec.Dim)
		}
		corpus.IDs[i] = row.ID
		corpus.Vectors[i] = fromQuant(row.Quant, spec.Quantum)
		corpus.GroupIDs[i] = row.Group
	}
	queries := QuerySet{Spec: spec, Queries: make([]QueryVec, len(qf.Queries)), Perturbed: qf.Perturbed}
	for i, row := range qf.Queries {
		if len(row.Quant) != spec.Dim {
			return Corpus{}, QuerySet{}, fmt.Errorf("query %s carries %d components, the spec dimension is %d: the file does not match its own spec", row.ID, len(row.Quant), spec.Dim)
		}
		queries.Queries[i] = QueryVec{ID: row.ID, Group: row.Group, Vector: fromQuant(row.Quant, spec.Quantum)}
	}
	return corpus, queries, nil
}

func readJSON(path string, into any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("cannot read the frozen file %s: %v; restore it from the repository or regenerate it with the freeze runner", path, err)
	}
	if err := json.Unmarshal(data, into); err != nil {
		return fmt.Errorf("cannot parse the frozen file %s: %v; it must be regenerated - frozen files are machine-written only", path, err)
	}
	return nil
}

func gauss(rng *rand.Rand, dim int) []float64 {
	v := make([]float64, dim)
	for d := range v {
		v[d] = rng.NormFloat64()
	}
	return v
}

// normalize scales v to unit L2 norm in place; a near-zero vector is left
// untouched so normalization can never produce NaN.
func normalize(v []float64) {
	norm := 0.0
	for _, x := range v {
		norm += x * x
	}
	norm = math.Sqrt(norm)
	if norm < 1e-12 {
		return
	}
	for d := range v {
		v[d] /= norm
	}
}

// quantize rounds each component to the nearest quantum count.
func quantize(v []float64, quantum float64) []int32 {
	q := make([]int32, len(v))
	for d, x := range v {
		q[d] = int32(math.Round(x / quantum))
	}
	return q
}

// quantizeF32 is quantize over stored float32 components.
func quantizeF32(v []float32, quantum float64) []int32 {
	q := make([]int32, len(v))
	for d, x := range v {
		q[d] = int32(math.Round(float64(x) / quantum))
	}
	return q
}

// fromQuant rebuilds float components from quantum counts. The float32
// rounding happens at the same place on every regeneration, so the frozen
// values are exactly reproducible.
func fromQuant(q []int32, quantum float64) []float32 {
	v := make([]float32, len(q))
	for d, c := range q {
		v[d] = float32(float64(c) * quantum)
	}
	return v
}
