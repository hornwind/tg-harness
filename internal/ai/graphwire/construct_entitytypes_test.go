package graphwire

import (
	"errors"
	"maps"
	"slices"
	"sync/atomic"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/prompts"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestBuildThreadsCustomEntityTypes(t *testing.T) {
	logger := logging.GetLogger()
	var ceArg crossencoder.CrossEncoder
	var cfgArg graphmemory.Config
	withGraphMemorySeam(t, func(orig graphMemoryCtor) graphMemoryCtor {
		return func(backend graphmemory.Storage, gen llm.LLMClient, emb embedder.Embedder, ce crossencoder.CrossEncoder, cfg graphmemory.Config) (*graphmemory.GraphMemory, error) {
			ceArg = ce
			cfgArg = cfg
			return orig(backend, gen, emb, ce, cfg)
		}
	})

	f := newBuildFixture(t)
	cfg := *f.params.Config
	cfg.GraphMemory.EntityTypes = config.GraphMemoryEntityTypesConfig{
		Custom: []config.GraphMemoryEntityTypeConfig{
			{Name: "Person", Description: "A real person with a name"},
			{Name: "Place", Description: "A physical location"},
		},
		Excluded:            []string{"Place"},
		MaxNameBytes:        64,
		MaxDescriptionBytes: 4 * 1024,
	}
	p := f.params
	p.Config = &cfg
	p.Logger = logger

	gm, _, err := BuildGraphMemory(p)
	require.NoError(t, err)
	require.NotNil(t, gm)
	t.Cleanup(func() { _ = gm.Close() })

	assert.Nil(t, ceArg)
	// Excluding a configured type while threading it is legal: both
	// surfaces carry it and the engine filters prompts only.
	assert.Equal(t, map[string][]models.FieldDescriptor{"Person": nil, "Place": nil}, cfgArg.CustomEntityTypes)
	assert.Equal(t, map[string]string{
		"Person": "A real person with a name",
		"Place":  "A physical location",
	}, cfgArg.CustomEntityTypeDescriptions)
	assert.Equal(t, []string{"Place"}, cfgArg.ExcludedEntityTypes)
	assert.Same(t, logger, cfgArg.Logger)
}

func TestBuildEntityDescriptionsReachExtractionPrompt(t *testing.T) {
	var cfgArg graphmemory.Config
	withGraphMemorySeam(t, func(orig graphMemoryCtor) graphMemoryCtor {
		return func(backend graphmemory.Storage, gen llm.LLMClient, emb embedder.Embedder, ce crossencoder.CrossEncoder, cfg graphmemory.Config) (*graphmemory.GraphMemory, error) {
			cfgArg = cfg
			return orig(backend, gen, emb, ce, cfg)
		}
	})

	f := newBuildFixture(t)
	cfg := *f.params.Config
	cfg.GraphMemory.EntityTypes = config.GraphMemoryEntityTypesConfig{
		Custom: []config.GraphMemoryEntityTypeConfig{
			{Name: "Person", Description: "A real human being, possibly historical"},
			{Name: "Place", Description: "A physical location that can be visited (место)"},
		},
		MaxNameBytes:        64,
		MaxDescriptionBytes: 4 * 1024,
	}
	p := f.params
	p.Config = &cfg

	gm, _, err := BuildGraphMemory(p)
	require.NoError(t, err)
	require.NotNil(t, gm)
	t.Cleanup(func() { _ = gm.Close() })

	// Mirror the engine's extraction-context ordering: the built-in Entity
	// first, then custom names sorted, each rendering its threaded
	// description. One description carries multi-byte UTF-8 to pin verbatim
	// threading; the caps were enforced at validation, never re-measured.
	types := []prompts.EntityType{{Name: "Entity"}}
	for _, name := range slices.Sorted(maps.Keys(cfgArg.CustomEntityTypeDescriptions)) {
		types = append(types, prompts.EntityType{Name: name, Description: cfgArg.CustomEntityTypeDescriptions[name]})
	}
	_, user, err := prompts.RenderExtractNodesText(prompts.ExtractNodesTextInput{
		EntityTypes:    types,
		EpisodeContent: "Kai visited the harbor",
	})
	require.NoError(t, err)
	assert.Contains(t, user, "A real human being, possibly historical")
	assert.Contains(t, user, "A physical location that can be visited (место)")
}

func TestBuildEmptyEntityTypesKeepBuiltInDefault(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(et *config.GraphMemoryEntityTypesConfig)
	}{
		{
			name:   "zero value",
			mutate: func(*config.GraphMemoryEntityTypesConfig) {},
		},
		{
			// Config decoding materializes the registered defaults as
			// NON-NIL empty slices; nil and empty must thread identically.
			name: "decoded empty-list defaults",
			mutate: func(et *config.GraphMemoryEntityTypesConfig) {
				et.Custom = []config.GraphMemoryEntityTypeConfig{}
				et.Excluded = []string{}
				et.MaxNameBytes = 64
				et.MaxDescriptionBytes = 4 * 1024
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var cfgArg graphmemory.Config
			withGraphMemorySeam(t, func(orig graphMemoryCtor) graphMemoryCtor {
				return func(backend graphmemory.Storage, gen llm.LLMClient, emb embedder.Embedder, ce crossencoder.CrossEncoder, cfg graphmemory.Config) (*graphmemory.GraphMemory, error) {
					cfgArg = cfg
					return orig(backend, gen, emb, ce, cfg)
				}
			})

			f := newBuildFixture(t)
			cfg := *f.params.Config
			tc.mutate(&cfg.GraphMemory.EntityTypes)
			p := f.params
			p.Config = &cfg

			gm, _, err := BuildGraphMemory(p)
			// The real engine constructor (the seam's orig) accepts the
			// empty maps; no custom type is introduced.
			require.NoError(t, err)
			require.NotNil(t, gm)
			t.Cleanup(func() { _ = gm.Close() })

			assert.Empty(t, cfgArg.CustomEntityTypes)
			assert.Empty(t, cfgArg.CustomEntityTypeDescriptions)
			assert.Empty(t, cfgArg.ExcludedEntityTypes)
		})
	}
}

func TestBuildRejectsInvalidEntityConfig(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(et *config.GraphMemoryEntityTypesConfig)
		want   string
	}{
		{
			name: "reserved built-in name",
			mutate: func(et *config.GraphMemoryEntityTypesConfig) {
				et.Custom = append(et.Custom, config.GraphMemoryEntityTypeConfig{Name: "Entity", Description: "the fallback type"})
			},
			want: "Entity",
		},
		{
			name: "duplicate custom names",
			mutate: func(et *config.GraphMemoryEntityTypesConfig) {
				et.Custom = []config.GraphMemoryEntityTypeConfig{
					{Name: "Person", Description: "first"},
					{Name: "Person", Description: "second"},
				}
			},
			want: "Person",
		},
		{
			name: "unknown exclusion",
			mutate: func(et *config.GraphMemoryEntityTypesConfig) {
				et.Excluded = []string{"Ghost"}
			},
			want: "Ghost",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			withGraphMemorySeam(t, func(orig graphMemoryCtor) graphMemoryCtor {
				return func(backend graphmemory.Storage, gen llm.LLMClient, emb embedder.Embedder, ce crossencoder.CrossEncoder, cfg graphmemory.Config) (*graphmemory.GraphMemory, error) {
					calls.Add(1)
					return orig(backend, gen, emb, ce, cfg)
				}
			})

			f := newBuildFixture(t)
			cfg := *f.params.Config
			cfg.GraphMemory.EntityTypes = config.GraphMemoryEntityTypesConfig{
				MaxNameBytes:        64,
				MaxDescriptionBytes: 4 * 1024,
			}
			tc.mutate(&cfg.GraphMemory.EntityTypes)
			p := f.params
			p.Config = &cfg

			gm, _, err := BuildGraphMemory(p)
			require.Error(t, err)
			assert.Nil(t, gm)
			assert.Contains(t, err.Error(), tc.want)
			ge, ok := errors.AsType[*grapherr.Error](err)
			require.True(t, ok)
			assert.Equal(t, grapherr.KindValidation, ge.Kind)
			// Nothing was constructed, so nothing needs closing.
			assert.EqualValues(t, 0, calls.Load())
		})
	}
}
