package graphmemory

import (
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/prompts"
)

// newLazyRoot builds the lazy root driver the New tests need; the client
// connects only on first use, so no network request is made.
func newLazyRoot(t *testing.T) *driver.Root {
	t.Helper()
	root, err := driver.New(driver.Config{
		Addr:            "unused-local",
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    time.Second,
	})
	if err != nil {
		t.Fatalf("driver.New: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })
	return root
}

// validationErrorOf asserts err is a *grapherr.Error of KindValidation and
// returns it.
func validationErrorOf(t *testing.T, err error) *grapherr.Error {
	t.Helper()
	e, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("error is %T, want *grapherr.Error: %v", err, err)
	}
	if e.Kind != grapherr.KindValidation {
		t.Fatalf("kind = %d, want KindValidation: %v", e.Kind, err)
	}
	return e
}

func TestNewAcceptsCustomTypesWithEmptyAttributeSets(t *testing.T) {
	t.Parallel()
	cfg := Config{
		CustomEntityTypes: map[string][]models.FieldDescriptor{"Person": nil, "Place": {}},
		CustomEntityTypeDescriptions: map[string]string{
			"Person": "A real person",
			"Place":  "A location",
		},
	}
	g, err := New(falkorStorageFor(newLazyRoot(t)), &scriptedLLM{responses: map[string]string{}}, &fakeEmbedder{}, nil, cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	for _, name := range []string{"Person", "Place"} {
		if fields := g.entityTypes[name].Fields; len(fields) != 0 {
			t.Fatalf("custom entity type %q with an empty attribute set must build a field set with zero fields, got %v", name, fields)
		}
	}
	if !reflect.DeepEqual(g.entityTypeDescriptions, cfg.CustomEntityTypeDescriptions) {
		t.Fatalf("descriptions must carry through to the engine:\n got  %#v\n want %#v", g.entityTypeDescriptions, cfg.CustomEntityTypeDescriptions)
	}
}

func TestNewRejectsEntityAsCustomTypeName(t *testing.T) {
	t.Parallel()
	_, err := New(falkorStorageFor(newLazyRoot(t)), &scriptedLLM{responses: map[string]string{}}, &fakeEmbedder{}, nil, Config{
		CustomEntityTypes: map[string][]models.FieldDescriptor{"Entity": nil},
	})
	if err == nil {
		t.Fatal("New must reject Entity as a custom entity type name")
	}
	e := validationErrorOf(t, err)
	if !strings.Contains(e.Detail, "Entity") {
		t.Fatalf("the rejection must name the reserved built-in label, got %q", e.Detail)
	}
}

func TestNewRejectsOrphanEntityTypeDescription(t *testing.T) {
	t.Parallel()
	_, err := New(falkorStorageFor(newLazyRoot(t)), &scriptedLLM{responses: map[string]string{}}, &fakeEmbedder{}, nil, Config{
		CustomEntityTypes: map[string][]models.FieldDescriptor{"Person": nil},
		CustomEntityTypeDescriptions: map[string]string{
			"Ghost": "a description with no type",
		},
	})
	if err == nil {
		t.Fatal("New must reject a description for an unconfigured entity type")
	}
	e := validationErrorOf(t, err)
	if !strings.Contains(e.Detail, "Ghost") {
		t.Fatalf("the rejection must name the orphan description key, got %q", e.Detail)
	}
}

func TestNewRejectsDuplicateExcludedEntityTypes(t *testing.T) {
	t.Parallel()
	_, err := New(falkorStorageFor(newLazyRoot(t)), &scriptedLLM{responses: map[string]string{}}, &fakeEmbedder{}, nil, Config{
		CustomEntityTypes:   map[string][]models.FieldDescriptor{"Person": nil},
		ExcludedEntityTypes: []string{"Person", "Person"},
	})
	if err == nil {
		t.Fatal("New must reject an entity type excluded more than once")
	}
	e := validationErrorOf(t, err)
	if !strings.Contains(e.Detail, "more than once") {
		t.Fatalf("the rejection must state the duplicate exclusion, got %q", e.Detail)
	}
}

func TestEntityTypesContextRendersCustomDescriptions(t *testing.T) {
	t.Parallel()
	g := &GraphMemory{
		excluded: map[string]struct{}{},
		entityTypes: map[string]models.FieldSet{
			"Person": {},
			"Place":  {},
		},
		entityTypeDescriptions: map[string]string{
			"Person": "A real person",
			"Place":  "A location",
		},
	}
	got := g.entityTypesContext()
	want := []prompts.EntityType{
		{ID: 0, Name: "Entity", Description: defaultEntityDescription},
		{ID: 1, Name: "Person", Description: "A real person"},
		{ID: 2, Name: "Place", Description: "A location"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("custom types must render their configured descriptions after the built-in Entity:\n got  %#v\n want %#v", got, want)
	}
}

func TestEntityTypesContextEmptyConfigKeepsBuiltInEntity(t *testing.T) {
	t.Parallel()
	g := &GraphMemory{excluded: map[string]struct{}{}}
	got := g.entityTypesContext()
	want := []prompts.EntityType{{ID: 0, Name: "Entity", Description: defaultEntityDescription}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("an empty configuration must keep exactly the built-in Entity entry:\n got  %#v\n want %#v", got, want)
	}
}

func TestCustomDescriptionsReachSourceTextExtractionPrompt(t *testing.T) {
	t.Parallel()
	g := &GraphMemory{
		excluded: map[string]struct{}{},
		entityTypes: map[string]models.FieldSet{
			"Person": {},
		},
		entityTypeDescriptions: map[string]string{
			"Person": "A real person",
		},
	}
	_, user, err := prompts.RenderExtractNodesText(prompts.ExtractNodesTextInput{
		EntityTypes:    g.entityTypesContext(),
		EpisodeContent: "Kai visited the harbor",
	})
	if err != nil {
		t.Fatalf("RenderExtractNodesText: %v", err)
	}
	if !strings.Contains(user, "A real person") {
		t.Fatalf("the custom type description must reach the rendered SourceText extraction prompt:\n%s", user)
	}
	if !strings.Contains(user, defaultEntityDescription) {
		t.Fatalf("the built-in Entity description must still render:\n%s", user)
	}
}
