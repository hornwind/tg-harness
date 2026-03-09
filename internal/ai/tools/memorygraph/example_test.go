package memorygraph_test

import (
	"context"
	"fmt"
	"log"

	"github.com/hornwind/tg-harness/internal/ai/tools/memorygraph"
)

// ExampleMemoryGraph demonstrates basic usage patterns for the MemoryGraph interface
// with the SimpleMockMemoryGraph implementation.
//
// This example shows how to:
//  1. Create a simple mock memory graph for manual testing
//  2. Add entities and relationships to the knowledge graph
//  3. Search for entities using natural language queries
//  4. Add observations to existing entities
//  5. Find related entities through relationships
func ExampleMemoryGraph() {
	// Create a new mock memory graph for manual testing
	mg := memorygraph.NewMockMemoryGraph()
	ctx := context.Background()

	// Create some entities
	entities := []memorygraph.Entity{
		{
			ID:         "researcher-1",
			Name:       "Dr. Jane Smith",
			EntityType: "person",
			Observations: []string{
				" specializes in natural language processing",
				" works at AI Research Lab",
			},
		},
		{
			ID:         "lab-1",
			Name:       "AI Research Lab",
			EntityType: "organization",
			Observations: []string{
				" focuses on machine learning research",
				" located in San Francisco",
			},
		},
		{
			ID:         "research-1",
			Name:       "Neural Network Research",
			EntityType: "project",
			Observations: []string{
				" investigates transformer architectures",
				" started in 2023",
			},
		},
	}

	// Create relationships between entities
	relations := []memorygraph.Relation{
		{
			ID:           "rel-1",
			FromEntityID: "researcher-1",
			ToEntityID:   "lab-1",
			RelationType: "works_at",
		},
		{
			ID:           "rel-2",
			FromEntityID: "lab-1",
			ToEntityID:   "research-1",
			RelationType: "conducts",
		},
	}

	// Add entities and relationships to the memory graph
	err := mg.CreateKnowledge(ctx, entities, relations)
	if err != nil {
		log.Fatalf("Failed to create knowledge: %v", err)
	}

	// Example 1: Search for entities using natural language queries
	fmt.Println("=== Search Examples ===")

	// Find researchers
	researchers, err := mg.SearchEntities(ctx, "researcher")
	if err != nil {
		log.Printf("Search failed: %v", err)
	} else {
		fmt.Printf("Found %d researchers:\n", len(researchers))
		for _, researcher := range researchers {
			fmt.Printf("  - %s (%s)\n", researcher.Name, researcher.EntityType)
		}
	}

	// Find organizations
	orgs, err := mg.SearchEntities(ctx, "lab")
	if err != nil {
		log.Printf("Search failed: %v", err)
	} else {
		fmt.Printf("Found %d organizations:\n", len(orgs))
		for _, org := range orgs {
			fmt.Printf("  - %s (%s)\n", org.Name, org.EntityType)
		}
	}

	// Example 2: Add new observations to existing entities
	fmt.Println("\n=== Adding Observations ===")
	err = mg.AddObservations(ctx, "Dr. Jane Smith", []string{
		" published paper on transformer models",
		" mentoring PhD students",
		" speaking at AI conference next month",
	})
	if err != nil {
		log.Printf("Failed to add observations: %v", err)
	} else {
		fmt.Println("Added 3 new observations to Dr. Jane Smith")
	}

	// Example 3: Find related entities through relationships
	fmt.Println("\n=== Finding Related Entities ===")

	// Find where Dr. Jane Smith works
	relatedToResearcher, err := mg.FindRelatedEntities(ctx, "Dr. Jane Smith", "works_at")
	if err != nil {
		log.Printf("Failed to find related entities: %v", err)
	} else {
		fmt.Printf("Dr. Jane Smith works at:\n")
		for _, related := range relatedToResearcher {
			fmt.Printf("  - %s (%s)\n", related.Name, related.EntityType)
		}
	}

	// Find what the lab conducts
	relatedToLab, err := mg.FindRelatedEntities(ctx, "AI Research Lab", "conducts")
	if err != nil {
		log.Printf("Failed to find related entities: %v", err)
	} else {
		fmt.Printf("AI Research Lab conducts:\n")
		for _, related := range relatedToLab {
			fmt.Printf("  - %s (%s)\n", related.Name, related.EntityType)
		}
	}

	// Example 4: Get specific entity by name and inspect observations
	fmt.Println("\n=== Entity Details ===")
	entity, err := mg.GetEntity(ctx, "Dr. Jane Smith", true) // true = search by name
	if err != nil {
		log.Printf("Failed to get entity: %v", err)
	} else {
		fmt.Printf("Entity: %s\n", entity.Name)
		fmt.Printf("Type: %s\n", entity.EntityType)
		fmt.Printf("Observations (%d):\n", len(entity.Observations))
		for i, obs := range entity.Observations {
			fmt.Printf("  %d. %s\n", i+1, obs)
		}
	}

	// Example 5: List all entities by type
	fmt.Println("\n=== Entity Listing ===")

	// List all people
	people, err := mg.ListEntities(ctx, "person")
	if err != nil {
		log.Printf("Failed to list people: %v", err)
	} else {
		fmt.Printf("All people (%d):\n", len(people))
		for _, person := range people {
			fmt.Printf("  - %s\n", person.Name)
		}
	}

	// List all organizations
	orgs, err = mg.ListEntities(ctx, "organization")
	if err != nil {
		log.Printf("Failed to list organizations: %v", err)
	} else {
		fmt.Printf("All organizations (%d):\n", len(orgs))
		for _, org := range orgs {
			fmt.Printf("  - %s\n", org.Name)
		}
	}

	fmt.Println("\n=== Example completed successfully ===")
}
