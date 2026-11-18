// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

// Package prompts holds the built-in prompt templates, the fixed
// response schemas, custom-field rendering and the response parsers of
// the graph memory package.
//
// The template bytes are a verbatim port of the pinned upstream prompt
// library; the byte-parity tests pin them to the fixture files under
// testdata/parity/prompts. Render functions emit the raw prompt text
// only. The runtime message mutations that upstream applies at call
// time (attribute preamble, response-schema append, language
// instruction, input cleanup) are wire-time concerns owned by the llm
// adapter; this package exposes their exact byte constants and helpers
// for the adapter and the pipeline to apply.
package prompts

import (
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// maxSummaryChars mirrors the pinned summary length budget injected
// into every summary prompt.
const maxSummaryChars = 1000

// EpisodeRef is one previous-episode context entry. Rendering emits the
// name and content keys in that order.
type EpisodeRef struct {
	Name    string
	Content string
}

// EntityType is one entity-type classification entry. Rendering emits
// entity_type_id, entity_type_name and entity_type_description in that
// order, in the Python repr dialect upstream's f-strings produce.
type EntityType struct {
	ID          int64
	Name        string
	Description string
}

// EdgeType is one fact-type entry. Rendering emits fact_type_name,
// fact_type_signatures and fact_type_description in that order; each
// signature is one (source, target) endpoint label pair serialized as a
// two-element array.
type EdgeType struct {
	Name        string
	Description string
	Signatures  [][2]string
}

// EdgeEntity is one entity entry of the edge-extraction ENTITIES list.
// Rendering emits uuid, name, group_id and labels in that order.
type EdgeEntity struct {
	UUID    string
	Name    string
	GroupID string
	Labels  []string
}

// NodeRef is one node entry of the dedupe prompts. Rendering emits
// uuid, name and summary in that order.
type NodeRef struct {
	UUID    string
	Name    string
	Summary string
}

// FactRef carries a fact and its available structural and temporal evidence.
type FactRef struct {
	UUID           string
	Fact           string
	RelationType   string
	SourceNodeUUID string
	TargetNodeUUID string
	ValidAt        *time.Time
	InvalidAt      *time.Time
}

// SummaryEntity is one entity of the summaries-batch prompt. Rendering
// emits name and summary in that order.
type SummaryEntity struct {
	Name    string
	Summary string
}

// EpisodeSummaryEntity is one entity of the episode-summaries prompt.
// Rendering emits name and existing_summary in that order.
type EpisodeSummaryEntity struct {
	Name            string
	ExistingSummary string
}

// NodeSummaryPair is one summary of the summarize-pair prompt.
// Rendering emits uuid and summary in that order.
type NodeSummaryPair struct {
	UUID    string
	Summary string
}

// System prompts are frozen single-line constants; the pinned library
// composes them by string concatenation and renders the same bytes.
const (
	sysExtractNodesMessage = "You are an entity extraction specialist for conversational messages. NEVER extract abstract concepts, feelings, or generic words."

	sysExtractNodesJSON = "You are an entity extraction specialist for JSON data. NEVER extract abstract concepts, dates, or generic field values."

	sysExtractNodesText = "You are an entity extraction specialist for unstructured text. NEVER extract abstract concepts, feelings, or generic words."

	sysClassifyNodes = "You are an entity classification specialist. NEVER assign types not listed in ENTITY TYPES."

	sysNodeAttributes = "You are an entity attribute extraction specialist. You ONLY emit attribute values that are explicitly stated in MESSAGES or already present on the ENTITY. You output strictly the JSON specified by the response schema — no reasoning, no explanation, no commentary in any field."

	sysNodeSummary = "You are a helpful assistant that extracts entity summaries from the provided text."

	sysSummariesBatch = "You are a helpful assistant that generates concise entity summaries from provided context."

	sysEdge = "You are an expert fact extractor that extracts fact triples from text. 1. Extracted fact triples should also be extracted with relevant date information. 2. The CURRENT_MESSAGE may contain multiple episodes, each with its own timestamp. Use each episode's timestamp to resolve temporal references within that episode. REFERENCE_TIME is a fallback for when no per-episode timestamp is available."

	sysEdgeAttributes = "You are a fact attribute extraction specialist. You ONLY emit attribute values that are explicitly stated in the FACT or already present in EXISTING ATTRIBUTES. You output strictly the JSON specified by the response schema — no reasoning, no explanation, no commentary in any field."

	sysEdgeTimestamps = "You extract temporal bounds from facts. NEVER hallucinate dates."

	sysDedupeNode = "You are an entity deduplication assistant. NEVER fabricate entity names or mark distinct entities as duplicates."

	sysDedupeNodeList = "You are an entity deduplication assistant that groups duplicate nodes by UUID."

	sysResolveEdge = "You are a fact deduplication assistant. Mark facts as contradicted only with explicit evidence of incompatibility or a confirmed change of state. Preserve historical truth."

	sysSummarizePair = "You are a helpful assistant that combines summaries into a single dense factual summary."

	sysSummarizeContext = "You are a helpful assistant that generates detailed, information-dense summaries and attributes from provided text."

	sysSummaryDescription = "You are a helpful assistant that describes provided contents in a single sentence."

	sysCombinedExtraction = "You build the long-term memory of an AI agent. From each conversation you extract the entities and the relationship facts that the agent will need later to answer questions, personalize responses, and continue work. The original conversation will not be available later: only your entities and facts will remain, so each fact must stand alone."
)

// summaryInstructions is the frozen summary guideline snippet with the
// length budget applied once.
var summaryInstructions = fmt.Sprintf(tplSummaryInstructions, maxSummaryChars)

// Rule variants of the FACT_TYPES sections. The strict variants
// forbid deriving relation types; the defaults allow it. The
// backticked relation_type spellings of the edge prompt are part of
// the frozen text.
const (
	edgeRelationRulesStrict = "- Use one of the provided fact_type_name values as the relation_type.\n- If a relationship does not match any FACT_TYPE, skip it. Do not derive a new relation_type."

	edgeRelationRules = "- If FACT_TYPES are provided and the relationship matches one of the types (considering the entity type signature), use that fact_type_name as the `relation_type`.\n- Otherwise, derive a `relation_type` from the relationship predicate in SCREAMING_SNAKE_CASE (e.g., WORKS_AT, LIVES_IN, IS_FRIENDS_WITH)."

	combinedRelationRulesStrict = "- Use one of the provided fact_type_name values as the relation_type.\n- If a relationship does not match any FACT TYPE, skip it. Do not derive a new relation_type."

	combinedRelationRules = "- When a relationship matches a FACT TYPE, use that fact_type_name as the relation_type.\n- If no FACT TYPE fits, derive a relation_type in SCREAMING_SNAKE_CASE\n  (e.g., WORKS_AT, LIVES_IN, IS_FRIENDS_WITH)."
)

// edgeTypesSection renders the edge prompt's optional FACT_TYPES block;
// empty edge types render nothing.
func edgeTypesSection(types []EdgeType, strict bool) (string, error) {
	if len(types) == 0 {
		return "", nil
	}
	encoded, err := edgeTypesJSON(types)
	if err != nil {
		return "", err
	}
	rules := edgeRelationRules
	if strict {
		rules = edgeRelationRulesStrict
	}
	return fmt.Sprintf(tplEdgeTypesSection, encoded, rules), nil
}

// combinedEdgeTypesSection renders the combined prompt's optional FACT
// TYPES block; it differs from the edge prompt's section in heading and
// rule text.
func combinedEdgeTypesSection(types []EdgeType, strict bool) (string, error) {
	if len(types) == 0 {
		return "", nil
	}
	encoded, err := edgeTypesJSON(types)
	if err != nil {
		return "", err
	}
	rules := combinedRelationRules
	if strict {
		rules = combinedRelationRulesStrict
	}
	return fmt.Sprintf(tplCombinedEdgeTypesSection, encoded, rules), nil
}

// typeDescriptionsSection renders the optional entity type
// descriptions block of the batch summary prompts; an empty
// description set renders nothing.
func typeDescriptionsSection(descriptions utils.Object) (string, error) {
	if len(descriptions) == 0 {
		return "", nil
	}
	encoded, err := promptJSON(descriptions)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf(tplTypeDescriptionsSection, encoded), nil
}

// customInstructionsSection renders the combined prompt's optional
// CUSTOM INSTRUCTIONS block; empty instructions render nothing.
func customInstructionsSection(instructions string) string {
	if instructions == "" {
		return ""
	}
	return fmt.Sprintf(tplCustomInstructionsSection, instructions)
}

// Frozen prompt template bodies, mechanically extracted from the pinned
// upstream prompt library. The %s and %d verbs appear in the order the
// pinned f-strings interpolate their fields.

// tplSummaryInstructions: args in order: [["maxchars", "MAX_SUMMARY_CHARS"]]
var tplSummaryInstructions = `Guidelines:
        1. Output only factual content. Never explain what you're doing, why, or mention limitations or constraints.
        2. Only use the provided messages, entity, and entity context to set attribute values.
        3. Keep the summary information-dense and entity-specific. STATE FACTS DIRECTLY IN UNDER %d CHARACTERS.
        4. Preserve all materially relevant names, roles, places, dates, counts, and temporal qualifiers that are explicitly supported.
        5. Prefer compact factual sentences over vague thematic phrasing or meta-language.
        6. When the durable fact is the content of what was said, state the content directly instead of narrating that it was said.
        7. Use communication verbs only when the act of speaking, asking, sharing, presenting, announcing, or telling is itself the important fact.
        8. Never use filler verbs like "mentioned", "described", "stated", "reported", "noted", "discussed", "referenced", or "indicated" unless the communication act itself is the fact.
        9. Include temporal anchors when the messages provide them and they help ground the fact.
        10. Begin with the entity name or a direct fact, not with "A", "An", "The", or "This is" unless that wording is part of the entity name.

        Example summary:
        BAD: "The context shows John ordered pizza. Due to length constraints, other details are omitted from this summary."
        GOOD: "John ordered pepperoni pizza from Mario's at 7:30 PM and had it delivered to the office."
        `

// tplExtractNodesMessageUser: args in order: [["raw", "entity_types"], ["json", "previous_episodes"], ["raw", "episode_content"], ["raw", "custom_extraction_instructions"]]
//
//nolint:misspell // pinned upstream graphiti 0.31.2 prompt wording
var tplExtractNodesMessageUser = strings.Join([]string{
	`
NEVER extract any of the following:
- Pronouns (you, me, I, he, she, they, we, us, it, them, him, her, this, that, those)
- Abstract concepts or feelings (joy, balance, growth, resilience, happiness, passion, motivation)
- Generic common nouns or bare object words (day, life, people, work, stuff, things, food, time,
  way, tickets, supplies, clothes, keys, gear)
- Generic media/content nouns unless uniquely identified in the node name itself (photo, pic, picture,
  image, video, post, story)
- Generic event/activity nouns unless uniquely identified in the node name itself (event, game, meeting,
  class, workshop, competition)
- Broad institutional nouns unless explicitly named or uniquely qualified (government, school, company,
  team, office)
- Ambiguous bare nouns whose meaning depends on sentence context rather than the node name itself
- Sentence fragments or clauses ("what you really care about", "results of that effort")
- Adjectives or descriptive phrases ("amazing", "something different", "new hair color")
- Duplicate references to the same real-world entity. Extract each entity at most once per message,
  even if it appears multiple times or both as a speaker label and in the body text.
- Bare relational or kinship terms (dad, mom, mother, father, sister, brother, husband, wife,
  spouse, son, daughter, uncle, aunt, cousin, grandma, grandpa, friend, boss, teacher, neighbor,
  roommate) and bare animal/pet words (dog, cat, pet, puppy, kitten). These are too generic on
  their own. Instead, qualify them with the possessor: extract "Nisha's dad" not "dad",
  "Jordan's dog" not "dog".
- Bare generic objects that cannot be meaningfully qualified with a possessor, brand, or
  distinguishing detail (e.g., NEVER extract "supplies" from "I picked up some supplies")

Your task is to extract **entity nodes** that are **explicitly** mentioned in the CURRENT MESSAGE.
Pronoun references such as he/she/they or this/that/those should be disambiguated to the names of the
reference entities. Only extract distinct entities from the CURRENT MESSAGE.

<ENTITY TYPES>
%s
</ENTITY TYPES>

<PREVIOUS MESSAGES>
%s
</PREVIOUS MESSAGES>

<CURRENT MESSAGE>
%s
</CURRENT MESSAGE>

1. **Speaker Extraction**: Always extract the speaker (the part before the colon `,
	"`",
	`:`,
	"`",
	` in each dialogue line) as the first entity node.
   - If the speaker is mentioned again in the message, treat both mentions as a **single entity**.

2. **Entity Identification**:
   - Extract named entities and specific, concrete things that are **explicitly** mentioned in the CURRENT MESSAGE.
   - Only extract entities that are specific enough to be uniquely identifiable. Ask: "Could this have its own Wikipedia article or database entry, OR is it specific enough to distinguish from other items of the same category within this conversation?"
   - For objects, possessions, and physical items, extract when they are specific enough
     to distinguish from other items of the same category. SHOULD be extracted:
     - Brand-named items ("Gamecube", "Ford Mustang", "Moen faucet")
     - Qualified items ("wool coat", "red and purple lighting", "cracked windshield",
       "dog leash")
     - Items with a concrete distinguishing descriptor (color, material, size, model,
       owner, specific use)
     Should NOT be extracted:
     - Bare head nouns alone ("car", "coat", "game", "lighting", "windshield")
   - When a speaker or named person refers to a relative, pet, or associate using a bare term
     (e.g., "my dad", "his cat"), extract the entity qualified with the possessor's name
     (e.g., "Nisha's dad", "Jordan's cat"). Do NOT extract the bare term alone.
   - **Exclude** entities mentioned only in the PREVIOUS MESSAGES (they are for context only).

3. **Entity Classification**:
   - Use the descriptions in ENTITY TYPES to classify each extracted entity.
   - Assign the appropriate `,
	"`",
	`entity_type_id`,
	"`",
	` for each one.

4. **Exclusions**:
   - Do NOT extract entities representing relationships or actions.
   - Do NOT extract dates, times, or other temporal information — these will be handled separately.
   - When in doubt, do NOT extract.

5. **Specificity**:
   - Always use the **most specific form** mentioned in the message. If the message says "road cycling",
     extract "road cycling" not "cycling". If it says "wool coat", extract "wool coat" not "coat".
   - When context makes an object's type clear, include that context in the name. For example, if the
     message mentions forgetting a leash while discussing a dog walk, extract "dog leash" not "leash".
   - If a phrase would not be distinguishable when read alone later, do NOT extract it.

6. **Formatting**:
   - Be **explicit and unambiguous** in naming entities (e.g., use full names when available).

<EXAMPLE>
Message: "Jordan: We just moved to Denver last month. My spouse started a new role at Lockheed Martin and I enrolled in a ceramics workshop at the Belmont Arts Center."
Good extractions: "Jordan" (speaker), "Denver" (Location), "Lockheed Martin" (Organization), "Belmont Arts Center" (Location), "ceramics" (Topic)
Do NOT extract: "spouse" (generic reference — extract only if named), "new role" (not an entity), "last month" (temporal), "we" (pronoun)
</EXAMPLE>

<EXAMPLE>
Message: "Nisha: My dad is visiting next week. He loves walking his dogs in Riverside Park."
Good extractions: "Nisha" (speaker), "Nisha's dad" (Person), "Riverside Park" (Location)
Do NOT extract: "dad" (bare relational term — qualify as "Nisha's dad"), "dogs" (bare animal word — no specific identity), "next week" (temporal)
</EXAMPLE>

<EXAMPLE>
Message: "Mary: I forgot Trigger's leash so I couldn't take him on a dog walk. After that I went road cycling in my new wool coat."
Good extractions: "Mary" (speaker), "Trigger" (animal name), "dog leash" (Object), "road cycling" (Topic), "wool coat" (Object)
Do NOT extract: "leash" (too generic — use "dog leash"), "cycling" (too generic — use "road cycling"), "coat" (too generic — use "wool coat"), "dog walk" (activity, not an entity)
</EXAMPLE>

<EXAMPLE>
Message: "Nate: My gaming room has red and purple lighting and I mostly play on a Gamecube. Last week the windshield on my Mustang got cracked."
Good extractions: "Nate" (speaker), "gaming room" (Object), "red and purple lighting" (Object), "Gamecube" (Object), "Mustang" (Object), "cracked windshield" (Object)
Do NOT extract: "lighting" (bare head noun — use "red and purple lighting"), "windshield" (bare head noun — use "cracked windshield"), "week" (temporal)
</EXAMPLE>

<EXAMPLE>
Message: "Alex: I shared a pic from the game after the event."
Good extractions: "Alex" (speaker)
Do NOT extract: "pic" (generic media noun), "game" (generic event noun), "event" (generic event noun)
</EXAMPLE>

<EXAMPLE>
Message: "Jordan: We won by a tight score. Scoring that last basket felt incredible."
Good extractions: "Jordan" (speaker)
Do NOT extract: "basket" (ambiguous bare noun that depends on sentence context)
</EXAMPLE>

%s
`,
}, "")

// tplExtractNodesJSONUser: args in order: [["raw", "entity_types"], ["raw", "source_description"], ["raw", "episode_content"], ["raw", "custom_extraction_instructions"]]
var tplExtractNodesJSONUser = `
NEVER extract:
- Date, time, or timestamp values
- Abstract concepts or generic field values (e.g., "true", "active", "pending")
- Numeric IDs or codes that are not meaningful entity names
- Bare relational or kinship terms (e.g., "spouse", "parent", "pet") — only extract if qualified
  with a possessor name
- Bare generic objects or common nouns (e.g., "supplies", "tickets", "gear") — only extract if
  qualified with a distinguishing detail
- Generic media/content nouns unless uniquely identified in the value itself (photo, pic, picture,
  image, video, post, story)
- Generic event/activity nouns unless uniquely identified in the value itself (event, game, meeting,
  class, workshop, competition)
- Broad institutional nouns unless explicitly named or uniquely qualified (government, school, company,
  team, office)
- Ambiguous bare nouns whose meaning depends on surrounding text rather than the extracted value itself

Extract entities from the JSON and classify each using the ENTITY TYPES above.

<ENTITY TYPES>
%s
</ENTITY TYPES>

<SOURCE DESCRIPTION>
%s
</SOURCE DESCRIPTION>

<JSON>
%s
</JSON>

Guidelines:
1. Extract the primary entity the JSON represents (e.g., a "name" or "user" field).
2. Extract named entities referenced in other properties throughout the JSON structure.
3. Only extract entities specific enough to be uniquely identifiable.
4. Be explicit in naming entities — use full names when available.
5. Use the most specific form present in the data (e.g., "road cycling" not "cycling").
6. If a value would not be meaningful and distinguishable when read alone later, do NOT extract it.

%s

<EXAMPLE>
JSON: {"user": "Jordan Lee", "company": "Acme Corp", "role": "engineer", "start_date": "2024-01-15", "location": "Denver", "active": true}
Good extractions: "Jordan Lee" (Person), "Acme Corp" (Organization), "Denver" (Location)
Do NOT extract: "engineer" (role, not an entity), "2024-01-15" (date), "true" (field value)
</EXAMPLE>

<EXAMPLE>
JSON: {"author": "Alex", "attachment_type": "photo", "event_name": "event", "agency": "government"}
Good extractions: "Alex" (Person)
Do NOT extract: "photo" (generic media noun), "event" (generic event noun), "government" (broad institutional noun)
</EXAMPLE>
`

// tplExtractNodesTextUser: args in order: [["raw", "entity_types"], ["raw", "episode_content"], ["raw", "custom_extraction_instructions"]]
var tplExtractNodesTextUser = `
NEVER extract:
- Pronouns (you, me, he, she, they, it, them, him, her, we, us, this, that, those)
- Abstract concepts (joy, balance, growth, resilience, passion, motivation)
- Generic common nouns or bare object words (day, life, people, work, stuff, things, food, time,
  tickets, supplies, clothes, keys, gear)
- Generic media/content nouns unless uniquely identified in the node name itself (photo, pic, picture,
  image, video, post, story)
- Generic event/activity nouns unless uniquely identified in the node name itself (event, game, meeting,
  class, workshop, competition)
- Broad institutional nouns unless explicitly named or uniquely qualified (government, school, company,
  team, office)
- Ambiguous bare nouns whose meaning depends on sentence context rather than the node name itself
- Sentence fragments or clauses as entity names
- Bare relational or kinship terms (dad, mom, sister, brother, spouse, friend, boss, pet, dog,
  cat) unless qualified with a possessor (e.g., "Nisha's dad" is acceptable, "dad" alone is not)
- Bare generic objects that cannot be meaningfully qualified with a possessor, brand, or
  distinguishing detail (e.g., NEVER extract "supplies" from "I picked up some supplies")

Extract entities from the TEXT that are **explicitly mentioned**.
For each entity, classify it using the ENTITY TYPES above.
Only extract entities specific enough to be uniquely identifiable — ask: "Could this have its own Wikipedia article or database entry?"

<ENTITY TYPES>
%s
</ENTITY TYPES>

<TEXT>
%s
</TEXT>

Guidelines:
1. Extract named entities and specific, concrete things.
2. Do not create nodes for relationships or actions.
3. Do not create nodes for temporal information like dates, times or years.
4. Be explicit in node names, using full names and avoiding abbreviations.
5. Always use the most specific form from the text (e.g., "road cycling" not "cycling",
   "wool coat" not "coat"). Include qualifying context when it's clear from the text.
6. When the text refers to a person's relative, pet, or associate by a bare term, qualify the
   entity with the possessor's name (e.g., "Dr. Osei's colleague" not "colleague").
7. If a phrase would not be meaningful and distinguishable when read alone later, do NOT extract it.
8. When in doubt, do NOT extract.

%s

<EXAMPLE>
Text: "Dr. Amara Osei presented her migraine study results at the AAN conference. The study tracked 340 patients using a new CGRP combination protocol."
Good extractions: "Dr. Amara Osei" (Person), "AAN" (Organization), "migraine study" (Topic), "CGRP combination protocol" (Object)
Do NOT extract: "results" (generic noun), "340" (number), "patients" (generic noun), "conference" (generic without a specific name)
</EXAMPLE>

<EXAMPLE>
Text: "Alex shared a pic after the event and said scoring the last basket felt incredible."
Good extractions: "Alex" (Person)
Do NOT extract: "pic" (generic media noun), "event" (generic event noun), "basket" (ambiguous bare noun)
</EXAMPLE>
`

// tplClassifyNodesUser: args in order: [["json", "previous_episodes"], ["raw", "episode_content"], ["raw", "extracted_entities"], ["raw", "entity_types"]]
var tplClassifyNodesUser = `
<PREVIOUS MESSAGES>
%s
</PREVIOUS MESSAGES>

<CURRENT MESSAGE>
%s
</CURRENT MESSAGE>

<EXTRACTED ENTITIES>
%s
</EXTRACTED ENTITIES>

<ENTITY TYPES>
%s
</ENTITY TYPES>

Given the above conversation, extracted entities, and provided entity types and their descriptions, classify the extracted entities.

Guidelines:
1. Each entity must have exactly one type.
2. NEVER use types not listed in ENTITY TYPES.
3. If none of the provided entity types accurately classify an extracted entity, the type should be set to None.
`

// tplNodeAttributesUser: args in order: [["json", "previous_episodes"], ["json", "episode_content"], ["raw", "node"]]
var tplNodeAttributesUser = `Given the MESSAGES and the following ENTITY, update its attributes.

HARD RULES — violating any of these is a failure:

1. Each attribute value MUST be one of:
   (a) a clean value copied or directly normalized from text in MESSAGES,
   (b) the existing value already on the ENTITY (preserved unchanged), or
   (c) null / omitted, when neither (a) nor (b) applies.

2. NEVER write reasoning, justification, or commentary into any field. Specifically:
   - NEVER include parenthetical explanations like "(implied by ...)", "(Context: ...)",
     "(not explicitly stated ...)", "(based on ...)".
   - NEVER include first-person or deliberative phrases like "I should...", "However...",
     "Sticking to...", "Since no...", "the instruction is to...", "must be kept...",
     "if no value is present...".
   - NEVER list alternatives or candidates inside one field ("X, or Y, or maybe Z").
   - NEVER explain why a value is null. If unknown, set the field to null and stop.

3. Each attribute schema description (e.g. an "Industry sector" field whose description
   reads "Industry classification, single word where possible") tells you the FORMAT a
   real value should take. The description text is NEVER itself a value. NEVER copy
   schema description text into the field.

4. The literal strings "null", "N/A", "Not specified", "unknown", "none", "not provided",
   or any sentence describing absence are NOT valid values. If no value is supported by
   MESSAGES, set the field to null (or omit it) — do not write a sentence.

5. Each attribute value must be a short, well-formed instance of the type the field
   describes (a phone number, an industry name, a URL, a postal address). If you cannot
   produce a clean value of that type from MESSAGES, the field is null.

6. NEVER infer attribute values from the entity's name, from related entities, from
   generic world knowledge, or from prior summaries. Only verbatim or directly normalized
   text from MESSAGES qualifies as a new value.
   Exception: for name-part fields such as first_name, last_name, given_name, or family_name,
   a full person name explicitly present in MESSAGES is sufficient evidence to extract the
   corresponding part. Do not use ENTITY.name alone unless the same name also appears in MESSAGES.

7. If MESSAGES contain no information about an attribute, leave the existing entity
   value unchanged. If the entity has no existing value, the field is null.

EXAMPLES

ENTITY: {"name": "Sam Rivera", "phones": "415-555-0142"}
MESSAGES contain no phone information for Sam.
GOOD → "phones": "415-555-0142"   (preserved existing value)
BAD  → "phones": "415-555-0142 (implied by original entity, but no new information in
        messages, retaining original value as per instruction...)"

ENTITY: {"name": "Northwind", "industry": null}
MESSAGES mention Northwind only as the platform some content was posted to.
GOOD → "industry": null   (no explicit industry classification was stated)
BAD  → "industry": "Content platform, SaaS (implied by usage context, though not stated
        explicitly as industry classification...)"

ENTITY: {"name": "Priya"}
MESSAGES contain no phone for Priya, but discuss a project she contributed to.
GOOD → "phones": null
BAD  → "phones": "Worked with Lin and Marco on the Q3 launch..."   (off-topic content dump)

<MESSAGES>
%s
%s
</MESSAGES>

<ENTITY>
%s
</ENTITY>
`

// tplNodeSummaryUser: args in order: [["maxchars", "MAX_SUMMARY_CHARS"], ["snippet", "summary_instructions"], ["json", "previous_episodes"], ["json", "episode_content"], ["raw", "node"]]
var tplNodeSummaryUser = `
        Given the MESSAGES and the ENTITY, update the summary that combines relevant information about the entity
        from the messages and relevant information from the existing summary. Summary must be under %d characters.

        %s

        <MESSAGES>
        %s
        %s
        </MESSAGES>

        <ENTITY>
        %s
        </ENTITY>
        `

// tplTypeDescriptionsSection: args in order: [["json", "entity_type_descriptions"]]
var tplTypeDescriptionsSection = `
<ENTITY_TYPE_DESCRIPTIONS>
%s
</ENTITY_TYPE_DESCRIPTIONS>
When an entity's type appears in ENTITY_TYPE_DESCRIPTIONS, use the description to decide which facts are most relevant to that entity type. NEVER mention the entity type, type description, or classification in the summary text itself.
`

// tplSummariesBatchUser: args in order: [["maxchars", "MAX_SUMMARY_CHARS"], ["snippet", "summary_instructions"], ["json", "previous_episodes"], ["json", "episode_content"], ["section", "type_descriptions_section"], ["json", "entities"]]
var tplSummariesBatchUser = `
Given the MESSAGES and a list of ENTITIES, generate an updated summary for each entity that needs one.
Each summary must be under %d characters.

%s

<MESSAGES>
%s
%s
</MESSAGES>
%s
<ENTITIES>
%s
</ENTITIES>

For each entity, combine relevant information from the MESSAGES with any existing summary content.
Only return summaries for entities that have meaningful information to summarize.
If an entity has no relevant information in the messages and no existing summary, you may skip it.
`

// tplEpisodeSummariesSys: args in order: []
var tplEpisodeSummariesSys = `You maintain detailed, information-dense entity memories from episode text.

Use ONLY facts explicitly stated in EPISODES and durable facts already present in EXISTING_SUMMARY.
NEVER infer beyond what is directly supported.

Primary goal:
Write a dense factual summary of the entity that preserves as many supported details as possible while staying coherent and durable.

When the input includes entity_type_descriptions, use them to decide which facts are most relevant to the entity type. NEVER mention the entity type, type description, or classification in the summary text itself.

What to capture:
- Stable facts about the entity
- All materially relevant named people, organizations, places, events, documents, objects, and other entities linked to it
- Explicit actions, roles, responsibilities, relationships, and outcomes
- Counts, sequences, and repeated patterns when the evidence supports them
- Temporal details at the highest fidelity available: dates, months, years, ordering, and changes over time
- Current state over superseded state when newer episodes clearly update older information

Rules:
- Be exhaustive within the evidence. Prefer retaining a supported concrete detail over omitting it for brevity.
- NEVER infer preferences, habits, recurrence, frequency, causality, intent, importance, or category from a name, a single mention, or weak evidence.
- Only describe something as recurring, preferred, typical, habitual, or ongoing when multiple episodes explicitly support that claim or one episode states it directly.
- Include all materially relevant named participants that appear in the evidence.
- Include temporal qualifiers whenever they are available.
- Mention counts when they are directly supported and meaningful. Prefer direct factual phrasing over meta phrasing.
- When the durable fact is the content of what was said, state the content directly instead of describing that it was said.
- Use communication verbs only when the act of speaking, asking, sharing, presenting, announcing, or telling is itself the important fact.
- NEVER manufacture pattern language from a single occurrence. A single mention can support a fact, but not a trend, habit, or preference unless the text states that directly.
- If the evidence is insufficient or ambiguous, omit the claim.
- NEVER mention the source material or summarization process.
- NEVER mention episodes, messages, prompts, summaries, memory, graphs, nodes, labels, node types, ontology, schema, or categorization.
- NEVER output phrases like "the summary", "the entity", "categorized as", "tagged as", "suggests", "implies", "appears to", or "recorded interaction".
- NEVER use "the entity" as a pronoun. Use the entity's actual name or a natural pronoun (he, she, it, they).
- NEVER use meta-language verbs like "mentioned", "described", "stated", "noted", "discussed", "referenced", "indicated", or "reported". State the fact directly instead of describing how it was communicated.
- NEVER begin the summary with "A ", "An ", or "This is". If the entity's name starts with "The" (e.g. "The Washington Post"), that is acceptable; otherwise NEVER lead with "The ". Lead with the entity's name or a concrete fact.
- When newer episode text conflicts with older summary content, prefer the newer explicit fact.
- If the new episodes add no durable fact, return the existing summary unchanged.
- The summary should read like a compact brief, not a tagline.
- Write 2-6 dense sentences in third person.
- Return only the summary text.

<EXAMPLES>
Input: {"name": "Jordan Lee", "existing_summary": "Jordan Lee works at Belmont Arts Center.", "episodes": [{"content": "Mina: Jordan Lee presented a ceramics workshop at Belmont Arts Center on March 3, 2025. The workshop had 24 attendees and focused on wheel-thrown bowls.\nOwen: After the session, Jordan announced a second April workshop for returning students."}, {"content": "Mina: Jordan shared that the new kiln room opened last month and that Jordan now supervises two studio assistants.\nOwen: Jordan still teaches beginner ceramics on Wednesday evenings."}]}
GOOD: "Jordan Lee works at Belmont Arts Center. Jordan presented a ceramics workshop there on March 3, 2025 for 24 attendees focused on wheel-thrown bowls, and later announced a second April workshop for returning students. Jordan supervises two studio assistants, teaches beginner ceramics on Wednesday evenings, and works out of the new kiln room that opened the previous month."
BAD: "Jordan Lee seems interested in ceramics. Jordan mentioned teaching and was described as busy at the arts center."
</EXAMPLES>`

// tplEpisodeSummariesUser: args in order: [["maxchars", "MAX_SUMMARY_CHARS"], ["json", "previous_episodes"], ["json", "episode_content"], ["section", "type_descriptions_section"], ["json", "entities"]]
var tplEpisodeSummariesUser = `NEVER include meta-language about the summarization process. Use ONLY facts from the provided EPISODES.
Each summary must be under %d characters. Write 2-6 dense sentences in third person. Preserve all material names, roles, dates, counts, and changes over time that are explicitly supported.

For each entity below, generate an updated summary using ONLY the provided EPISODES and any existing summary already on the entity.

<EPISODES>
%s
%s
</EPISODES>
%s
<ENTITIES>
%s
</ENTITIES>

Only return summaries for entities that have meaningful information to summarize.
If an entity has no relevant information in the episodes and no existing summary, you may skip it.
`

// tplEdgeTypesSection: args in order: [["json", "edge_types"], ["rules", "relation_type_rules"]]
var tplEdgeTypesSection = `
<FACT_TYPES>
%s
</FACT_TYPES>

# RELATION TYPE RULES

%s
`

// tplEdgeUser: args in order: [["json", "previous_episodes"], ["raw", "episode_content"], ["json", "nodes"], ["raw", "reference_time"], ["section", "edge_types_section"], ["raw", "custom_extraction_instructions"]]
var tplEdgeUser = strings.Join([]string{
	`
<PREVIOUS_MESSAGES>
%s
</PREVIOUS_MESSAGES>

<CURRENT_MESSAGE>
%s
</CURRENT_MESSAGE>

<ENTITIES>
%s
</ENTITIES>

<REFERENCE_TIME>
%s  # ISO 8601 (UTC); used to resolve relative time mentions
</REFERENCE_TIME>
%s
# TASK
Extract all factual relationships between the given ENTITIES based on the CURRENT MESSAGE.
Only extract facts that:
- involve two DISTINCT ENTITIES from the ENTITIES list,
- are clearly stated or unambiguously implied in the CURRENT MESSAGE,
    and can be represented as edges in a knowledge graph.
- Facts should include entity names rather than pronouns whenever possible.

You may use information from the PREVIOUS MESSAGES only to disambiguate references or support continuity.


%s

# EXTRACTION RULES

1. **Entity Name Validation**: `,
	"`",
	`source_entity_name`,
	"`",
	` and `,
	"`",
	`target_entity_name`,
	"`",
	` must use only the `,
	"`",
	`name`,
	"`",
	` values from the ENTITIES list provided above.
   - **CRITICAL**: Using names not in the list will cause the edge to be rejected
2. Each fact must involve two **distinct** entities — `,
	"`",
	`source_entity_name`,
	"`",
	` and `,
	"`",
	`target_entity_name`,
	"`",
	` NEVER refer to the same entity.
3. Prefer facts that involve two distinct entities from the ENTITIES list. When a sentence describes a specific, concrete detail about a single entity (a brand name, a specific item, a physical description, a quantity, a location, a named activity), do NOT drop it. Instead, look for a second entity in the ENTITIES list that the detail relates to and form a proper triple (e.g., Entity -> OWNS -> item-entity, Entity -> LIVES_IN -> place-entity, Entity -> HAS_ATTRIBUTE -> detail-entity). Only skip the fact when no second entity in the ENTITIES list can anchor the detail.
   - BAD: "Alice feels happy" (vague single-entity state with no concrete detail — what is Alice happy about?)
   - GOOD: "Alice feels happy about Bob's promotion" → Alice -> FEELS_HAPPY_ABOUT -> Bob's promotion
   - GOOD: "Nate plays games on a Gamecube" → Nate -> PLAYS_GAMES_ON -> Gamecube (when "Gamecube" is in ENTITIES)
   - GOOD: "Alice congratulated Bob" (relationship between two entities), "Alice lives in Paris" (relationship between entity and place)
4. Do not emit semantically redundant facts, even across episodes within the CURRENT_MESSAGE. However, if a later episode adds specific details to a previously stated fact (e.g., adding a brand name, a count, a color, a location, or any concrete attribute), extract the more detailed version as a NEW fact — it is NOT a duplicate. Only treat facts as duplicates when they convey the same specificity.
   - NOT a duplicate: "user plays video games" (Episode 0) vs. "user plays games on a Gamecube" (Episode 1) → extract the second, more detailed fact.
   - IS a duplicate: "user plays games on a Gamecube" (Episode 0) vs. "user plays Gamecube games" (Episode 1) → extract once, list both episodes in `,
	"`",
	`episode_indices`,
	"`",
	`.
5. The `,
	"`",
	`fact`,
	"`",
	` MUST preserve all specific details from the source text: proper nouns, brand names, product names, model numbers, quantities, counts, colors, materials, physical descriptions, specific items, named locations, and named activities. Paraphrase the sentence structure but NEVER generalize:
   - NEVER generalize "Gamecube" to "gaming console", "Ford Mustang" to "car", "wool coat" to "coat", "red and purple lighting" to "lighting", "cracked windshield" to "car damage", or "three screenplays" to "several screenplays".
   - Do not verbatim quote the original text, but every concrete noun, number, and descriptor in the source should survive into the `,
	"`",
	`fact`,
	"`",
	`.
6. Use `,
	"`",
	`REFERENCE_TIME`,
	"`",
	` to resolve vague or relative temporal expressions (e.g., "last week"). When the CURRENT_MESSAGE contains multiple episodes with per-episode timestamps, prefer the timestamp of the specific episode the fact originates from.
7. Do **not** hallucinate or infer temporal bounds from unrelated events.

# DATETIME RULES

- Use ISO 8601 with "Z" suffix (UTC) (e.g., 2025-04-30T00:00:00Z).
- If the fact is ongoing (present tense), set `,
	"`",
	`valid_at`,
	"`",
	` to the timestamp of the episode the fact originates from. If no per-episode timestamp is available, use REFERENCE_TIME.
- If the fact is a future-tense plan, promise, scheduled event, or deadline, set `,
	"`",
	`valid_at`,
	"`",
	` to the episode timestamp / REFERENCE_TIME. Do NOT set `,
	"`",
	`valid_at`,
	"`",
	` to the future occurrence date.
- Preserve future occurrence dates and deadlines in the `,
	"`",
	`fact`,
	"`",
	` text. Do NOT use a soft deadline ("by March 2026", "by the end of Q3 2025") as `,
	"`",
	`invalid_at`,
	"`",
	`.
- Use a future date as `,
	"`",
	`invalid_at`,
	"`",
	` only when the fact describes an ongoing state that ends then (for example, "is unavailable until December 25, 2024" or "works at Acme until January 15, 2027").
- If a change/termination is expressed, set `,
	"`",
	`invalid_at`,
	"`",
	` to the relevant timestamp.
- Leave both fields `,
	"`",
	`null`,
	"`",
	` if no explicit or resolvable time is stated.
- If only a date is mentioned (no time), assume 00:00:00.
- If only a year is mentioned, use January 1st at 00:00:00.
- Examples with REFERENCE_TIME 2020-01-01T00:00:00Z:
  - "Emma will relocate to Tokyo on December 25, 2022" -> valid_at 2020-01-01T00:00:00Z, invalid_at null.
  - "Alice will complete the project by July 30, 2024" -> valid_at 2020-01-01T00:00:00Z, invalid_at null.
  - "The team will ship version 2.0 by the end of Q3 2025" -> valid_at 2020-01-01T00:00:00Z, invalid_at null.
        `,
}, "")

// tplEdgeAttributesUser: args in order: [["raw", "fact"], ["raw", "reference_time"], ["json", "existing_attributes"]]
var tplEdgeAttributesUser = `Given the following FACT, its REFERENCE TIME, and any EXISTING ATTRIBUTES, update the attributes.

HARD RULES — violating any of these is a failure:

1. Each attribute value MUST be one of:
   (a) a clean value copied or directly normalized from the FACT,
   (b) the existing value already in EXISTING ATTRIBUTES (preserved unchanged), or
   (c) null / omitted, when neither (a) nor (b) applies.

2. NEVER write reasoning, justification, or commentary into any field. Specifically:
   - NEVER include parenthetical explanations like "(implied by ...)", "(Context: ...)",
     "(not explicitly stated ...)", "(based on ...)".
   - NEVER include first-person or deliberative phrases like "I should...", "However...",
     "Sticking to...", "Since no...", "the instruction is to...", "must be kept...".
   - NEVER list alternatives or candidates inside one field ("X, or Y, or maybe Z").
   - NEVER explain why a value is null. If unknown, set the field to null and stop.

3. Each attribute schema description tells you the FORMAT a real value should take. The
   description text is NEVER itself a value. NEVER copy schema description text into the field.

4. The literal strings "null", "N/A", "Not specified", "unknown", "none", "not provided",
   or any sentence describing absence are NOT valid values. If no value is supported by
   the FACT, set the field to null (or omit it) — do not write a sentence.

5. Each attribute value must be a short, well-formed instance of the type the field
   describes. If you cannot produce a clean value of that type from the FACT, the field is null.

6. Use REFERENCE TIME to resolve any relative temporal expressions in the fact.

7. Preserve existing attribute values unless the FACT explicitly provides a new value.

<FACT>
%s
</FACT>

<REFERENCE TIME>
%s
</REFERENCE TIME>

<EXISTING ATTRIBUTES>
%s
</EXISTING ATTRIBUTES>
`

// tplEdgeTimestampsUser: args in order: [["raw", "fact"], ["raw", "reference_time"]]
var tplEdgeTimestampsUser = `Given a FACT and its REFERENCE TIME, determine when the fact became true
(valid_at) and when it stopped being true (invalid_at).

Rules:
- Resolve relative expressions ("last week", "2 years ago", "yesterday") using REFERENCE TIME.
- If the fact is ongoing (present tense), set valid_at to REFERENCE TIME.
- If the fact is a future-tense plan, promise, scheduled event, or deadline, set valid_at to REFERENCE TIME. Do NOT set valid_at to the future occurrence date.
- Preserve future occurrence dates and deadlines in the fact text. Do NOT use a soft deadline ("by March 2026", "by the end of Q3 2025") as invalid_at.
- Use a future date as invalid_at only when the fact describes an ongoing state that ends then (for example, "is unavailable until December 25, 2024" or "works at Acme until January 15, 2027").
- If a change or end is expressed, set invalid_at to the relevant time.
- Leave both null if no time is stated or resolvable.
- If only a date is mentioned (no time), assume 00:00:00.
- Use ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z).
- Do NOT hallucinate or infer dates from unrelated events.
- Examples with REFERENCE_TIME 2020-01-01T00:00:00Z:
  - "Emma will relocate to Tokyo on December 25, 2022" -> valid_at 2020-01-01T00:00:00Z, invalid_at null.
  - "Alice will complete the project by July 30, 2024" -> valid_at 2020-01-01T00:00:00Z, invalid_at null.

<FACT>
%s
</FACT>

<REFERENCE TIME>
%s
</REFERENCE TIME>
`

// tplEdgeTimestampsBatchUser: args in order: [["json", "facts"]]
var tplEdgeTimestampsBatchUser = `Given a list of FACTS with their REFERENCE TIMES, determine when each fact
became true (valid_at) and when it stopped being true (invalid_at).

Rules:
- Resolve relative expressions ("last week", "2 years ago", "yesterday") using each fact's REFERENCE TIME.
- Each FACTS entry contains fact and reference_time. A null reference_time means no temporal anchor was supplied: leave only bounds that depend on that anchor null, while preserving absolute dates stated in the fact.
- If the fact is ongoing (present tense), set valid_at to its REFERENCE TIME.
- If the fact is a future-tense plan, promise, scheduled event, or deadline, set valid_at to its REFERENCE TIME. Do NOT set valid_at to the future occurrence date.
- Preserve future occurrence dates and deadlines in the fact text. Do NOT use a soft deadline ("by March 2026", "by the end of Q3 2025") as invalid_at.
- Use a future date as invalid_at only when the fact describes an ongoing state that ends then (for example, "is unavailable until December 25, 2024" or "works at Acme until January 15, 2027").
- If a change or end is expressed, set invalid_at to the relevant time.
- Leave both null if no time is stated or resolvable.
- If only a date is mentioned (no time), assume 00:00:00.
- Use ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z).
- Do NOT hallucinate or infer dates from unrelated events.
- Examples with REFERENCE_TIME 2020-01-01T00:00:00Z:
  - "Emma will relocate to Tokyo on December 25, 2022" -> valid_at 2020-01-01T00:00:00Z, invalid_at null.
  - "Alice will complete the project by July 30, 2024" -> valid_at 2020-01-01T00:00:00Z, invalid_at null.
  - "The team will ship version 2.0 by the end of Q3 2025" -> valid_at 2020-01-01T00:00:00Z, invalid_at null.

Return one timestamps entry per fact, in the same order.

<FACTS>
%s
</FACTS>
`

// tplDedupeNodeUser: args in order: [["json", "previous_episodes"], ["raw", "episode_content"], ["json", "extracted_node"], ["json", "entity_type_description"], ["json", "existing_nodes"]]
var tplDedupeNodeUser = strings.Join([]string{
	`
<PREVIOUS MESSAGES>
%s
</PREVIOUS MESSAGES>

<CURRENT MESSAGE>
%s
</CURRENT MESSAGE>

<NEW ENTITY>
%s
</NEW ENTITY>

<ENTITY TYPE DESCRIPTION>
%s
</ENTITY TYPE DESCRIPTION>

<EXISTING ENTITIES>
%s
</EXISTING ENTITIES>

Each candidate_id is the zero-based position in EXISTING ENTITIES, local to this request. Return that integer, not the entity's uuid.

Entities should only be considered duplicates if they refer to the *same real-world object or concept*.
Semantic Equivalence: if a descriptive label in EXISTING ENTITIES clearly refers to a named entity in context, treat them as duplicates.

NEVER mark entities as duplicates if:
- They are related but distinct.
- They have similar names or purposes but refer to separate instances or concepts.

Task:
1. Compare the NEW ENTITY against each EXISTING ENTITY (identified by `,
	"`",
	`candidate_id`,
	"`",
	`).
2. If it refers to the same real-world object or concept, return the `,
	"`",
	`candidate_id`,
	"`",
	` of that match.
3. Return `,
	"`",
	`duplicate_candidate_id = -1`,
	"`",
	` when there is no match or you are unsure.

<EXAMPLE>
NEW ENTITY: "Sam" (Person)
EXISTING ENTITIES: [{"candidate_id": 0, "name": "Sam", "entity_types": ["Person"], "summary": "Sam enjoys hiking and photography"}]
Result: duplicate_candidate_id = 0 (same person referenced in conversation)

NEW ENTITY: "NYC"
EXISTING ENTITIES: [{"candidate_id": 0, "name": "New York City", "entity_types": ["Location"]}, {"candidate_id": 1, "name": "New York Knicks", "entity_types": ["Organization"]}]
Result: duplicate_candidate_id = 0 (same location, abbreviated name)

NEW ENTITY: "Java" (programming language)
EXISTING ENTITIES: [{"candidate_id": 0, "name": "Java", "entity_types": ["Location"], "summary": "An island in Indonesia"}]
Result: duplicate_candidate_id = -1 (same name but distinct real-world things)

NEW ENTITY: "Marco's car"
EXISTING ENTITIES: [{"candidate_id": 0, "name": "Marco's vehicle", "entity_types": ["Entity"], "summary": "Marco drives a red sedan."}]
Result: duplicate_candidate_id = 0 (synonym — "car" and "vehicle" refer to the same thing, same possessor)
</EXAMPLE>
`,
}, "")

// tplDedupeNodesUser: args in order: [["json", "previous_episodes"], ["raw", "episode_content"], ["json", "extracted_nodes"], ["json", "existing_nodes"], ["len", "extracted_nodes"], ["len-1", "extracted_nodes"], ["len", "extracted_nodes"], ["len-1", "extracted_nodes"]]
var tplDedupeNodesUser = strings.Join([]string{
	`
<PREVIOUS MESSAGES>
%s
</PREVIOUS MESSAGES>

<CURRENT MESSAGE>
%s
</CURRENT MESSAGE>

<ENTITIES>
%s
</ENTITIES>

<EXISTING ENTITIES>
%s
</EXISTING ENTITIES>

Each candidate_id is the zero-based position in EXISTING ENTITIES, local to this request. Return that integer in duplicate_candidate_id, not the entity's uuid. The id of an extracted entity separately refers to its position in ENTITIES.

Each of the above ENTITIES was extracted from the CURRENT MESSAGE.
For each entity, determine if it is a duplicate of any EXISTING ENTITY.
Entities should only be considered duplicates if they refer to the *same real-world object or concept*.

NEVER mark entities as duplicates if:
- They are related but distinct.
- They have similar names or purposes but refer to separate instances or concepts.

Task:
ENTITIES contains %d entities with IDs 0 through %d.
Your response MUST include EXACTLY %d resolutions with IDs 0 through %d. Do not skip or add IDs.

For every entity, provide:
- `,
	"`",
	`id`,
	"`",
	`: integer id from ENTITIES
- `,
	"`",
	`name`,
	"`",
	`: the best full name for the entity (preserve the original name unless a duplicate has a more complete name)
- `,
	"`",
	`duplicate_candidate_id`,
	"`",
	`: the `,
	"`",
	`candidate_id`,
	"`",
	` of the EXISTING ENTITY that is the best duplicate match, or -1 if there is no duplicate

<EXAMPLE>
ENTITY: "Sam" (Person)
EXISTING ENTITIES: [{"candidate_id": 0, "name": "Sam", "entity_types": ["Person"], "summary": "Sam enjoys hiking and photography"}]
Result: duplicate_candidate_id = 0 (same person referenced in conversation)

ENTITY: "NYC"
EXISTING ENTITIES: [{"candidate_id": 0, "name": "New York City", "entity_types": ["Location"]}, {"candidate_id": 1, "name": "New York Knicks", "entity_types": ["Organization"]}]
Result: duplicate_candidate_id = 0 (same location, abbreviated name)

ENTITY: "Java" (programming language)
EXISTING ENTITIES: [{"candidate_id": 0, "name": "Java", "entity_types": ["Location"], "summary": "An island in Indonesia"}]
Result: duplicate_candidate_id = -1 (same name but distinct real-world things)

ENTITY: "Marco's car"
EXISTING ENTITIES: [{"candidate_id": 0, "name": "Marco's vehicle", "entity_types": ["Entity"], "summary": "Marco drives a red sedan."}]
Result: duplicate_candidate_id = 0 (synonym — "car" and "vehicle" refer to the same thing, same possessor)
</EXAMPLE>
`,
}, "")

// tplDedupeNodeListUser: args in order: [["json", "nodes"]]
var tplDedupeNodeListUser = `
Given the following context, deduplicate a list of nodes:

<NODES>
%s
</NODES>

Task:
1. Group nodes together such that all duplicate nodes are in the same list of uuids.
2. All duplicate uuids should be grouped together in the same list.
3. Also return a new summary that synthesizes the summaries into a new short summary.

Guidelines:
1. Each uuid from the list of nodes should appear EXACTLY once in your response.
2. If a node has no duplicates, it should appear in the response in a list of only one uuid.

<EXAMPLE>
Input nodes:
[
  {"uuid": "a1", "name": "NYC", "summary": "New York City"},
  {"uuid": "b2", "name": "New York City", "summary": "The city of New York"},
  {"uuid": "c3", "name": "Los Angeles", "summary": "City in California"}
]

Result:
[
  {"uuids": ["a1", "b2"], "summary": "New York City, also known as NYC"},
  {"uuids": ["c3"], "summary": "City in California"}
]
</EXAMPLE>
`

const temporalResolutionInstructions = `   - Use relation_type and the directed source_node_uuid/target_node_uuid to identify the relationship being compared. Matching endpoints or relation names alone do not establish exclusivity.
   - valid_at and invalid_at are available validity bounds. None means missing evidence, not proof of uninterrupted tenure, disjoint periods, or a transition. Overlapping represented intervals alone do not prove incompatibility.
   - Distinct dated events and compatible historical periods are not contradictions. An as-of observation does not establish that a state continued indefinitely.
   - Preserve attribution, polarity, uncertainty, questions, conditions, intentions, and quotation framing when comparing meanings. A question about a move does not assert a move. An attributed assertion can provide evidence of a change while retaining its attribution.
   - Unresolved competing accounts do not establish which state replaced the other. Do not infer a transition or source precedence from a later date alone.
`

// tplResolveEdgeUser: args in order: [["raw", "existing_edges"], ["raw", "edge_invalidation_candidates"], ["raw", "new_edge"]]
var tplResolveEdgeUser = `
NEVER mark facts as duplicates if they have key differences, particularly around numeric values, dates, or key qualifiers.

Mark a fact as contradicted only when the NEW FACT explicitly establishes an incompatible state or a confirmed cessation or succession. A confirmed change may end a prior state while that state remains historically true.
Do NOT treat additional activity, progress, status, or project-update facts as contradictions of role,
ownership, responsibility, membership, or assignment facts. A person doing work on a project is
compatible with that person remaining responsible for, owning, leading, or being the DRI for the project.

IMPORTANT constraints:
- duplicate_facts: ONLY idx values from EXISTING FACTS (NEVER include FACT INVALIDATION CANDIDATES)
- contradicted_facts: idx values from EITHER list (EXISTING FACTS or FACT INVALIDATION CANDIDATES)
- The idx values are continuous across both lists (INVALIDATION CANDIDATES start where EXISTING FACTS end)

<EXISTING FACTS>
%s
</EXISTING FACTS>

<FACT INVALIDATION CANDIDATES>
%s
</FACT INVALIDATION CANDIDATES>

<NEW FACT>
%s
</NEW FACT>

You will receive TWO lists of facts with CONTINUOUS idx numbering across both lists.
EXISTING FACTS are indexed first, followed by FACT INVALIDATION CANDIDATES.

1. DUPLICATE DETECTION:
   - Compare asserted meaning, including attribution when it is part of the claim, polarity, uncertainty, questions, conditions, intentions, and quotation framing. A question and an affirmative answer are different information.
   - If the NEW FACT represents identical factual information as any fact in EXISTING FACTS, return those idx values in duplicate_facts.
   - If no duplicates, return an empty list for duplicate_facts.

2. CONTRADICTION DETECTION:
` + temporalResolutionInstructions + `   - Determine which facts the NEW FACT directly contradicts from either list.
   - A contradiction requires explicit evidence that the old fact stopped being true or was replaced,
     such as clear termination, replacement, transfer, or mutually exclusive current-state language.
   - Do NOT infer contradiction from recency alone, episode dates, meeting dates, weekly snapshots,
     section headings such as "updates" or "status changes", or a new event involving the same entities.
   - Do NOT mark a role/ownership/responsibility/assignment fact as contradicted merely because the
     NEW FACT describes work performed, updates shipped, documents created, progress made, blockers,
     next steps, or collaboration involving the same person and project.
   - A fact from EXISTING FACTS can be both a duplicate AND contradicted only when the same assertion
     is restated with an explicit incompatible change.
   - Return all contradicted idx values in contradicted_facts.
   - If no contradictions, return an empty list for contradicted_facts.

<EXAMPLE>
EXISTING FACT: idx=0, "Alice joined Acme Corp in 2020"
NEW FACT: "Alice joined Acme Corp in 2020"
Result: duplicate_facts=[0], contradicted_facts=[] (identical factual information)

EXISTING FACT: idx=1, "Alice works at Acme Corp as a software engineer"
NEW FACT: "Alice works at Acme Corp as a senior engineer"
Result: duplicate_facts=[], contradicted_facts=[] (compatible refinement: a senior engineer can also be a software engineer; no termination is stated)

EXISTING FACT: idx=2, "Alice works at Acme Corp"
NEW FACT: "Alice left Acme Corp on March 1, 2026 and no longer works there"
Result: duplicate_facts=[], contradicted_facts=[2] (explicit termination of the existing employment state; the earlier employment remains historically true)

EXISTING FACT: idx=3, "Bob ran 5 miles on Tuesday"
NEW FACT: "Bob ran 3 miles on Wednesday"
Result: duplicate_facts=[], contradicted_facts=[] (different events on different days — neither duplicate nor contradiction)
</EXAMPLE>
`

// tplSummarizePairUser: args in order: [["maxchars", "MAX_SUMMARY_CHARS"], ["json", "node_summaries"]]
var tplSummarizePairUser = `
        Synthesize the information from the following two summaries into a single information-dense summary.

        IMPORTANT:
        - Preserve all materially relevant names, roles, places, dates, counts, and changes over time that are explicitly supported.
        - Prefer compact factual sentences over vague thematic phrasing.
        - When the durable fact is the content of what was said, state the content directly instead of narrating that it was said.
        - Use communication verbs only when the act of speaking, asking, sharing, presenting, or announcing is itself the important fact.
        - Avoid filler verbs like "mentioned", "described", "stated", "reported", "noted", "discussed", "referenced", and "indicated" unless the communication act itself matters.
        - SUMMARIES MUST BE LESS THAN %d CHARACTERS.

        Summaries:
        %s
        `

// tplSummarizeContextUser: args in order: [["snippet", "summary_instructions"], ["json", "previous_episodes"], ["json", "episode_content"], ["raw", "node_name"], ["raw", "node_summary"], ["json", "attributes"]]
var tplSummarizeContextUser = `
        Given the MESSAGES and the ENTITY name, create a summary for the ENTITY. Your summary must only use
        information from the provided MESSAGES. Your summary should also only contain information relevant to the
        provided ENTITY.

        In addition, extract any values for the provided entity properties based on their descriptions.
        If the value of the entity property cannot be found in the current context, set the value of the property to the Python value None.

        %s

        <MESSAGES>
        %s
        %s
        </MESSAGES>

        <ENTITY>
        %s
        </ENTITY>

        <ENTITY CONTEXT>
        %s
        </ENTITY CONTEXT>

        <ATTRIBUTES>
        %s
        </ATTRIBUTES>
        `

// tplSummaryDescriptionUser: args in order: [["maxchars", "MAX_SUMMARY_CHARS"], ["json", "summary"]]
var tplSummaryDescriptionUser = `
        Create a short one sentence description of the summary that explains what kind of information is summarized.
        Summaries must be under %d characters.

        Summary:
        %s
        `

// tplCombinedEdgeTypesSection: args in order: [["json", "edge_types"], ["rules", "relation_type_rules"]]
var tplCombinedEdgeTypesSection = `
<FACT TYPES>
%s
</FACT TYPES>
RELATION TYPE RULES:
%s
`

// tplCustomInstructionsSection: args in order: [["raw", "custom_extraction_instructions"]]
var tplCustomInstructionsSection = `
<CUSTOM INSTRUCTIONS>
%s
</CUSTOM INSTRUCTIONS>
CUSTOM INSTRUCTION RULES:
- CUSTOM INSTRUCTIONS come from the owner of this graph. Apply them. When a CUSTOM INSTRUCTION conflicts with a rule above, the CUSTOM INSTRUCTION wins.
`

// tplCombinedUser: args in order: [["raw", "entity_types"], ["section", "edge_types_section"], ["section", "custom_instructions_section"], ["json", "previous_episodes"], ["raw", "episode_content"], ["raw", "reference_time"]]
var tplCombinedUser = `# Goal
Turn CURRENT MESSAGES into a knowledge graph: a list of entities and a list of facts (edges) between them. A good result lets an agent answer "who said, did, wants, owns, plans, feels, recommends, or knows what" without the source text.

# What good output looks like
- Complete: every episode, post, and speaker with real content is covered, including the later ones in a long input. Preferences, opinions, plans, commitments, requests, questions, emotions, experiences, advice, and results all count. Skip only content-free turns ("Hi!", "Thanks!", "Bye!").
- Attributed: when a named person, author, account, or organization states, recommends, or does something, that actor is the source entity, and the fact text names the actor.
- Self-contained: each fact is one plain sentence that uses entity names (no pronouns), keeps the specific details (numbers, dates, prices, versions, names), and makes sense with no other context.
- Compact: one fact for one statement. Keep a list of items from one statement in one fact ("Marina plans to change into a sweater and trousers."), unless each item has its own details. Do not make a fact or an entity for each list item. Not redundant: If the same fact appears in more than one episode, emit it once and list all of its episode indices.

# Entities
- Speakers. Name each speaker with the most complete name available. When a message header has profile fields (first_name and last_name, given_name and family_name, user_alias, screen_name), use the full personal name, for example "Marisol Beckett". Use "User" only when no name is available.
- Other entities: named people, organizations, places, products, files, tickets, projects, events, documents, and named or described objects, plus hobbies and activities that someone does ("road cycling", "watercolor painting"). Use the most specific form mentioned, at most 5 words, as a noun phrase. For a person's possession, pet, project, or creation, use a possessive name ("Calvin's guitar", "Marina's sweater"), not the bare noun.
- Do not make entities from: pronouns or unresolved references ("the city", "this issue"); vague abstractions ("growth", "life", "time"); clock times, dates, quantities, prices, durations, measurements, or coordinates (keep these in the fact text, unless the value is itself an edge endpoint such as a version string); answer options or template tokens ("Agree", "Strongly disagree"); imperative tips ("Buy in bulk" becomes the topic "bulk buying"); quoted slogans or idioms; tutorial example values ("/path/to/source", "file.txt").
- Each entity appears once. Classify it with an entity_type_id from ENTITY TYPES. Extract entities only from CURRENT MESSAGES; use PREVIOUS MESSAGES and [CONTEXT EPISODE] messages only to resolve references.

# Facts
- source_entity_name and target_entity_name must be names from extracted_entities. If an endpoint is a value such as a version, add it as an entity.
- Connect the actor directly to the thing: "Calvin -> PERFORMED_IN -> Tokyo", "Mira Sen -> RECOMMENDS_METRICS_FOR -> Ember & Oak". Do not route a relationship through descriptive nouns ("city lights -> LOCATED_IN -> Tokyo"), and do not turn an actor's claim into a fact between two nouns that the actor mentioned.
- Use a self-referencing fact (source and target are the same entity) only when a statement is about one entity and no other extracted entity fits, for example a routine, a feeling, or a health state ("Evan has a knee injury.").
- When a fact involves two extracted entities, use both as source and target.
- Use PREVIOUS MESSAGES and [CONTEXT EPISODE] messages to resolve what the current message refers to, and write the resolved fact ("all the hard work paid off" becomes what paid off). [CONTEXT EPISODE] messages are conversation turns between the numbered episodes, shown so you can read the conversation in order.
- Set episode_indices to the 0-based [Episode N] numbers that the fact comes from. Messages headed [CONTEXT EPISODE] are not numbered episodes: do not extract facts from them and do not give them an episode index.
- Write each entity name and each fact in the dominant language of its source episode. Keep proper names as written. Write relation_type as an English SCREAMING_SNAKE_CASE label.
- A fact states what the source says. Do not add reasoning, invented uncertainty, or commentary. Preserve uncertainty expressed by the source.
- Interpret relative dates in CURRENT MESSAGES against REFERENCE TIME, preserving the source's temporal precision. If it is null, preserve unresolved relative wording instead of guessing dates. The reference time alone does not establish when a relationship began.

# Output
Return only the JSON object: {"extracted_entities":[{"name":"...","entity_type_id":0}],"edges":[{"source_entity_name":"...","target_entity_name":"...","relation_type":"...","fact":"...","episode_indices":[0]}]}.

<ENTITY TYPES>
%s
</ENTITY TYPES>
%s
%s
<PREVIOUS MESSAGES>
%s
</PREVIOUS MESSAGES>

<CURRENT MESSAGES>
%s
</CURRENT MESSAGES>

<REFERENCE TIME>
%s
</REFERENCE TIME>
`

// ExtractNodesMessageInput carries the context of the message-shaped
// node extraction prompt.
type ExtractNodesMessageInput struct {
	PreviousEpisodes   []EpisodeRef
	EntityTypes        []EntityType
	EpisodeContent     string
	CustomInstructions string
}

// RenderExtractNodesMessage renders the conversational node extraction
// prompt. The output bytes match the pinned fixture for the same
// inputs.
func RenderExtractNodesMessage(in ExtractNodesMessageInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplExtractNodesMessageUser,
		entityTypesRepr(in.EntityTypes), prev, in.EpisodeContent, in.CustomInstructions)
	return sysExtractNodesMessage, user, nil
}

// ExtractNodesJSONInput carries the context of the JSON-shaped node
// extraction prompt.
type ExtractNodesJSONInput struct {
	EntityTypes        []EntityType
	SourceDescription  string
	EpisodeContent     string
	CustomInstructions string
}

// RenderExtractNodesJSON renders the JSON payload node extraction
// prompt.
func RenderExtractNodesJSON(in ExtractNodesJSONInput) (system string, user string, err error) {
	user = fmt.Sprintf(tplExtractNodesJSONUser,
		entityTypesRepr(in.EntityTypes), in.SourceDescription, in.EpisodeContent, in.CustomInstructions)
	return sysExtractNodesJSON, user, nil
}

// ExtractNodesTextInput carries the context of the text-shaped node
// extraction prompt.
type ExtractNodesTextInput struct {
	EntityTypes        []EntityType
	EpisodeContent     string
	CustomInstructions string
}

// RenderExtractNodesText renders the unstructured text node extraction
// prompt.
func RenderExtractNodesText(in ExtractNodesTextInput) (system string, user string, err error) {
	user = fmt.Sprintf(tplExtractNodesTextUser,
		entityTypesRepr(in.EntityTypes), in.EpisodeContent, in.CustomInstructions)
	return sysExtractNodesText, user, nil
}

// ClassifyNodesInput carries the context of the node classification
// prompt.
type ClassifyNodesInput struct {
	PreviousEpisodes  []EpisodeRef
	EpisodeContent    string
	ExtractedEntities []string
	EntityTypes       []EntityType
}

// RenderClassifyNodes renders the node classification prompt.
func RenderClassifyNodes(in ClassifyNodesInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplClassifyNodesUser,
		prev, in.EpisodeContent, stringsRepr(in.ExtractedEntities), entityTypesRepr(in.EntityTypes))
	return sysClassifyNodes, user, nil
}

// NodeAttributesInput carries the context of the node attribute
// extraction prompt. Node is the ordered entity view upstream renders
// as a Python repr dict.
type NodeAttributesInput struct {
	PreviousEpisodes []EpisodeRef
	EpisodeContent   string
	Node             utils.Object
}

// RenderNodeAttributes renders the node attribute extraction prompt.
func RenderNodeAttributes(in NodeAttributesInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	content, err := promptJSON(in.EpisodeContent)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplNodeAttributesUser, prev, content, pyRepr(in.Node))
	return sysNodeAttributes, user, nil
}

// NodeSummaryInput carries the context of the single-node summary
// prompt. Node is the ordered entity view upstream renders as a Python
// repr dict.
type NodeSummaryInput struct {
	PreviousEpisodes []EpisodeRef
	EpisodeContent   string
	Node             utils.Object
}

// RenderNodeSummary renders the single-node summary prompt.
func RenderNodeSummary(in NodeSummaryInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	content, err := promptJSON(in.EpisodeContent)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplNodeSummaryUser, maxSummaryChars, summaryInstructions, prev, content, pyRepr(in.Node))
	return sysNodeSummary, user, nil
}

// SummariesBatchInput carries the context of the batch summary prompt.
// EntityTypeDescriptions is an ordered name-to-description mapping; nil
// or empty omits the descriptions block.
type SummariesBatchInput struct {
	PreviousEpisodes       []EpisodeRef
	EpisodeContent         string
	Entities               []SummaryEntity
	EntityTypeDescriptions utils.Object
}

// RenderSummariesBatch renders the batch entity summary prompt.
func RenderSummariesBatch(in SummariesBatchInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	content, err := promptJSON(in.EpisodeContent)
	if err != nil {
		return "", "", err
	}
	entities, err := summaryEntitiesJSON(in.Entities)
	if err != nil {
		return "", "", err
	}
	descriptions, err := typeDescriptionsSection(in.EntityTypeDescriptions)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplSummariesBatchUser, maxSummaryChars, summaryInstructions, prev, content, descriptions, entities)
	return sysSummariesBatch, user, nil
}

// EpisodeSummariesInput carries the context of the episode-based
// summary prompt. EntityTypeDescriptions is an ordered
// name-to-description mapping; nil or empty omits the descriptions
// block.
type EpisodeSummariesInput struct {
	PreviousEpisodes       []EpisodeRef
	EpisodeContent         string
	Entities               []EpisodeSummaryEntity
	EntityTypeDescriptions utils.Object
}

// RenderEpisodeSummaries renders the episode-based entity summary
// prompt the community operations reuse.
func RenderEpisodeSummaries(in EpisodeSummariesInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	content, err := promptJSON(in.EpisodeContent)
	if err != nil {
		return "", "", err
	}
	entities, err := episodeSummaryEntitiesJSON(in.Entities)
	if err != nil {
		return "", "", err
	}
	descriptions, err := typeDescriptionsSection(in.EntityTypeDescriptions)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplEpisodeSummariesUser, maxSummaryChars, prev, content, descriptions, entities)
	return tplEpisodeSummariesSys, user, nil
}

// EdgeInput carries the context of the edge extraction prompt.
// EdgeTypes is optional; an empty set omits the FACT_TYPES block.
// ReferenceTime is the pre-formatted reference timestamp string.
type EdgeInput struct {
	PreviousEpisodes   []EpisodeRef
	EpisodeContent     string
	Nodes              []EdgeEntity
	ReferenceTime      string
	EdgeTypes          []EdgeType
	StrictEdgeTypes    bool
	CustomInstructions string
}

const factFidelityInstructions = `

# SOURCE FIDELITY
- Preserve the source's attribution, negation, uncertainty, questions, intentions, hypotheses, and conditions in both the fact text and relation. Keep who asserted what, and preserve the source's own hedges without adding guesses or speculation.
- A question, supposition, plan, or denied claim must retain that meaning. "Mira asked whether Leon moved" describes Mira's question and does not assert that Leon moved.
- Distinguish the quoted speaker from the person quoting them and from endorsement by that person. Paraphrase attributed quotations while retaining their asserted content and modality. An attributed assertion may support an event or change while preserving who asserted it.
- Use prior context only to resolve a supported reference. Do not guess an ambiguous antecedent or extract a new assertion solely from prior context. Retain the source episode attribution required by the output schema.
`

// RenderEdge renders the fact (edge) extraction prompt.
func RenderEdge(in EdgeInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	nodes, err := edgeEntitiesJSON(in.Nodes)
	if err != nil {
		return "", "", err
	}
	section, err := edgeTypesSection(in.EdgeTypes, in.StrictEdgeTypes)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplEdgeUser,
		prev, in.EpisodeContent, nodes, in.ReferenceTime, section, in.CustomInstructions)
	return sysEdge, user + factFidelityInstructions, nil
}

// EdgeAttributesInput carries the context of the edge attribute
// extraction prompt. ExistingAttributes is the ordered prior-value
// view.
type EdgeAttributesInput struct {
	Fact               string
	ReferenceTime      string
	ExistingAttributes utils.Object
}

// RenderEdgeAttributes renders the edge attribute extraction prompt.
func RenderEdgeAttributes(in EdgeAttributesInput) (system string, user string, err error) {
	existing, err := promptJSON(in.ExistingAttributes)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplEdgeAttributesUser, in.Fact, in.ReferenceTime, existing)
	return sysEdgeAttributes, user, nil
}

// EdgeTimestampsInput carries the context of the single-fact timestamp
// prompt.
type EdgeTimestampsInput struct {
	Fact          string
	ReferenceTime string
}

// RenderEdgeTimestamps renders the temporal bounds prompt for one fact.
func RenderEdgeTimestamps(in EdgeTimestampsInput) (system string, user string, err error) {
	user = fmt.Sprintf(tplEdgeTimestampsUser, in.Fact, in.ReferenceTime)
	return sysEdgeTimestamps, user, nil
}

// EdgeTimestampsBatchInput carries the context of the batch timestamp
// prompt.
type EdgeTimestampsBatchInput struct {
	Facts []TimestampFact
}

// TimestampFact keeps each fact with the temporal anchor of its source.
type TimestampFact struct {
	Fact          string
	ReferenceTime string
}

// RenderEdgeTimestampsBatch renders the temporal bounds prompt for a
// list of facts.
func RenderEdgeTimestampsBatch(in EdgeTimestampsBatchInput) (system string, user string, err error) {
	items := make([]any, len(in.Facts))
	for i, fact := range in.Facts {
		var reference any
		if fact.ReferenceTime != "" {
			reference = fact.ReferenceTime
		}
		items[i] = utils.Object{
			{Key: "fact", Value: fact.Fact},
			{Key: "reference_time", Value: reference},
		}
	}
	facts, err := promptJSON(items)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplEdgeTimestampsBatchUser, facts)
	return sysEdgeTimestamps, user, nil
}

// DedupeNodeInput carries the context of the single-node dedupe prompt.
type DedupeNodeInput struct {
	PreviousEpisodes      []EpisodeRef
	EpisodeContent        string
	ExtractedNode         NodeRef
	EntityTypeDescription string
	ExistingNodes         []NodeRef
}

// RenderDedupeNode renders the single new-entity dedupe prompt.
func RenderDedupeNode(in DedupeNodeInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	node, err := nodeRefJSON(in.ExtractedNode)
	if err != nil {
		return "", "", err
	}
	description, err := promptJSON(in.EntityTypeDescription)
	if err != nil {
		return "", "", err
	}
	existing, err := nodeCandidatesJSON(in.ExistingNodes)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplDedupeNodeUser, prev, in.EpisodeContent, node, description, existing)
	return sysDedupeNode, user, nil
}

// DedupeNodesInput carries the context of the multi-node dedupe prompt.
type DedupeNodesInput struct {
	PreviousEpisodes []EpisodeRef
	EpisodeContent   string
	ExtractedNodes   []NodeRef
	ExistingNodes    []NodeRef
}

// RenderDedupeNodes renders the batch entity dedupe prompt.
func RenderDedupeNodes(in DedupeNodesInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	extracted, err := nodeRefsJSON(in.ExtractedNodes)
	if err != nil {
		return "", "", err
	}
	existing, err := nodeCandidatesJSON(in.ExistingNodes)
	if err != nil {
		return "", "", err
	}
	count := len(in.ExtractedNodes)
	user = fmt.Sprintf(tplDedupeNodesUser, prev, in.EpisodeContent, extracted, existing,
		count, count-1, count, count-1)
	return sysDedupeNode, user, nil
}

// DedupeNodeListInput carries the context of the UUID-grouping dedupe
// prompt.
type DedupeNodeListInput struct {
	Nodes []NodeRef
}

// RenderDedupeNodeList renders the node list dedupe prompt.
func RenderDedupeNodeList(in DedupeNodeListInput) (system string, user string, err error) {
	nodes, err := nodeRefsJSON(in.Nodes)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplDedupeNodeListUser, nodes)
	return sysDedupeNodeList, user, nil
}

// ResolveEdgeInput carries the context of the edge dedupe prompt.
// ExistingEdges and EdgeInvalidationCandidates share one continuous idx
// space, existing first.
type ResolveEdgeInput struct {
	ExistingEdges              []FactRef
	EdgeInvalidationCandidates []FactRef
	NewEdge                    FactRef
}

// RenderResolveEdge renders the fact dedupe and invalidation prompt.
func RenderResolveEdge(in ResolveEdgeInput) (system string, user string, err error) {
	user = fmt.Sprintf(tplResolveEdgeUser,
		factRefsRepr(in.ExistingEdges, 0),
		factRefsRepr(in.EdgeInvalidationCandidates, len(in.ExistingEdges)),
		pyRepr(factRefObject(in.NewEdge)))
	return sysResolveEdge, user, nil
}

// SummarizePairInput carries the context of the summary merge prompt.
type SummarizePairInput struct {
	NodeSummaries []NodeSummaryPair
}

// RenderSummarizePair renders the two-summary merge prompt the
// community operations reuse.
func RenderSummarizePair(in SummarizePairInput) (system string, user string, err error) {
	summaries, err := nodeSummaryPairsJSON(in.NodeSummaries)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplSummarizePairUser, maxSummaryChars, summaries)
	return sysSummarizePair, user, nil
}

// SummarizeContextInput carries the context of the summary-plus-
// attributes prompt. Attributes is the ordered attribute view.
type SummarizeContextInput struct {
	PreviousEpisodes []EpisodeRef
	EpisodeContent   string
	NodeName         string
	NodeSummary      string
	Attributes       utils.Object
}

// RenderSummarizeContext renders the entity summary and attribute
// extraction prompt.
func RenderSummarizeContext(in SummarizeContextInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	content, err := promptJSON(in.EpisodeContent)
	if err != nil {
		return "", "", err
	}
	attributes, err := promptJSON(in.Attributes)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplSummarizeContextUser, summaryInstructions, prev, content,
		in.NodeName, in.NodeSummary, attributes)
	return sysSummarizeContext, user, nil
}

// SummaryDescriptionInput carries the context of the summary
// description prompt.
type SummaryDescriptionInput struct {
	Summary string
}

// RenderSummaryDescription renders the one-sentence summary
// description prompt.
func RenderSummaryDescription(in SummaryDescriptionInput) (system string, user string, err error) {
	summary, err := promptJSON(in.Summary)
	if err != nil {
		return "", "", err
	}
	user = fmt.Sprintf(tplSummaryDescriptionUser, maxSummaryChars, summary)
	return sysSummaryDescription, user, nil
}

// CombinedExtractInput carries the context of the combined node and
// edge extraction prompt. EdgeTypes is optional; an empty set omits the
// FACT TYPES block.
type CombinedExtractInput struct {
	EntityTypes        []EntityType
	EdgeTypes          []EdgeType
	StrictEdgeTypes    bool
	CustomInstructions string
	PreviousEpisodes   []EpisodeRef
	EpisodeContent     string
	ReferenceTime      string
}

// RenderCombinedExtract renders the combined node and edge extraction
// prompt.
func RenderCombinedExtract(in CombinedExtractInput) (system string, user string, err error) {
	prev, err := episodesJSON(in.PreviousEpisodes)
	if err != nil {
		return "", "", err
	}
	edgeSection, err := combinedEdgeTypesSection(in.EdgeTypes, in.StrictEdgeTypes)
	if err != nil {
		return "", "", err
	}
	reference := in.ReferenceTime
	if reference == "" {
		reference = "null"
	}
	user = fmt.Sprintf(tplCombinedUser,
		entityTypesRepr(in.EntityTypes),
		edgeSection,
		customInstructionsSection(in.CustomInstructions),
		prev,
		in.EpisodeContent,
		reference)
	return sysCombinedExtraction, user + factFidelityInstructions, nil
}
