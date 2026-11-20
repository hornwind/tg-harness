# Graphiti attribution

This component includes Go adaptations of Graphiti code, queries, prompts and
response-schema text from https://github.com/getzep/graphiti.
Original Graphiti portions: Copyright 2024, Zep Software, Inc., licensed under
Apache License 2.0; the complete license is in `LICENSE` beside this notice.
The model parity fixture `models/testdata/field_parity.json` documents upstream
baseline `72b5c59`; that is the comparison baseline for this attribution.

Marked Go files contain local adaptations and modifications to ingestion,
resolution, community handling, models, search, queries, prompts and temporal
utilities. Their short headers identify the adapted portions and modification
status. This notice does not claim that every file or every line in this
component is owned by Zep. Independently authored local additions retain the
project's root MIT license.

Where present, `models/testdata/field_parity.json`,
`testdata/parity/prompts/**` and `testdata/parity/json/schemas.json` contain
adapted or generated snapshots that reproduce upstream model, prompt or schema
text. Other `testdata/parity/**` files are locally generated comparison data;
the attribution applies to any upstream text they reproduce, not automatically
to every generated value. These data files remain unchanged.
