# Filter fixtures

Generated file; never hand-edit. See harness README.md for regeneration.

Date parameters are keyed `{field}_{i}_{j}` with `i` the OR-group index
and `j` the AND-index within the group; every reference in the query text
uses the same full key. Upstream keys date parameters by the inner
AND-index only, so with more than one OR group the last group silently
overwrites earlier groups' dates - that collision behavior is a bug the
Go port fixes and deliberately gets NO fixture: no expected output exists
for it. Episode scope exposes bm25 only and community search has no filter
parameter at all, so no episode or community filter variants exist either.
