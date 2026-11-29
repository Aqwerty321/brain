-- Section summaries join the docs index at weight C, not A (the title's weight). At A they crowded the right section out
-- of the graphkv recall set once the nightly job had summarised it (MRR 0.811 -> 0.671); at C no recall set loses
-- anything and the docs eval keeps about half of the summaries' gain (EVAL.md "Doc summaries: weight C"). Rebuild
-- every summarised section's index the way docs.store builds it: title A, text B, summary C.
UPDATE docs.nodes n
SET tsv = setweight(to_tsvector('english', d.title || ' ' || n.title), 'A')
       || setweight(to_tsvector('english', left(n.text, 20000)), 'B')
       || setweight(to_tsvector('english', n.summary), 'C')
FROM docs.documents d
WHERE d.id = n.doc_id AND n.summary IS NOT NULL;
