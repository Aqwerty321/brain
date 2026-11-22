-- Superseded memories are kept and labelled (not deleted): history stays answerable, ranking demotes them.
ALTER TABLE brain.memory_docs ADD COLUMN IF NOT EXISTS superseded_by text;
