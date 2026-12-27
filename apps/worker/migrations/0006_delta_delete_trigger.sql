-- 0006: a deleted new paper leaves the text index in the same statement (ADR-062).
-- FTS5 external content must be told the old text before the row goes. With two statements, a
-- clean-up that stopped between them left the index and its table disagreeing for good.
CREATE TRIGGER delta_papers_fts_delete AFTER DELETE ON delta_papers BEGIN
  INSERT INTO delta_fts (delta_fts, rowid, title, abstract, authors)
  VALUES ('delete', old.id, old.title, old.abstract, old.authors);
END;
