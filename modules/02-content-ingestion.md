# 02 — Content ingestion and Markdown

## Learning outcomes

- Define a repeatable ingestion contract for heterogeneous documents.
- Preserve headings, tables, links, and source identity when parsing Markdown.
- Make updates, deletions, and re-indexing traceable.

## A document record

At minimum, each record needs a stable `document_id`, a human-readable title, normalized text, source type, and a version or content hash. Useful optional metadata includes section path, publication timestamp, language, product area, access scope, and source URL. Keep metadata typed and bounded: uncontrolled metadata becomes difficult to filter and can leak sensitive values into logs or prompts.

Treat parsing as a transformation with explicit outputs. Retain the original source or a controlled pointer to it, record the parser version, and make malformed input visible. Do not silently replace undecodable text or discard tables without a count and diagnostic.

## Markdown details

Markdown headings form a navigable outline. Preserve the heading path alongside each extracted passage so a chunk can carry context such as `Operations > Incident handling > Recording`. Keep list items attached to their parent instruction where possible. Convert tables into a stable row representation that retains header names; flattening cells into an unlabelled string removes meaning. Strip navigation chrome and duplicate footers only with rules that can be tested.

Links require a deliberate policy. Store link text and destination separately, resolve relative links against the source location, and avoid fetching external targets during indexing unless the crawler is explicitly allowed to do so. Code blocks should retain language labels and should not be mixed with prose when their semantics differ.

## Incremental indexing

Use a content hash to detect unchanged inputs. When a source changes, replace all records derived from the prior version atomically, or mark the old version inactive before publishing the new one. Deletion must remove searchable passages and associated vectors, not merely hide the original file. Reprocessing the same version should be idempotent.

## Exercise

Design a parser report for a Markdown handbook containing headings, a table, two links, and a fenced code sample. Specify which elements are preserved, normalized, or excluded, and what metrics prove the transformation behaved as expected.
