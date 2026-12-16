# Failure log

Things that broke or measured badly, how they were noticed, and what was done. Newest at the bottom.

## F-001 The sentence splitter splits "Item 7." from its title

- **Seen in:** chunker tests. The boundary regex treats ". " followed by a capital letter as a sentence end,
  so `Item 7. Management's Discussion` becomes `Item 7.` + `Management's Discussion`.
- **Impact:** sentence and semantic chunkers may cut a heading in half; structural chunking is unaffected
  (it matches whole heading lines).
- **Status:** known limitation, kept on purpose (adding exceptions for every abbreviation doesn't scale).
  Revisit if it shows up in retrieval misses.
