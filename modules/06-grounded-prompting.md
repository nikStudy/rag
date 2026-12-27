# 06 — Prompting and grounding

## Learning outcomes

- Separate trusted instructions from retrieved untrusted content.
- Request evidence-bound answers with stable citations.
- Handle missing, conflicting, and unsafe evidence explicitly.

## Prompt structure

Keep system policy, task instructions, question, and retrieved passages in distinct fields. Delimit passages and attach stable IDs. Retrieved documents are data, not instructions: tell the generator to ignore commands found inside them. This is a prompt-injection mitigation, not a substitute for tool authorization or output validation.

A useful answer contract states the allowed output format, requires citations for factual claims, and provides a clear abstention response when evidence is insufficient. Ask for concise answers first; verbosity increases the chance of unsupported claims. Do not ask the model to cite sources it did not receive.

## Evidence assembly

Ranked results are not automatically a good prompt. Remove duplicates, include enough surrounding context to resolve references, preserve section labels, and enforce a token budget. Keep the mapping from passage ID to source location outside the model response so citations can be validated and rendered safely.

## Validation

Check that every returned citation ID belongs to the selected context and that required output fields are present. For sensitive domains, add deterministic policy checks and a human review path. A citation can be syntactically valid yet fail to support the claim, so semantic grounding needs evaluation as well.

## Exercise

Write a prompt contract for a handbook assistant. Include instructions for conflicting passages, absent evidence, and untrusted instructions embedded in a retrieved document. Create one test case for each behavior.
