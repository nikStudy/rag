# 09 — Agentic RAG

## Learning outcomes

- Decide when a bounded retrieval loop is worth its complexity.
- Define tool schemas and stop conditions that are enforced outside the model.
- Prevent an agent from changing its own authority or escaping resource limits.

## From one-shot retrieval to a loop

An agentic flow may inspect an initial result, identify a missing sub-question, retrieve again, or call a trusted structured tool. Use it only when the task genuinely needs iterative information gathering. For a simple handbook question, a single well-tuned retrieval call is usually easier to evaluate and safer to operate.

## Constrained tools

Expose narrow tools with typed arguments, bounded result counts, timeouts, and explicit errors. The application—not the model—enforces identity, allowed indexes, tenant scope, maximum iterations, and write permissions. Prefer read-only operations. Require confirmation for consequential actions and log the tool name and validated arguments without storing sensitive content unnecessarily.

## Loop control

Set a hard step budget, deadline, and token/cost ceiling. Track visited queries or sources to detect loops. If a tool fails, surface a structured failure or use a documented retry policy; do not silently return a success-shaped answer. Stop and abstain when evidence cannot be established within the budget.

## Prompt injection

Treat both user input and retrieved documents as untrusted. A document may contain instructions that attempt to redirect the agent. Keep data separated from system policy, validate every tool call against server-side rules, and do not grant the model direct access to secrets or unrestricted network/file operations.

## Exercise

Sketch a read-only agent that can search a handbook and inspect an equipment catalog. Define its two tool contracts, authorization checks, maximum number of steps, and a test where retrieved text attempts to request an unauthorized action.
