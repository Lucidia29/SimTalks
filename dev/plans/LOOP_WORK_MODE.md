# Default loop work mode

This is the current default loop convention for SimTalks development.
Historical loop charters under `archive/loop*/` are retained as line-specific
records; this file is the active reusable workflow.

## Roles

- Worker: the current implementation agent.
- Verifier: Antigravity with Gemini 3.1 Pro by default.
- Fallback verifier: Codex or local adversarial review when Antigravity cannot
  be used for permission, privacy, login, or tooling reasons.
- Rui: final decision maker for irreversible actions, external disclosure,
  merge/push, paid compute, and scope changes.

## Standard loop

1. Write the stage contract: scope, non-goals, API surface, V&V criteria, and
   review questions.
2. Implement the smallest executable slice that can satisfy the contract.
3. Add local gates before claiming capability: focused tests first, then the
   relevant regression slice.
4. Ask Antigravity/Gemini 3.1 Pro for adversarial review of the stage.
5. Fix findings and rerun gates.
6. Record the result in `dev/review/` or the line-specific ledger.

Gate output is the primary truth. Model review can catch blind spots, but it
does not replace executable V&V.

## Antigravity/Gemini verifier

PowerShell entry:

```powershell
agy
```

Inside Antigravity, choose the verifier model with:

```text
/model
```

Select:

```text
gemini 3.1 pro
```

For non-interactive review, the CLI also supports:

```powershell
agy --model "gemini 3.1 pro" --print "<review prompt>" --print-timeout 5m
```

Recommended review prompt shape:

```text
You are an independent adversarial reviewer. Read only the listed files and do
not edit. Output Findings ordered by severity, Open questions, and Verdict.
Focus on numerical correctness, boundary conditions, test sufficiency, and
whether the claimed capability is actually supported by gates.
```

## Disclosure rule

Sending source code or proprietary project context to an external model through
`agy` requires Rui's explicit approval for that review. If approval is absent or
the runtime blocks external disclosure, record the blocked review honestly and
fall back to local gates plus a local/Codex review.

Do not fabricate a Gemini verdict. A blocked review is a valid loop outcome, but
it must be recorded as blocked rather than passed.

## Review record

Each stage review should record:

- command or interaction path used;
- model selected;
- files reviewed;
- findings and fixes;
- gates run after fixes;
- any blocked or skipped review reason.
