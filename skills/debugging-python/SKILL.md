---
name: debugging-python
description: Use this skill when diagnosing failing Python scripts, tracebacks, runtime exceptions, or unexpected outputs.
---

## Triage the Failure
1. Read the traceback bottom-up: start with the exception type and message, then locate the lowest frame inside user code.
2. Classify the failure—syntax/import error, type/value/key error, logic bug, or timeout—before modifying any code.
3. Build a minimal reproduction script under `/workspace` (for example `/workspace/repro.py`) using the smallest input that triggers the bug.
4. Run the reproduction first and confirm it reproduces the same error and non-zero `exit_code`.

## Isolate and Fix
- Inspect suspect variables, types, lengths, or shapes using targeted `print(f"{var=}, {type(var)=}")` calls.
- Form one specific hypothesis for the failure; avoid speculative multi-part rewrites that hide what actually broke.
- Change one thing at a time so each run clearly proves or disproves your hypothesis.
- Check common Python pitfalls: off-by-one slices, `None` propagation, mutable defaults, shadowed names, and key or column typos.
- Keep diagnostic output compact so the traceback and inspected values are not truncated.

## Verify and Explain
- Re-run the reproduction script and the original failing command after the fix, confirming `exit_code=0` and the expected output.
- Test at least one edge case (empty input, zero, `None`, or a single item) to catch regressions.
- Clean up temporary debug print statements once the fix is verified.
- Explain the root cause in one clear sentence, then briefly note the change made and how you verified it.