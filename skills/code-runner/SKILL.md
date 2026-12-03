---
name: code-runner
description: Use this skill whenever you need to write, execute, or verify Python scripts or shell commands in the isolated Docker sandbox.
---

## Execution Workflow
1. Pass Python code directly to `run_python` (which runs `python3 -` via stdin), and always `print(...)` every final value explicitly—bare expressions produce no stdout.
2. Only write script files under `/workspace` when the task explicitly asks for a saved file or multi-file workflow.
3. Check the `exit_code=` line at the top of every tool response; if `exit_code` is non-zero or `ERROR: timed out` appears, fix the cause and re-run.
4. Keep stdout concise (summary stats, final answers, or small slices) so important output is not cut off by truncation.

## Sandbox Environment
- Python 3.12 is available with the standard library plus `pandas`, `numpy`, and `matplotlib`.
- Network access is disabled (`--network none`); never attempt `pip install`, `curl`, `urllib`, or external API calls.
- The root filesystem is read-only; save all scripts, intermediate files, and outputs under `/workspace` (64 MB writable tmpfs).
- Use `/tmp` only for disposable scratch files; files in `/workspace` persist across commands in the same session.
- Matplotlib uses the headless `Agg` backend; always save figures to `/workspace` instead of calling `plt.show()`.

## Guardrails
- Keep execution well within the sandbox command timeout; test on a small sample before running heavier loops.
- Avoid unbounded loops, deep recursion, or spawning subprocess storms—memory, CPU, and PID limits are strictly enforced.
- Verify that generated files exist and are non-empty before reporting them to the user.
- If a task requires an uninstalled third-party package, solve it with the available libraries or state the constraint clearly.