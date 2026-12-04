# Implementation plans

Run these in order with `superpowers:subagent-driven-development`:

1. [Shared infrastructure and Experiments 1–3](2026-11-29-shared-infra-and-exp1-3.md). This plan must be complete before the next one starts.
2. [Experiments 4–9](2026-11-29-exp4-9.md). Its "Order and parallelism" section says which tasks can run in parallel.
3. [Experiment 10](2026-12-03-exp10.md): image-to-3D shape completion at startup. It runs after Plan 2's Exp 9 and before its Exp 7, and implements its own [design](../specs/2026-12-03-exp10-shape-completion-design.md). ✅ Complete (2026-12-04).

Both plans implement the [build spec](../specs/3d_wrapping_design.md). The [experiment plan](../3d_wrapping_plan.md) defines what each experiment measures, and the [clip guide](../evaluation_clips.md) defines the data. Each plan's Global Constraints section lists the project-wide rules.
