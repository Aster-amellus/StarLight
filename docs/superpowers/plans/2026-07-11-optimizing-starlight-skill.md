# Optimizing StarLight Skill Implementation Plan

> **For agentic workers:** Implement this plan task by task. Do not stage or commit unless the user explicitly asks.

**Goal:** Add a repository-local, model-independent Agent Skill that drives evidence-based StarLight performance work from hotspot diagnosis through a minimal production patch and staged validation.

**Architecture:** Keep `SKILL.md` as a concise routing and gate document. Put stable project facts, the external ASM cost model, optimization-shape guidance, validation commands, and report templates in one-level reference files; keep reusable pressure scenarios in machine-readable JSON.

**Tech Stack:** Markdown, JSON, the existing Rust 1.85 compiler, current StarLight diagnostics and benchmark tooling, and the Agent Skills `SKILL.md` convention.

## Global Constraints

- The Skill must be independent of Claude, Codex, or any specific model/provider.
- The compiler owns static analyses, legality proofs, and small pass-local profitability guards.
- The external cost model estimates final ASM/runtime effects and ranks or calibrates optimization candidates; it never proves legality.
- Do not introduce a compiler-wide `cost_model.rs`, benchmark-name trigger, alternate backend, new crate, or new workspace member.
- Iteration uses frozen micro/representative samples; full functional and performance suites are escalation gates, not edit-loop commands.
- Existing repository scripts may be referenced only after their current CLI is verified; this task adds no measurement script.
- No staging or commits are authorized.

---

### Task 1: Create the Skill entry and project map

**Files:**

- Create: `.agents/skills/optimizing-starlight/SKILL.md`
- Create: `.agents/skills/optimizing-starlight/references/project-map.md`

**Interfaces:**

- Consumes: `AGENTS.md`, `docs/compiler-architecture.md`, `docs/optimization-pipeline.md`, and the current source tree.
- Produces: discoverable metadata, mandatory workflow gates, and direct links to every supporting reference.

- [ ] Initialize the skill name with the standard initializer outside the worktree, then create repository files with `apply_patch`.
- [ ] Write frontmatter containing only `name` and `description`; make the description name both the activity and trigger conditions.
- [ ] Encode the sequence: inspect → admit → localize → design → test first → patch → targeted validation → escalation → report.
- [ ] State hard stops for missing hotspot evidence, below-noise upper bounds, incomplete legality, benchmark-name matching, or unrelated dirty changes.
- [ ] Map each compiler layer to its implementation, tests, diagnostics, and optimization responsibilities.
- [ ] Verify the entry file links directly to all references and remains below 500 lines.

### Task 2: Define the cost boundary and optimization catalog

**Files:**

- Create: `.agents/skills/optimizing-starlight/references/external-cost-model.md`
- Create: `.agents/skills/optimizing-starlight/references/optimization-catalog.md`

**Interfaces:**

- Consumes: final RV64GC assembly, benchmark summaries, pass statistics, IR facts, BOOM-target constraints, and current pass inventory.
- Produces: candidate benefit estimates, shape classification, required analyses, legality gates, observable assembly signals, and abort rules.

- [ ] Define the external estimate as saved dynamic work minus setup, code-size, register-pressure, and dependency costs; avoid invented fixed cycle weights.
- [ ] Separate external ranking/calibration from pass-local guards and from semantic legality.
- [ ] Define a feature vector covering calls, branches, loads, stores, frame references, address materialization, mul/div/rem, moves, code size, and dependency height.
- [ ] Require calibration against repeated target-runner measurements and treat QEMU as an iteration signal only.
- [ ] Cover current-pass strictification and advanced candidates for scalar/SSA, memory, loops, IPO, LIR, register allocation, scheduling, branch layout, and peepholes.
- [ ] For every shape, list general IR recognition, prerequisite analyses, likely pass location, expected ASM/runtime effect, and rejection conditions.

### Task 3: Define bounded validation and reporting

**Files:**

- Create: `.agents/skills/optimizing-starlight/references/validation-ladder.md`
- Create: `.agents/skills/optimizing-starlight/references/report-templates.md`

**Interfaces:**

- Consumes: one admitted optimization hypothesis and its frozen representative cases.
- Produces: focused test commands, escalation rules, an Optimization Admission Report, and a final evidence report.

- [ ] Define a validation ladder from one exact unit test through IR/ASM inspection and a small benchmark subset to final full-suite gates.
- [ ] Require before/after artifacts from the same source revision, flags, runner, warmup, and repetition settings.
- [ ] Require one positive example, one legality-negative example, and one pressure/edge example before broad testing.
- [ ] Document `--verify-each`, layer-specific verifiers, pass stats, pass timing, dumps, and `STARLIGHT_MIR_MAX_PASSES` as diagnostic tools.
- [ ] Make expansion conditional on a visible mechanism signal and a result above measured noise.
- [ ] Provide exact admission, patch, benchmark, and final handoff templates.

### Task 4: Add evaluations and verify the package

**Files:**

- Create: `.agents/skills/optimizing-starlight/evaluations/scenarios.json`

**Interfaces:**

- Consumes: the completed Skill package.
- Produces: reusable behavioral checks for discovery, cost-model boundaries, shape-driven optimization, strictification, and bounded testing.

- [ ] Add at least three scenarios with `query`, `expected_behavior`, and `forbidden_behavior` fields.
- [ ] Include pressure to embed a global cost model, land several passes at once, match benchmark names, and run full suites every iteration.
- [ ] Include a strictification scenario where an existing pass misses a candidate and must be diagnosed before adding a new pass.
- [ ] Include a shape scenario that must translate testcase families into general IR properties rather than source-name conditions.
- [ ] Parse the JSON with the standard library.
- [ ] Run the Skill structural validator.
- [ ] Check line counts, all local links, provider-specific words, placeholders, and accidental scripts.
- [ ] Review `git diff --check`, `git diff --stat`, and final `git status --short --branch`.

## Self-Review

- **Requirement coverage:** The plan covers model independence, external ASM cost modeling, current-pass strictification, advanced optimizations, shape-driven generality, bounded sample testing, measurable benefit, and stop conditions.
- **No placeholders:** Every deliverable, input, gate, and validation action has an exact path or concrete criterion.
- **Risk:** The main risk is duplicating changing project facts. The Skill therefore points to architecture sources of truth and labels current-pass inventory as something to verify before acting.
