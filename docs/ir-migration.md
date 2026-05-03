# StarLight IR Migration Plan

The migration should be incremental. Each step must preserve the current
functional baseline before the next step starts.

## Step 0: Freeze the Baseline

Before adding IR implementation, record the current state:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
scripts/run-functional-all.sh
```

Acceptance:

```text
SUMMARY passed=99 failed=0 skipped=0
```

The generated artifacts remain under `temp_result/functional-all/`.

## Step 1: Add Typed HIR Design And Data Structures

Add `docs/typed-hir.md` and a directory-backed HIR module:

```text
src/hir/lib.rs
src/hir/types.rs
src/hir/symbol.rs
src/hir/tree.rs
src/hir/builder.rs
src/hir/dump.rs
```

The HIR module must be managed by `src/hir/lib.rs`; do not use `mod.rs`.
Include the type model, symbol IDs, function signatures, typed expressions,
places, statements, and normalized initializers described in
`docs/typed-hir.md`.

Do not switch code generation yet.

Acceptance:

- parser and current backend behavior are unchanged;
- new HIR structs compile and have focused unit tests for construction helpers;
- full functional suite still passes.

## Step 2: Build HIR From AST

Add a HIR builder that consumes `frontend::ast::Program`.

The builder must:

- collect function signatures before lowering bodies;
- install runtime library signatures;
- resolve names with lexical scopes;
- evaluate const scalars and array dimensions;
- normalize aggregate initializers;
- attach final types to every expression;
- insert explicit casts for int/float conversions.

The public assembly compile path still uses the current backend. Add only
library-level HIR APIs in this step:

```rust
build_typed_hir(source)
compile_to_hir_dump(source)
```

Acceptance:

- add unit tests for `04_arr_defn3`, `95_float`, and shadowing from
  `54_hidden_var`;
- HIR construction succeeds for all functional cases;
- full functional suite still passes through the old backend.

## Step 3: Add HIR Dump

Add stable HIR text output under `src/hir/dump.rs`.

The dump must:

- be deterministic across runs;
- use stable function/global names from the source;
- print explicit casts;
- print normalized initializer entries;
- avoid memory addresses, hash map iteration order, or debug formatting.

Add a CLI flag only after the dump format is stable:

```sh
compiler testcase.sy --emit-hir -o testcase.hir
```

Until the CLI flag exists, tests can call the library-level dump function.

Acceptance:

- selected HIR snapshot tests cover arrays, float casts, calls, and loops;
- full functional suite still passes.

## Step 4: Add CFG MIR Data Structures

Add `src/mir.rs` with function bodies, locals, places, operands, rvalues,
statements, basic blocks, and terminators.

Do not lower from HIR yet.

Acceptance:

- MIR structs compile;
- unit tests can build a minimal `main -> return 0` MIR body;
- full functional suite still passes.

## Step 5: Lower HIR To MIR

Implement HIR-to-MIR lowering.

Required behavior:

- create locals for params, variables, and temporaries;
- lower expression trees into flat operands and rvalues;
- lower assignments into place writes;
- lower `if`, `while`, `break`, `continue`, `&&`, and `||` into block edges;
- lower calls into `Terminator::Call`;
- lower returns into writes to the return place plus `Return`;
- lower normalized local array initialization into `ZeroInit` plus explicit
  stores.

Acceptance:

- MIR construction succeeds for all functional cases;
- add tests for `69_expr_eval`, `87_many_params`, and `99_matrix_tran`;
- full functional suite still passes through the old backend.

## Step 6: Add MIR Dump

Extend `ir_dump.rs` with stable MIR text output.

Add a CLI flag after the format is stable:

```sh
compiler testcase.sy --emit-mir -o testcase.mir
```

Acceptance:

- each function dump lists locals, block labels, statements, and terminators;
- selected MIR snapshots are stable;
- full functional suite still passes.

## Step 7: Lower MIR To RISC-V

Refactor `src/codegen/riscv.rs` so the backend consumes MIR.

Keep the old AST backend available internally until the MIR backend passes the
full suite. The final public path should become:

```text
parse -> HIR -> MIR -> RISC-V
```

Acceptance:

- generated assembly links with the contest GCC 13.3 RV64GC sysroot;
- `scripts/run-functional-all.sh` reports `passed=99 failed=0 skipped=0`;
- remove or quarantine the old direct AST backend only after the MIR backend is
  the default and fully passing.

## Step 8: Only Then Add Optimization Passes

After MIR codegen is correct, add simple MIR passes in small increments:

- simplify empty blocks and redundant gotos;
- constant fold MIR rvalues;
- remove unreachable blocks;
- remove dead temporaries.

Do not add SSA, register allocation, MemorySSA, or larger optimizations before
the MIR backend is correct.
