# StarLight IR Text Format

IR dumps are debugging and regression artifacts. They should be stable enough
for diff-based review and should live beside generated assembly and output
artifacts.

## Artifact Location

For a functional case:

```text
temp_result/functional-all/<case>/<case>.hir
temp_result/functional-all/<case>/<case>.mir
temp_result/functional-all/<case>/<case>.s
temp_result/functional-all/<case>/expected.out
temp_result/functional-all/<case>/actual.out
temp_result/functional-all/<case>/diff.txt
```

HIR and MIR dumps are currently implemented and can be generated with:

```sh
compiler testcase.sy --emit-hir -o testcase.hir
compiler testcase.sy --emit-mir -o testcase.mir
compiler testcase.sy -S -o testcase.s
compiler testcase.sy --emit-mir-asm -o testcase.s
```

## General Rules

- Use ASCII text.
- Use two spaces for indentation.
- Print source names when available.
- Use deterministic local IDs: `%0`, `%1`, `%2`.
- Use deterministic block IDs: `bb0`, `bb1`, `bb2`.
- Print types explicitly on definitions and casts.
- Print float constants as `f32:0x<8 hex bits>` to avoid decimal drift.
- Print int constants as signed decimal `i32:<value>`.
- Do not use Rust `Debug` output as the final dump format.
- Do not print addresses, pointer values, hash map order, or host-specific
  paths.

## HIR Dump Shape

Recommended HIR layout:

```text
hir module

global const PI: f32 = f32:0x40490fdb
global var arr: [i32; 4] = [i32:1, i32:2, zero, zero]

fn add(a: f32, b: f32) -> f32 {
  return (a + b): f32
}
```

Conventions:

- expression lines include final type after `:`;
- casts are explicit: `cast<i32 -> f32>(x)`;
- array initializers print flattened entries in row-major order;
- implicit zero-fill prints as `zero`;
- lvalues print as `name[index][index]`.

Representative HIR examples:

```text
let x: f32 = cast<i32 -> f32>(i32:2)
if x: f32 then structured-stmt
call putfloat(x: f32): i32
```

HIR remains structured, so `if` and `while` may print as nested statements.
Truth conversion is handled by MIR lowering, not as a HIR boolean cast.

## MIR Dump Shape

Recommended MIR layout:

```text
mir fn add(%0: f32, %1: f32) -> f32 {
  locals:
    %2: f32

  bb0:
    %2 = add.f32 copy %0, copy %1
    return copy %2
}
```

For control flow:

```text
bb0:
  %2 = lt.i32 copy %0, i32:10
  switch copy %2 -> [0: bb2, otherwise: bb1]

bb1:
  goto bb0

bb2:
  return i32:0
```

For memory:

```text
%3 = addr_of local %arr
zero_init %arr, elements=16
store.i32 place %arr[%i], copy %value
%4 = load.f32 place %matrix[%row, %col]
```

For calls:

```text
call putfarray(copy %len, addr_of %arr) -> %ret then bb3
```

Conventions:

- every instruction that creates or writes a local states the destination;
- operation names carry type suffixes where ambiguity matters, such as
  `add.i32`, `add.f32`, `cast.i32.f32`;
- branches target block labels only;
- call nodes print the callee name, typed operands, optional destination, and
  next block.

## Snapshot Policy

Use snapshot-style tests sparingly:

- one scalar integer case;
- one float conversion/call case;
- one nested array initializer case;
- one loop with break/continue;
- one many-argument call case.

The full functional suite remains the authoritative behavior test. IR snapshots
exist to catch structural regressions, not to replace runtime validation.
