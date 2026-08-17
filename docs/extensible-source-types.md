# Extensible source types

This document defines the staged boundary for adding source-language types to
StarLight. It is an implementation contract: accepting a spelling is not the
same as supporting a type. A type family is supported only when parsing,
semantic resolution, layout, ABI classification, IR verification, and either
legal lowering or a precise rejection are all present.

## Pipeline and trust boundaries

The source-type path is:

```text
source tokens
  -> statically selected syntax family
  -> parsed declaration/type syntax
  -> canonical HIR TypeId
  -> target DataLayout and ABI classification
  -> scalar/vector legalization
  -> MIR/LIR/machine lowering
```

External type descriptors cross a separate trust boundary:

```text
JSON -> DraftTypeSpec -> validation + normalization -> ExecutableTypeSpec
```

Only `ExecutableTypeSpec` may influence parsing or semantic resolution. Draft
descriptors are never compiler inputs after validation. Syntax families are a
closed, statically dispatched set; JSON may configure a supported family but
cannot install parser code or an arbitrary grammar.

## Configuration gates

Language profile, existing CommonC features, and extensible type features are
independent gates. Enabling one never implicitly enables another. Configured
aliases, scalar integers, scalar floating types, and the explicit RVV intrinsic
subset have separate gates. Later scalar formats and vector families are added
only with their complete semantic path.

The default configuration remains SysY2022 with no CommonC or extensible type
features. A non-empty type descriptor under that default must fail before
parsing. Unknown schema versions, fields, type families, aliases, layouts, ABI
rules, and target capabilities also fail closed.

## Type Spec schema version 1

Version 1 configures aliases to already supported builtin types. The supported
targets are `void`, `int`, `float`, and `double`; a `double` alias requires both
the `aliases` and `scalar-floats` gates. The schema does not define arbitrary
integer widths, floating formats, layouts, ABI rules, or vectors.

```json
{
  "schema_version": 1,
  "aliases": [
    {
      "name": "word_t",
      "target": "int",
      "binding": "contextual"
    },
    {
      "name": "reserved_float_t",
      "target": "float",
      "binding": "reserved"
    },
    {
      "name": "real64_t",
      "target": "double",
      "binding": "contextual"
    }
  ]
}
```

A contextual alias behaves like a predeclared transparent C typedef and may be
shadowed in an inner ordinary-identifier scope. A reserved alias behaves like a
profile keyword and may not be redeclared or shadowed. In both cases the HIR
canonical identity is the target builtin type; source spelling remains
available at the parsed-type boundary for diagnostics.

Descriptors are normalized before hashing. Alias order does not affect the
hash, while name, target, binding, or schema changes do. Duplicate aliases,
missing fields, non-identifiers, C keywords, excessive descriptor size, and
unknown JSON fields are validation errors.

## Semantic ownership

- The lexer owns only stable language keywords. Configured type words remain
  identifiers and are classified in declaration/type context.
- The parser owns syntax-family selection and ordinary/tag namespace behavior.
- HIR `TypeContext` owns canonical target-neutral type identity.
- `DataLayout` owns size, alignment, field layout, and ABI-relevant width. The
  parser never infers these from spelling.
- MIR and LIR keep their existing lowered type contracts until a new canonical
  type has a complete lowering. No unknown type is represented as `i32` as a
  fallback.
- Explicit vectors and automatic vectorization share canonical element/shape
  types and target capability queries, but retain distinct failure policy:
  unsupported explicit ABI-visible types are errors; an unprofitable or
  unsupported automatic-vectorization plan falls back to scalar code.

## Milestone gates

1. T1: strict Type Spec validation and builtin aliases end to end.
2. T2: integer/float formats, qualifiers, conversions, and constants.
3. T3: target DataLayout, records/enums, address spaces, and ABI fingerprints.
4. T4: fixed/scalable vectors, predicates, intrinsics, and the shared legalizer.
5. T5: grammar-aware generation, parser and Type Spec fuzzing, GCC/Clang
   differential tests, Csmith/YARPGen campaigns, and reducer integration.

Each milestone keeps all earlier defaults and regressions green. A gate is not
enabled publicly until its positive execution cases and unsupported-target
negative cases both pass.

## Executable T2 scalar subset

The CommonC scalar implementation targets RV64GC with the LP64D ABI:

- `scalar-integers` enables the C signed/unsigned `char`, `short`, `int`,
  `long`, and `long long` families plus `_Bool`;
- `scalar-floats` enables `double` as IEEE-754 binary64 with size/alignment 8/8;
- unsuffixed CommonC floating constants are binary64, while `f`/`F` suffixes
  select binary32; hexadecimal constants are rounded directly to the selected
  format without an intermediate narrowing conversion;
- the usual arithmetic conversions prefer binary64 over binary32 and integers;
- scalar globals, locals, arrays, pointers, function arguments and returns,
  integer/float conversions, RV64D loads/stores/arithmetic/comparisons, and
  8-byte register spills are executable at O0 and O1;
- LP64D floating argument registers, integer-register fallback, stack fallback,
  and `fa0` returns follow the same ABI plan used for cross-compiler calls.

`long double` and `l`/`L` constants fail with a target-specific diagnostic.
LP64D defines `long double` as a distinct 16-byte binary128 type, so treating it
as binary64 would be an ABI and value-semantics bug.

## Executable T4 subset

The public T4 slice intentionally fixes only the source surface, not the runtime
vector width:

- source spelling: `vint8m1_t`, `vint16m1_t`, `vint32m1_t`, `vint64m1_t`, the
  corresponding `vbool8_t` through `vbool64_t` predicates, and their typed
  `__riscv_*` intrinsics;
- canonical identity: scalable `<vscale x 16 x i8>`, `<vscale x 8 x i16>`,
  `<vscale x 4 x i32>`, and `<vscale x 2 x i64>`, with matching scalable
  predicates;
- target contract: RVV 1.0, SEW 8, 16, 32, or 64, LMUL 1, explicit active VL;
- operations: set-VL, unit-stride load/store, broadcast, add/subtract/multiply,
  bitwise AND/OR/XOR, equality comparison, and masked store;
- execution: the same O0 or O1 output must run with any target VLEN admitted by
  the selected executable target;
- failure policy: unsupported explicit operations are compile errors and never
  use automatic-vectorization scalar fallback.

HIR owns the target-independent vector element and scalable shape. Intrinsic
names are resolved into typed HIR nodes, lowered through MIR/SSA/LIR as
side-effecting intrinsic calls, checked by the same RVV capability adapter used
by automatic vectorization, and selected into Machine RVV instructions. This
keeps a later syntax change local to parsing and HIR construction: the backend
continues to consume the canonical type and intrinsic identity.

Scalable vectors and predicates are sizeless objects. The current subset
therefore permits them only as initialized, promotable local SSA values. Static
storage, arrays, record members, taking their address, function ABI
parameters/returns, and spilling are rejected before emission. A comparison
result remains in the predicate register class and may be consumed by a masked
store; it is not implicitly convertible to an integer or vector value.
