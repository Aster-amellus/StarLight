# StarLight 维护者手册

这份文档记录改代码时的边界。它面向已经读过 `docs/onboarding.md` 和 `docs/compiler-architecture.md` 的维护者。

## 代码布局原则

StarLight 保持一个 Cargo package：

```text
src/lib.rs
src/main.rs
src/frontend.rs
src/frontend/
src/hir/lib.rs
src/mir/lib.rs
src/mir/ssa/lib.rs
src/lir/lib.rs
src/codegen.rs
src/codegen/
```

约束：

- 不新增 workspace。
- 不新增第三方 crate。
- 不使用 `mod.rs`。
- 新模块优先放在已有边界下，例如 MIR pass 放 `src/mir/passes/`，RISC-V backend helper 放 `src/codegen/riscv/`。
- 大文件可以拆，但入口函数、公开 API 和测试语义要保持稳定。

## CLI 和库 API

必须保持：

```sh
compiler input.sy -S -o output.s
compiler input.sy -S -o output.s -O1
compiler input.sy --emit-hir -o output.hir
compiler input.sy --emit-mir -o output.mir
compiler input.sy --emit-ssa -o output.ssa
compiler input.sy --emit-lir -o output.lir
```

`src/lib.rs` 的公开函数是外部调用和测试的稳定入口。改 pipeline 内部可以，但不要无故改这些函数名、参数或默认语义。

## 添加 MIR Pass

新增 pass 的最小步骤：

1. 在 `src/mir/passes/<name>.rs` 定义 struct。
2. 实现 `MirPass`：

   ```rust
   pub struct MyPass;

   impl MirPass for MyPass {
       fn info(&self) -> PassInfo {
           PassInfo::new("my-pass")
       }

       fn run_with_context(
           &mut self,
           program: &mut MirProgram,
           ctx: &mut MirPassContext,
       ) -> Result<PreservedAnalyses, CompileError> {
           Ok(PreservedAnalyses::All)
       }
   }
   ```

3. 在 `src/mir/passes/lib.rs` 注册 `pub mod <name>;`。
4. 只在有明确收益和测试后插入 `src/mir/passes/pipeline.rs` 的
   `o1_pipeline()`。
5. 在 `tests/mir_passes.rs` 或拆分后的对应测试文件补 positive 和 negative case。
6. 在 `docs/optimization-principles.md` 或 `docs/next-design.md` 说明证明条件。

Pass 内必须维护：

- 所有 `BasicBlockId` target 有效。
- entry block 有效。
- local/place/type 一致。
- 删除或重建 block/local 后 remap ID。
- 不把可能 may-alias 的内存操作当 no-alias。

MIR pass runner 位于 `src/mir/pass_manager.rs`。`MirPass::run_with_context`
是必需入口，`run()` 只是兼容 wrapper。新增 stable pass 必须声明
`PassInfo`，并通过 `ChangeSet` 推导 analysis invalidation；没有改动时应保留
全部分析，不要用默认全量失效掩盖 pass 的真实行为。

调试命令：

```sh
compiler testcase.sy -S -O1 -o /tmp/testcase.s --verify-each
compiler testcase.sy -S -O1 -o /tmp/testcase.s --verify-mir-each
compiler testcase.sy --emit-ssa -O1 -o /tmp/testcase.ssa --verify-ssa-each
compiler testcase.sy --emit-lir -O1 -o /tmp/testcase.lir --verify-lir
compiler testcase.sy -S -O1 -o /tmp/testcase.s --dump-before simplify-cfg --dump-after simplify-cfg
compiler testcase.sy -S -O1 -o /tmp/testcase.s --print-pass-stats --time-passes
```

这些 flag 只影响验证和 stderr 诊断，不改变默认输出文件。

## 添加 LIR 或 Machine 优化

优先顺序：

1. MIR 能证明的语义优化放 MIR。
2. SSA value-level cleanup 放 SSA。
3. 虚拟寄存器和 frame object 层面的 cleanup 放 LIR。
4. 物理寄存器、真实指令、ABI、frame、Machine emission 放 Machine/RISC-V。

不要在 assembly string cleanup 中实现需要语义证明的优化。那里只适合：

- 删除自 move。
- 删除跳到下一条 label 的 jump。
- 合并显然等价的 adjacent instruction pattern。
- 不跨 label/call/ret 推断 liveness。

## 重构规则

重构必须可验证为行为不变：

- 先跑 `cargo test` 建 baseline。
- 拆模块时保留原入口函数和测试名。
- 不顺手改 pass 顺序。
- 不顺手调 cost model。
- 不把文档更新和优化语义变化混在同一个 commit。

推荐拆分顺序：

1. 测试 helper 和大测试文件。
2. assembly cleanup / emit helper。
3. Machine lowering 内部 helper。
4. SSA/MIR pass 的重复纯函数。

## 验证矩阵

普通文档：

```sh
rg -n "今天|昨天|最近|STARLIGHT_BACKEND|emit-ast-asm" README.md docs AGENTS.md
```

普通 Rust 改动：

```sh
cargo fmt --check
cargo test
```

MIR pass：

```sh
cargo test --test mir_passes <pass_name>
cargo test --test mir pass_manager_records_stats_and_verifies_each_pass
compiler testcase.sy --emit-mir -o /tmp/testcase.mir -O1
```

MIR verifier：

```sh
cargo test --test mir mir_verifier
compiler testcase.sy -S -O1 -o /tmp/testcase.s --verify-each
```

Backend：

```sh
cargo test
compiler Test_Cases/RISCV-1/crypto-1.sy -S -o /tmp/crypto-1.s -O1
compiler Test_Cases/RISCV-1/if-combine3.sy -S -o /tmp/if-combine3.s -O1
```

Docker correctness：

```sh
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/functional temp_result/docker-functional-impl
STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh functional Test_Cases/h_functional temp_result/docker-hfunctional-impl
```

Targeted performance:

```sh
BENCH_CASES="crypto-1 crypto-2 crypto-3 if-combine3 matmul2 sort_search h-2-01" \
  STARLIGHT_DOCKER_BUILD=0 scripts/docker-test.sh bench Test_Cases/RISCV-1 temp_result/docker-bench-targeted
```

## Common Failure Modes

- Treating stale `.out` as compiler failure. Benchmark runner has `BENCH_OUTPUT_ORACLE=auto` for this reason.
- Optimizing before fixing correctness. Wrong-output case must be isolated first.
- Using source variable names to decide aliasing. Use facts, not names.
- Reassociating floating point operations. Do not do this without an explicit fast-math policy.
- Assuming QEMU timing equals FPGA timing. QEMU is iteration signal; BOOM FPGA is target.
- Adding a pass without a negative test. Most unsafe optimization bugs come from overmatching.

## Documentation Discipline

Whenever code behavior changes:

- Update `docs/compiler-architecture.md` if pipeline or module responsibility changed.
- Update `docs/optimization-principles.md` if a new optimization relies on a new proof.
- Update `docs/compiler-comparison.md` if comparison scripts or external compiler interpretation changed.
- Update `docs/next-design.md` when a roadmap item lands or becomes obsolete.

Do not leave new project facts only in chat history.
