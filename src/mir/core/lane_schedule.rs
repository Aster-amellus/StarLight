use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::core::expr::{
    assign_i32_binary, assign_local, const_i32, copied_local, copy_local, operand_const_i32,
};
use crate::mir::core::liveness::LoopTransformAssessment;
use crate::mir::core::loop_shape::{
    GroupedInnerSchedule, JammedLoopControl, LaneFactor, LaneLocals,
};
use crate::mir::core::remap::{remap_operand, remap_statement};
use crate::mir::core::visit::{
    place_value_uses_local, statement_def_place, visit_statement_operands_mut,
    visit_statement_place_roots_mut,
};
use crate::mir::{
    BasicBlock, LocalId, MirBinaryOp, MirFunction, MirType, Operand, Place, Rvalue, Statement,
};

/// Exact acyclic region executed once for each grouped outer-loop lane.
pub(crate) enum GroupedLaneBody {
    Reduction {
        lhs: Operand,
        rhs: Operand,
        product_schedule: ReductionProductSchedule,
    },
    Conditional {
        predicate: Vec<Statement>,
        condition: LocalId,
        lhs: Operand,
        rhs: Operand,
        base_limit: i32,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReductionProductSchedule {
    Sequential,
    Interleaved,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum InnerReplayFactor {
    One,
    Two,
    Four,
}

impl InnerReplayFactor {
    pub(crate) const fn iterations(self) -> i32 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Four => 4,
        }
    }
}

/// Clones one SCEV-proven `iv += 1` update while changing its step.
///
/// The complete update chain is retained so a temporary arithmetic result and
/// its eventual induction writeback keep their original order.
pub(crate) fn scale_unit_induction_update(
    statements: &[Statement],
    update_temp: LocalId,
    induction: LocalId,
    step: i32,
) -> Option<Vec<Statement>> {
    if step <= 1 {
        return None;
    }
    let mut scaled = statements.to_vec();
    let mut rewrites = 0usize;
    for statement in &mut scaled {
        let Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::Binary { op, lhs, rhs, ty },
        } = statement
        else {
            continue;
        };
        if *destination != update_temp || *ty != ScalarType::I32 {
            continue;
        }
        match *op {
            MirBinaryOp::Add
                if copied_local(lhs) == Some(induction) && operand_const_i32(rhs) == Some(1) =>
            {
                *rhs = const_i32(step);
                rewrites += 1;
            }
            MirBinaryOp::Add
                if copied_local(rhs) == Some(induction) && operand_const_i32(lhs) == Some(1) =>
            {
                *lhs = const_i32(step);
                rewrites += 1;
            }
            MirBinaryOp::Sub
                if copied_local(lhs) == Some(induction) && operand_const_i32(rhs) == Some(-1) =>
            {
                *rhs = const_i32(-step);
                rewrites += 1;
            }
            _ => {}
        }
    }
    (rewrites == 1).then_some(scaled)
}

/// Adjacent-lane CFG rewrite after the consumer has proved domain and dependence legality.
///
/// The original scalar loop remains the zero-trip and remainder path. One
/// carried scalar and one output cover the current reduction consumers without
/// exposing unused schedule-tree machinery.
pub(crate) struct LanePlan {
    pub(crate) factor: LaneFactor,
    pub(crate) budget: LoopTransformAssessment,
    pub(crate) control: JammedLoopControl,
    pub(crate) carried: LocalId,
    pub(crate) body: GroupedLaneBody,
    pub(crate) inner_update: Vec<Statement>,
    pub(crate) output: Statement,
    pub(crate) promotions: Vec<Operand>,
}

/// Replays one proven scalar memory update across adjacent outer-loop lanes.
///
/// The consumer proves affine legality and supplies the two semantic memory
/// inputs. This rewriter owns lane-local remapping, shared-input promotion,
/// overflow-safe lane guards, and the scalar remainder edge.
pub(crate) struct LaneReplayPlan {
    pub(crate) factor: LaneFactor,
    pub(crate) budget: LoopTransformAssessment,
    pub(crate) control: JammedLoopControl,
    pub(crate) common_seed: Place,
    pub(crate) common_operand: Operand,
    pub(crate) lane_operand: Operand,
    pub(crate) output_seed: Place,
    pub(crate) output_address: LocalId,
    pub(crate) output_stride: i32,
    pub(crate) private_locals: Vec<LocalId>,
    pub(crate) body: Vec<Statement>,
    pub(crate) inner_update: Vec<Statement>,
    pub(crate) inner_replay: InnerReplayFactor,
    pub(crate) value_type: ScalarType,
    pub(crate) predicate: Option<LaneReplayPredicate>,
}

/// Total outer-lane predicate guarding one pointwise inner loop.
pub(crate) struct LaneReplayPredicate {
    pub(crate) statements: Vec<Statement>,
    pub(crate) condition: LocalId,
    pub(crate) active_on_true: bool,
}

impl LanePlan {
    pub(crate) fn interleaves_latency_chains(&self) -> bool {
        matches!(
            self.body,
            GroupedLaneBody::Reduction {
                product_schedule: ReductionProductSchedule::Interleaved,
                ..
            }
        )
    }

    pub(crate) fn apply(self, function: &mut MirFunction) -> Result<(), CompileError> {
        let indices = LaneLocals::with_first(
            function,
            self.control.outer_induction,
            MirType::I32,
            self.factor,
        );
        let carried = LaneLocals::with_first(function, self.carried, MirType::I32, self.factor);
        let promoted = self
            .promotions
            .iter()
            .map(|_| function.push_temp(MirType::I32))
            .collect::<Vec<_>>();
        match &self.body {
            GroupedLaneBody::Reduction {
                lhs,
                rhs,
                product_schedule,
            } => self.emit_linear(
                function,
                indices,
                carried,
                &promoted,
                lhs,
                rhs,
                *product_schedule,
            ),
            GroupedLaneBody::Conditional {
                predicate,
                condition,
                lhs,
                rhs,
                base_limit,
            } => {
                let product = function.push_temp(MirType::I32);
                self.emit_conditional(
                    function,
                    indices,
                    carried,
                    &promoted,
                    predicate,
                    *condition,
                    product,
                    lhs,
                    rhs,
                    *base_limit,
                )
            }
        }
    }

    fn emit_linear(
        &self,
        function: &mut MirFunction,
        indices: LaneLocals,
        carried: LaneLocals,
        promoted: &[LocalId],
        lhs: &Operand,
        rhs: &Operand,
        product_schedule: ReductionProductSchedule,
    ) -> Result<(), CompileError> {
        let [header, preheader, inner_header, body, latch] = function
            .next_block_ids()
            .ok_or_else(|| CompileError::new("too many MIR blocks for grouped lane loop"))?;
        let mut statements = self.promotion_statements(promoted);
        let first_product = function.push_temp(MirType::I32);
        let products = match product_schedule {
            ReductionProductSchedule::Sequential => {
                vec![first_product; self.factor.width()]
            }
            ReductionProductSchedule::Interleaved => {
                LaneLocals::with_first(function, first_product, MirType::I32, self.factor)
                    .locals()
                    .to_vec()
            }
        };
        match product_schedule {
            ReductionProductSchedule::Sequential => {
                for (lane, product) in products.iter().copied().enumerate() {
                    let reduction = self.reduction_body(product, lhs, rhs);
                    statements
                        .extend(self.remap_lane(&reduction, &indices, &carried, promoted, lane));
                }
            }
            ReductionProductSchedule::Interleaved => {
                // PERF: All lane products are independent after the affine
                // dependence proof. Keeping their results lane-private lets
                // Machine scheduling overlap multiply latency before the
                // per-lane accumulator chains consume them.
                for (lane, product) in products.iter().copied().enumerate() {
                    let product = [self.reduction_product(product, lhs, rhs)];
                    statements
                        .extend(self.remap_lane(&product, &indices, &carried, promoted, lane));
                }
                for (lane, product) in products.iter().copied().enumerate() {
                    let accumulate = [self.reduction_accumulate(product)];
                    statements.extend(self.remap_lane(
                        &accumulate,
                        &indices,
                        &carried,
                        promoted,
                        lane,
                    ));
                }
            }
        }
        statements.extend(self.inner_update.clone());
        let mut guard = indices.materialize_from_first();
        guard.push(assign_i32_binary(
            self.control.outer_condition,
            MirBinaryOp::Lt,
            copy_local(indices.locals()[self.factor.width() - 1]),
            self.control.bound.clone(),
        ));
        function.blocks.push(BasicBlock::switch_bool(
            guard,
            copy_local(self.control.outer_condition),
            self.control.outer_header,
            preheader,
        ));
        let mut outputs = self.grouped_outputs(&indices, &carried);
        outputs.extend(self.control.outer_step(self.factor.step()));
        (self.control.append_grouped_inner_loop(
            function,
            header,
            &[preheader, inner_header, body, latch],
            self.grouped_initializers(&indices, &carried, false),
            GroupedInnerSchedule::Scalar(statements),
            outputs,
        ) && self.control.redirect_preheader(function, header))
        .then_some(())
        .ok_or_else(|| CompileError::new("grouped lane preheader changed before rewrite"))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_conditional(
        &self,
        function: &mut MirFunction,
        indices: LaneLocals,
        carried: LaneLocals,
        promoted: &[LocalId],
        predicate: &[Statement],
        condition: LocalId,
        product: LocalId,
        lhs: &Operand,
        rhs: &Operand,
        base_limit: i32,
    ) -> Result<(), CompileError> {
        let output_indices = LaneLocals::with_first(
            function,
            self.control.outer_induction,
            MirType::I32,
            self.factor,
        );
        let block_count = self
            .factor
            .width()
            .checked_mul(2)
            .and_then(|count| count.checked_add(4))
            .ok_or_else(|| CompileError::new("too many MIR blocks for lane plan"))?;
        let blocks = function.next_block_ids_vec(block_count).ok_or_else(|| {
            CompileError::new("too many MIR blocks for conditional grouped lane loop")
        })?;
        let [header, preheader, inner_latch, outer_latch] = [
            blocks[0],
            blocks[1],
            blocks[block_count - 2],
            blocks[block_count - 1],
        ];
        let predicates = &blocks[2..2 + self.factor.width()];
        let selected_blocks = &blocks[2 + self.factor.width()..2 + self.factor.width() * 2];
        function.blocks.push(BasicBlock::switch_bool(
            vec![assign_i32_binary(
                self.control.outer_condition,
                MirBinaryOp::Lt,
                copy_local(self.control.outer_induction),
                const_i32(base_limit),
            )],
            copy_local(self.control.outer_condition),
            self.control.outer_header,
            preheader,
        ));
        function.blocks.push(BasicBlock::goto(
            self.grouped_initializers(&indices, &carried, true),
            predicates[0],
        ));

        let reduction = self.reduction_body(product, lhs, rhs);
        for lane in 0..self.factor.width() {
            let next = predicates.get(lane + 1).copied().unwrap_or(inner_latch);
            let mut statements = if lane == 0 {
                self.promotion_statements(promoted)
            } else {
                Vec::new()
            };
            statements.extend(self.remap_lane(predicate, &indices, &carried, promoted, lane));
            function.blocks.push(BasicBlock::switch_bool(
                statements,
                copy_local(condition),
                next,
                selected_blocks[lane],
            ));
        }
        for lane in 0..self.factor.width() {
            let next = predicates.get(lane + 1).copied().unwrap_or(inner_latch);
            function.blocks.push(BasicBlock::goto(
                self.remap_lane(&reduction, &indices, &carried, promoted, lane),
                next,
            ));
        }

        let mut inner_statements = self.inner_update.clone();
        inner_statements.extend(self.control.inner_condition_statements.clone());
        function.blocks.push(BasicBlock::switch_bool(
            inner_statements,
            copy_local(self.control.inner_condition),
            outer_latch,
            predicates[0],
        ));
        let mut outputs = output_indices.materialize_from_first();
        outputs.extend(self.grouped_outputs(&output_indices, &carried));
        outputs.extend(self.control.outer_step(self.factor.step()));
        function.blocks.push(BasicBlock::goto(outputs, header));
        self.control
            .redirect_preheader(function, header)
            .then_some(())
            .ok_or_else(|| CompileError::new("grouped lane preheader changed before rewrite"))
    }

    fn lane_map(
        &self,
        indices: &LaneLocals,
        carried: &LaneLocals,
        lane: usize,
    ) -> [(LocalId, LocalId); 2] {
        [
            (self.control.outer_induction, indices.locals()[lane]),
            (self.carried, carried.locals()[lane]),
        ]
    }

    fn remap_lane(
        &self,
        statements: &[Statement],
        indices: &LaneLocals,
        carried: &LaneLocals,
        promoted: &[LocalId],
        lane: usize,
    ) -> Vec<Statement> {
        let map = self.lane_map(indices, carried, lane);
        statements
            .iter()
            .map(|statement| {
                let mut statement = remap_statement(statement, &map);
                visit_statement_operands_mut(&mut statement, &mut |operand| {
                    for (promotion, local) in self.promotions.iter().zip(promoted) {
                        if operand == promotion {
                            *operand = copy_local(*local);
                            break;
                        }
                    }
                });
                statement
            })
            .collect()
    }

    fn promotion_statements(&self, promoted: &[LocalId]) -> Vec<Statement> {
        self.promotions
            .iter()
            .zip(promoted)
            .map(|(promotion, local)| assign_local(*local, Rvalue::Use(promotion.clone())))
            .collect()
    }

    fn reduction_body(&self, product: LocalId, lhs: &Operand, rhs: &Operand) -> [Statement; 2] {
        [
            self.reduction_product(product, lhs, rhs),
            self.reduction_accumulate(product),
        ]
    }

    fn reduction_product(&self, product: LocalId, lhs: &Operand, rhs: &Operand) -> Statement {
        assign_i32_binary(product, MirBinaryOp::Mul, lhs.clone(), rhs.clone())
    }

    fn reduction_accumulate(&self, product: LocalId) -> Statement {
        assign_i32_binary(
            self.carried,
            MirBinaryOp::Add,
            copy_local(self.carried),
            copy_local(product),
        )
    }

    fn grouped_initializers(
        &self,
        indices: &LaneLocals,
        carried: &LaneLocals,
        materialize_indices: bool,
    ) -> Vec<Statement> {
        let mut result = materialize_indices
            .then(|| indices.materialize_from_first())
            .unwrap_or_default();
        result.extend(self.control.inner_initializers.clone());
        for statement in &self.control.inner_initializers {
            if !matches!(
                statement_def_place(statement),
                Some(Place::Local(local)) if *local == self.carried
            ) {
                continue;
            }
            for lane in 1..self.factor.width() {
                result.push(remap_statement(
                    statement,
                    &self.lane_map(indices, carried, lane),
                ));
            }
        }
        result
    }

    fn grouped_outputs(&self, indices: &LaneLocals, carried: &LaneLocals) -> Vec<Statement> {
        (0..self.factor.width())
            .map(|lane| remap_statement(&self.output, &self.lane_map(indices, carried, lane)))
            .collect()
    }
}

impl LaneReplayPlan {
    pub(crate) const fn interleaves_latency_chains(&self) -> bool {
        true
    }

    pub(crate) fn apply(self, function: &mut MirFunction) -> Result<(), CompileError> {
        let indices = LaneLocals::with_first(
            function,
            self.control.outer_induction,
            MirType::I32,
            self.factor,
        );
        let shared_value = function.push_temp(MirType::from_scalar(self.value_type));
        let lane_values = (0..self.factor.width())
            .map(|_| function.push_temp(MirType::from_scalar(self.value_type)))
            .collect::<Vec<_>>();
        let mut private_lanes = Vec::with_capacity(self.private_locals.len());
        for local in &self.private_locals {
            let ty = function
                .locals
                .get(*local)
                .map(|declaration| declaration.ty.clone())
                .ok_or_else(|| CompileError::new("lane-private local disappeared"))?;
            private_lanes.push((
                *local,
                LaneLocals::with_first(function, *local, ty, self.factor),
            ));
        }
        let common_cursor = function.push_temp(MirType::Pointer {
            pointee: self.value_type,
        });
        let output_cursors = private_lanes
            .iter()
            .find_map(|(local, lanes)| (*local == self.output_address).then_some(lanes.clone()))
            .ok_or_else(|| CompileError::new("pointwise output address is not lane-private"))?;

        let first_body = self.grouped_iteration_body(
            shared_value,
            common_cursor,
            &output_cursors,
            &indices,
            &lane_values,
            &private_lanes,
            0,
        )?;
        let schedule = match self.inner_replay {
            InnerReplayFactor::One => {
                let mut body = first_body;
                body.extend(self.cursor_advances(common_cursor, &output_cursors, 1)?);
                body.extend(self.inner_update.clone());
                GroupedInnerSchedule::Scalar(body)
            }
            replay @ (InnerReplayFactor::Two | InnerReplayFactor::Four) => {
                let iterations = replay.iterations();
                // PERF: Two or four adjacent grouped iterations share one
                // backedge and one batch of cursor increments. Each later
                // iteration uses a constant affine offset and is appended in
                // source order, so strict-FP and per-lane order are unchanged.
                let mut tail_body = first_body.clone();
                tail_body.extend(self.cursor_advances(common_cursor, &output_cursors, 1)?);
                tail_body.extend(self.inner_update.clone());

                let mut replay_body = first_body;
                for iteration_offset in 1..iterations {
                    replay_body.extend(self.grouped_iteration_body(
                        shared_value,
                        common_cursor,
                        &output_cursors,
                        &indices,
                        &lane_values,
                        &private_lanes,
                        iteration_offset,
                    )?);
                }
                replay_body.extend(self.cursor_advances(
                    common_cursor,
                    &output_cursors,
                    iterations,
                )?);
                replay_body.extend(
                    scale_unit_induction_update(
                        &self.inner_update,
                        self.control.inner_update_temp,
                        self.control.inner_induction,
                        iterations,
                    )
                    .ok_or_else(|| {
                        CompileError::new("grouped lane replay lost its unit induction update")
                    })?,
                );
                GroupedInnerSchedule::Replay {
                    replay_limit: function.push_named_temp(".lane.replay_limit", MirType::I32),
                    replay_step: iterations,
                    replay_body,
                    tail_body,
                }
            }
        };
        let mut initializers = vec![assign_local(
            common_cursor,
            Rvalue::AddressOf(self.common_seed.clone()),
        )];
        let output_seed = assign_local(
            self.output_address,
            Rvalue::AddressOf(self.output_seed.clone()),
        );
        // PERF: The affine proof gives one constant output-address delta per
        // inner iteration. Seed every lane once after the staged guards, then
        // keep the existing lane-private address locals as cursors so the hot
        // body does not rebuild flattened indexes.
        initializers.extend(
            indices
                .locals()
                .iter()
                .copied()
                .zip(output_cursors.locals().iter().copied())
                .map(|(lane_index, output_cursor)| {
                    remap_statement(
                        &output_seed,
                        &[
                            (self.control.outer_induction, lane_index),
                            (self.output_address, output_cursor),
                        ],
                    )
                }),
        );
        if self.predicate.is_none() {
            initializers.extend(indices.locals().iter().zip(lane_values.iter()).map(
                |(lane_index, lane_value)| {
                    assign_local(
                        *lane_value,
                        Rvalue::Use(remap_operand(
                            &self.lane_operand,
                            &[(self.control.outer_induction, *lane_index)],
                        )),
                    )
                },
            ));
        }
        initializers.extend(self.control.inner_initializers.clone());

        let rewritten = if let Some(predicate) = &self.predicate {
            let predicate_statements = self.grouped_predicates(predicate, &indices, &lane_values);
            self.control.append_staged_predicated_grouped_inner_loop(
                function,
                self.factor,
                indices,
                predicate_statements,
                predicate.condition,
                predicate.active_on_true,
                initializers,
                schedule,
                self.control.outer_step(self.factor.step()).to_vec(),
            )
        } else {
            self.control.append_staged_grouped_inner_loop(
                function,
                self.factor,
                indices,
                initializers,
                schedule,
                self.control.outer_step(self.factor.step()).to_vec(),
            )
        };
        rewritten
            .then_some(())
            .ok_or_else(|| CompileError::new("grouped replay boundary changed before rewrite"))
    }

    fn grouped_predicates(
        &self,
        predicate: &LaneReplayPredicate,
        indices: &LaneLocals,
        lane_values: &[LocalId],
    ) -> Vec<Vec<Statement>> {
        indices
            .locals()
            .iter()
            .copied()
            .zip(lane_values.iter().copied())
            .map(|(lane_index, lane_value)| {
                let map = [(self.control.outer_induction, lane_index)];
                let lane_operand = remap_operand(&self.lane_operand, &map);
                let mut statements =
                    vec![assign_local(lane_value, Rvalue::Use(lane_operand.clone()))];
                statements.extend(predicate.statements.iter().map(|statement| {
                    let mut statement = remap_statement(statement, &map);
                    visit_statement_operands_mut(&mut statement, &mut |operand| {
                        if operand == &lane_operand {
                            *operand = copy_local(lane_value);
                        }
                    });
                    statement
                }));
                statements
            })
            .collect()
    }

    fn grouped_iteration_body(
        &self,
        shared_value: LocalId,
        common_cursor: LocalId,
        output_cursors: &LaneLocals,
        indices: &LaneLocals,
        lane_values: &[LocalId],
        private_lanes: &[(LocalId, LaneLocals)],
        iteration_offset: i32,
    ) -> Result<Vec<Statement>, CompileError> {
        let mut grouped = vec![assign_local(
            shared_value,
            Rvalue::Use(Operand::Copy(Box::new(
                self.cursor_place(common_cursor, iteration_offset),
            ))),
        )];
        let lane_maps = (0..self.factor.width())
            .map(|lane| {
                let mut map = Vec::with_capacity(private_lanes.len() + 1);
                map.push((self.control.outer_induction, indices.locals()[lane]));
                map.extend(
                    private_lanes
                        .iter()
                        .map(|(local, lanes)| (*local, lanes.locals()[lane])),
                );
                map
            })
            .collect::<Vec<_>>();
        // PERF: GroupedLaneAccesses has already rejected every cross-lane
        // memory dependence. Round-robin replay keeps each lane's scalar
        // statement order while exposing independent load/FP chains together.
        for statement in &self.body {
            if matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(destination),
                    rvalue: Rvalue::AddressOf(_),
                } if *destination == self.output_address
            ) {
                continue;
            }
            for (lane, map) in lane_maps.iter().enumerate() {
                let lane_operand = remap_operand(&self.lane_operand, map);
                let mut statement = remap_statement(statement, map);
                visit_statement_operands_mut(&mut statement, &mut |operand| {
                    if operand == &self.common_operand {
                        *operand = copy_local(shared_value);
                    } else if operand == &lane_operand {
                        *operand = copy_local(lane_values[lane]);
                    }
                });
                if iteration_offset != 0 {
                    let distance = self
                        .output_stride
                        .checked_mul(iteration_offset)
                        .ok_or_else(|| CompileError::new("paired output cursor offset overflow"))?;
                    statement = self.offset_output_statement(
                        statement,
                        output_cursors.locals()[lane],
                        distance,
                    )?;
                }
                grouped.push(statement);
            }
        }
        Ok(grouped)
    }

    fn offset_output_statement(
        &self,
        mut statement: Statement,
        cursor: LocalId,
        distance: i32,
    ) -> Result<Statement, CompileError> {
        statement = match statement {
            Statement::Store { address, value, .. } => {
                if copied_local(&address) != Some(cursor) {
                    return Err(CompileError::new(
                        "paired lane replay found a non-cursor store",
                    ));
                }
                return Ok(Statement::Assign {
                    place: self.cursor_place(cursor, distance),
                    rvalue: Rvalue::Use(value),
                });
            }
            statement => statement,
        };

        let mut supported = true;
        visit_statement_place_roots_mut(&mut statement, &mut |place, _| {
            if matches!(place, Place::Deref(local) if *local == cursor) {
                *place = self.cursor_place(cursor, distance);
            } else if place_value_uses_local(place, cursor) {
                supported = false;
            }
        });
        supported
            .then_some(statement)
            .ok_or_else(|| CompileError::new("paired lane replay found a compound cursor use"))
    }

    fn cursor_advances(
        &self,
        common_cursor: LocalId,
        output_cursors: &LaneLocals,
        iterations: i32,
    ) -> Result<Vec<Statement>, CompileError> {
        let mut advances = vec![self.advance_cursor(common_cursor, iterations)];
        let output_distance = self
            .output_stride
            .checked_mul(iterations)
            .ok_or_else(|| CompileError::new("paired output cursor advance overflow"))?;
        if output_distance != 0 {
            advances.extend(
                output_cursors
                    .locals()
                    .iter()
                    .copied()
                    .map(|cursor| self.advance_cursor(cursor, output_distance)),
            );
        }
        Ok(advances)
    }

    fn cursor_place(&self, cursor: LocalId, distance: i32) -> Place {
        if distance == 0 {
            return Place::Deref(cursor);
        }
        Place::Index {
            base: Box::new(Place::Deref(cursor)),
            index: const_i32(distance),
            stride: 1,
            element: self.value_type,
        }
    }

    fn advance_cursor(&self, cursor: LocalId, distance: i32) -> Statement {
        assign_local(
            cursor,
            Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Deref(cursor)),
                index: const_i32(distance),
                stride: 1,
                element: self.value_type,
            }),
        )
    }
}
