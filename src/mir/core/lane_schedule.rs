use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::core::expr::{assign_i32_binary, assign_local, const_i32, copy_local};
use crate::mir::core::loop_shape::{
    GROUPED_LANE_COUNT, GROUPED_LANE_STEP, GroupedLaneLocals, JammedLoopControl,
};
use crate::mir::core::remap::{remap_operand, remap_statement};
use crate::mir::core::visit::{statement_def_place, visit_statement_operands_mut};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirType, Operand, Place, Rvalue,
    Statement,
};

/// Exact acyclic region executed once for each grouped outer-loop lane.
pub(crate) enum GroupedLaneBody {
    Reduction {
        lhs: Operand,
        rhs: Operand,
    },
    Conditional {
        predicate: Vec<Statement>,
        condition: LocalId,
        lhs: Operand,
        rhs: Operand,
        base_limit: i32,
    },
}

/// Factor-four CFG rewrite after the consumer has proved domain and dependence legality.
///
/// The original scalar loop remains the zero-trip and remainder path. One
/// carried scalar and one output cover the current reduction consumers without
/// exposing unused schedule-tree or arbitrary-lane machinery.
pub(crate) struct GroupedLaneSchedule {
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
pub(crate) struct GroupedReplaySchedule {
    pub(crate) control: JammedLoopControl,
    pub(crate) common_seed: Place,
    pub(crate) common_operand: Operand,
    pub(crate) lane_operand: Operand,
    pub(crate) address: LocalId,
    pub(crate) body: Vec<Statement>,
    pub(crate) inner_update: Vec<Statement>,
    pub(crate) value_type: ScalarType,
}

impl GroupedLaneSchedule {
    pub(crate) fn apply(self, function: &mut MirFunction) -> Result<(), CompileError> {
        let indices =
            GroupedLaneLocals::with_first(function, self.control.outer_induction, MirType::I32);
        let carried = GroupedLaneLocals::with_first(function, self.carried, MirType::I32);
        let promoted = self
            .promotions
            .iter()
            .map(|_| function.push_temp(MirType::I32))
            .collect::<Vec<_>>();
        let product = function.push_temp(MirType::I32);
        match &self.body {
            GroupedLaneBody::Reduction { lhs, rhs } => {
                self.emit_linear(function, indices, carried, &promoted, product, lhs, rhs)
            }
            GroupedLaneBody::Conditional {
                predicate,
                condition,
                lhs,
                rhs,
                base_limit,
            } => self.emit_conditional(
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
            ),
        }
    }

    fn emit_linear(
        &self,
        function: &mut MirFunction,
        indices: GroupedLaneLocals,
        carried: GroupedLaneLocals,
        promoted: &[LocalId],
        product: LocalId,
        lhs: &Operand,
        rhs: &Operand,
    ) -> Result<(), CompileError> {
        let [header, preheader, inner_header, body, latch] = function
            .next_block_ids()
            .ok_or_else(|| CompileError::new("too many MIR blocks for grouped lane loop"))?;
        let mut statements = self.promotion_statements(promoted);
        let reduction = self.reduction_body(product, lhs, rhs);
        for lane in 0..GROUPED_LANE_COUNT {
            statements.extend(self.remap_lane(&reduction, &indices, &carried, promoted, lane));
        }
        statements.extend(self.inner_update.clone());

        let mut guard = indices.materialize_from_first();
        guard.push(assign_i32_binary(
            self.control.outer_condition,
            MirBinaryOp::Lt,
            copy_local(indices.locals()[GROUPED_LANE_COUNT - 1]),
            self.control.bound.clone(),
        ));
        function.blocks.push(BasicBlock::switch_bool(
            guard,
            copy_local(self.control.outer_condition),
            self.control.outer_header,
            preheader,
        ));
        let mut outputs = self.grouped_outputs(&indices, &carried);
        outputs.extend(self.control.outer_step(GROUPED_LANE_STEP));
        self.control
            .append_grouped_inner_loop(
                function,
                header,
                [preheader, inner_header, body, latch],
                self.grouped_initializers(&indices, &carried, false),
                statements,
                outputs,
            )
            .then_some(())
            .ok_or_else(|| CompileError::new("grouped lane preheader changed before rewrite"))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_conditional(
        &self,
        function: &mut MirFunction,
        indices: GroupedLaneLocals,
        carried: GroupedLaneLocals,
        promoted: &[LocalId],
        predicate: &[Statement],
        condition: LocalId,
        product: LocalId,
        lhs: &Operand,
        rhs: &Operand,
        base_limit: i32,
    ) -> Result<(), CompileError> {
        let output_indices =
            GroupedLaneLocals::with_first(function, self.control.outer_induction, MirType::I32);
        let blocks: [BasicBlockId; 12] = function.next_block_ids().ok_or_else(|| {
            CompileError::new("too many MIR blocks for conditional grouped lane loop")
        })?;
        let [header, preheader, inner_latch, outer_latch] =
            [blocks[0], blocks[1], blocks[10], blocks[11]];
        let predicates = [blocks[2], blocks[3], blocks[4], blocks[5]];
        let selected_blocks = [blocks[6], blocks[7], blocks[8], blocks[9]];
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
        for lane in 0..GROUPED_LANE_COUNT {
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
        for lane in 0..GROUPED_LANE_COUNT {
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
        outputs.extend(self.control.outer_step(GROUPED_LANE_STEP));
        function.blocks.push(BasicBlock::goto(outputs, header));
        self.control
            .redirect_preheader(function, header)
            .then_some(())
            .ok_or_else(|| CompileError::new("grouped lane preheader changed before rewrite"))
    }

    fn lane_map(
        &self,
        indices: &GroupedLaneLocals,
        carried: &GroupedLaneLocals,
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
        indices: &GroupedLaneLocals,
        carried: &GroupedLaneLocals,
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
            assign_i32_binary(product, MirBinaryOp::Mul, lhs.clone(), rhs.clone()),
            assign_i32_binary(
                self.carried,
                MirBinaryOp::Add,
                copy_local(self.carried),
                copy_local(product),
            ),
        ]
    }

    fn grouped_initializers(
        &self,
        indices: &GroupedLaneLocals,
        carried: &GroupedLaneLocals,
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
            for lane in 1..GROUPED_LANE_COUNT {
                result.push(remap_statement(
                    statement,
                    &self.lane_map(indices, carried, lane),
                ));
            }
        }
        result
    }

    fn grouped_outputs(
        &self,
        indices: &GroupedLaneLocals,
        carried: &GroupedLaneLocals,
    ) -> Vec<Statement> {
        (0..GROUPED_LANE_COUNT)
            .map(|lane| remap_statement(&self.output, &self.lane_map(indices, carried, lane)))
            .collect()
    }
}

impl GroupedReplaySchedule {
    pub(crate) fn apply(self, function: &mut MirFunction) -> Result<(), CompileError> {
        let indices =
            GroupedLaneLocals::with_first(function, self.control.outer_induction, MirType::I32);
        let shared_value = function.push_temp(MirType::from_scalar(self.value_type));
        let lane_values: [LocalId; GROUPED_LANE_COUNT] =
            std::array::from_fn(|_| function.push_temp(MirType::from_scalar(self.value_type)));
        let addresses = GroupedLaneLocals::with_first(
            function,
            self.address,
            MirType::Pointer {
                pointee: self.value_type,
            },
        );
        let common_cursor = function.push_temp(MirType::Pointer {
            pointee: self.value_type,
        });

        let body = self.grouped_body(
            shared_value,
            common_cursor,
            &indices,
            &lane_values,
            &addresses,
        );
        let mut initializers = vec![assign_local(
            common_cursor,
            Rvalue::AddressOf(self.common_seed.clone()),
        )];
        initializers.extend(indices.locals().iter().zip(lane_values).map(
            |(lane_index, lane_value)| {
                assign_local(
                    lane_value,
                    Rvalue::Use(remap_operand(
                        &self.lane_operand,
                        &[(self.control.outer_induction, *lane_index)],
                    )),
                )
            },
        ));
        initializers.extend(self.control.inner_initializers.clone());

        self.control
            .append_staged_grouped_inner_loop(
                function,
                indices,
                initializers,
                body,
                self.control.outer_step(GROUPED_LANE_STEP).to_vec(),
            )
            .then_some(())
            .ok_or_else(|| CompileError::new("grouped replay boundary changed before rewrite"))
    }

    fn grouped_body(
        &self,
        shared_value: LocalId,
        common_cursor: LocalId,
        indices: &GroupedLaneLocals,
        lane_values: &[LocalId; GROUPED_LANE_COUNT],
        addresses: &GroupedLaneLocals,
    ) -> Vec<Statement> {
        let mut grouped = vec![assign_local(
            shared_value,
            Rvalue::Use(Operand::Copy(Box::new(Place::Deref(common_cursor)))),
        )];
        for lane in 0..GROUPED_LANE_COUNT {
            let map = [
                (self.control.outer_induction, indices.locals()[lane]),
                (self.address, addresses.locals()[lane]),
            ];
            let lane_operand = remap_operand(&self.lane_operand, &map);
            for statement in &self.body {
                let mut statement = remap_statement(statement, &map);
                visit_statement_operands_mut(&mut statement, &mut |operand| {
                    if operand == &self.common_operand {
                        *operand = copy_local(shared_value);
                    } else if operand == &lane_operand {
                        *operand = copy_local(lane_values[lane]);
                    }
                });
                grouped.push(statement);
            }
        }
        grouped.push(assign_local(
            common_cursor,
            Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Deref(common_cursor)),
                index: const_i32(1),
                stride: 1,
                element: self.value_type,
            }),
        ));
        grouped.extend(self.inner_update.clone());
        grouped
    }
}
