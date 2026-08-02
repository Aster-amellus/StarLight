use crate::mir::{BasicBlockId, LocalId, LocalKind, MirFunction, Operand, Place, Terminator};

/// One direct self-call together with the normal continuation it returns to.
#[derive(Debug, Clone)]
pub(crate) struct RecursiveCallSite {
    pub(crate) block: BasicBlockId,
    pub(crate) args: Vec<Operand>,
    pub(crate) destination: Option<Place>,
    pub(crate) target: BasicBlockId,
    pub(crate) tail: bool,
}

/// Shared structural summary for direct recursion within one MIR function.
///
/// This deliberately records syntax-level structure only. Consumers remain
/// responsible for proving effects, termination, and rewrite profitability.
#[derive(Debug, Clone)]
pub(crate) struct RecursiveRegionSummary {
    params: Vec<LocalId>,
    self_calls: Vec<RecursiveCallSite>,
}

impl RecursiveRegionSummary {
    pub(crate) fn analyze(function: &MirFunction) -> Self {
        let params = function
            .locals
            .iter()
            .filter(|(_, local)| local.kind == LocalKind::Param)
            .map(|(local_id, _)| local_id)
            .collect::<Vec<_>>();
        let self_calls = function
            .blocks
            .iter()
            .filter_map(|(block_id, block)| {
                let Terminator::Call {
                    callee,
                    args,
                    destination,
                    target,
                } = &block.terminator
                else {
                    return None;
                };
                (*callee == function.symbol).then(|| RecursiveCallSite {
                    block: block_id,
                    args: args.clone(),
                    destination: destination.clone(),
                    target: *target,
                    tail: tail_return_matches(function, *target, destination),
                })
            })
            .collect();
        Self { params, self_calls }
    }

    pub(crate) fn params(&self) -> &[LocalId] {
        &self.params
    }

    pub(crate) fn self_calls(&self) -> &[RecursiveCallSite] {
        &self.self_calls
    }
}

fn tail_return_matches(
    function: &MirFunction,
    target: BasicBlockId,
    destination: &Option<Place>,
) -> bool {
    let Some(block) = function.blocks.get(target) else {
        return false;
    };
    if !block.statements.is_empty() {
        return false;
    }
    match (&block.terminator, destination) {
        (Terminator::Return(None), None) => true,
        (Terminator::Return(Some(Operand::Copy(value))), Some(destination))
        | (Terminator::Return(Some(Operand::Move(value))), Some(destination)) => {
            value.as_ref() == destination
        }
        _ => false,
    }
}
