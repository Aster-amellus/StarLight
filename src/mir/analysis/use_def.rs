use crate::mir::{
    BasicBlockId, LocalId, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MirLocation {
    Statement { block: BasicBlockId, index: usize },
    Terminator { block: BasicBlockId },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocalUseDef {
    pub defs: Vec<MirLocation>,
    pub uses: Vec<MirLocation>,
    pub writes: Vec<MirLocation>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UseDef {
    locals: Vec<LocalUseDef>,
}

impl UseDef {
    pub fn new(function: &MirFunction) -> Self {
        let mut this = Self {
            locals: vec![LocalUseDef::default(); function.locals.len()],
        };
        for (block_id, block) in function.blocks.iter() {
            for (index, statement) in block.statements.iter().enumerate() {
                let location = MirLocation::Statement {
                    block: block_id,
                    index,
                };
                this.collect_statement(statement, location);
            }
            this.collect_terminator(
                &block.terminator,
                MirLocation::Terminator { block: block_id },
            );
        }
        this
    }

    pub fn local(&self, local: LocalId) -> Option<&LocalUseDef> {
        self.locals.get(local.raw() as usize)
    }

    pub fn local_use_count(&self, local: LocalId) -> usize {
        self.local(local).map_or(0, |facts| facts.uses.len())
    }

    fn collect_statement(&mut self, statement: &Statement, location: MirLocation) {
        match statement {
            Statement::Assign { place, rvalue } => {
                self.collect_place_write(place, location);
                self.collect_rvalue_uses(rvalue, location);
            }
            Statement::Store { address, value, .. } => {
                self.collect_operand_uses(address, location);
                self.collect_operand_uses(value, location);
            }
            Statement::ZeroInit { place, .. } => {
                self.collect_place_write(place, location);
            }
        }
    }

    fn collect_terminator(&mut self, terminator: &Terminator, location: MirLocation) {
        match terminator {
            Terminator::SwitchBool { discr, .. } => self.collect_operand_uses(discr, location),
            Terminator::Call {
                args, destination, ..
            } => {
                for arg in args {
                    self.collect_operand_uses(arg, location);
                }
                if let Some(destination) = destination {
                    self.collect_place_write(destination, location);
                }
            }
            Terminator::Return(Some(value)) => self.collect_operand_uses(value, location),
            Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
        }
    }

    fn collect_rvalue_uses(&mut self, rvalue: &Rvalue, location: MirLocation) {
        match rvalue {
            Rvalue::Use(operand) => self.collect_operand_uses(operand, location),
            Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
                self.collect_operand_uses(arg, location);
            }
            Rvalue::Binary { lhs, rhs, .. } => {
                self.collect_operand_uses(lhs, location);
                self.collect_operand_uses(rhs, location);
            }
            Rvalue::AddressOf(place) | Rvalue::Load(place) => {
                self.collect_place_uses(place, location);
            }
        }
    }

    fn collect_operand_uses(&mut self, operand: &Operand, location: MirLocation) {
        if let Operand::Copy(place) | Operand::Move(place) = operand {
            self.collect_place_uses(place, location);
        }
    }

    fn collect_place_uses(&mut self, place: &Place, location: MirLocation) {
        match place {
            Place::Local(local) | Place::Deref(local) => self.push_use(*local, location),
            Place::Index { base, index, .. } => {
                self.collect_place_uses(base, location);
                self.collect_operand_uses(index, location);
            }
            Place::Global(_) => {}
        }
    }

    fn collect_place_write(&mut self, place: &Place, location: MirLocation) {
        match place {
            Place::Local(local) => {
                self.push_def(*local, location);
                self.push_write(*local, location);
            }
            Place::Deref(local) => self.push_use(*local, location),
            Place::Index { base, index, .. } => {
                self.collect_place_uses(base, location);
                self.collect_operand_uses(index, location);
            }
            Place::Global(_) => {}
        }
    }

    fn push_def(&mut self, local: LocalId, location: MirLocation) {
        if let Some(facts) = self.locals.get_mut(local.raw() as usize) {
            facts.defs.push(location);
        }
    }

    fn push_use(&mut self, local: LocalId, location: MirLocation) {
        if let Some(facts) = self.locals.get_mut(local.raw() as usize) {
            facts.uses.push(location);
        }
    }

    fn push_write(&mut self, local: LocalId, location: MirLocation) {
        if let Some(facts) = self.locals.get_mut(local.raw() as usize) {
            facts.writes.push(location);
        }
    }
}
