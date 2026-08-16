use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::collection::{Arena, Id};
use crate::error::CompileError;
use crate::hir::abi::{FunctionAbiPlan, TargetAbiModel, legacy_compat_function_abi_plan};
use crate::hir::data_model::TargetDataModel;
use crate::hir::type_context::TypeId;
use crate::hir::types::{ArrayType, ConstValue, HirType};

pub type SymbolId = Id<Symbol>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolKind {
    ConstScalar,
    GlobalObject,
    LocalObject,
    Param,
    Function,
    RuntimeFunction,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionSig {
    pub ret: HirType,
    pub params: Vec<ParamSig>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FunctionContract {
    pub returns_nonnegative: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamSig {
    pub ty: HirType,
    pub array: Option<ArrayType>,
}

impl ParamSig {
    pub fn scalar(ty: HirType) -> Self {
        Self { ty, array: None }
    }

    pub fn array(element: crate::hir::types::ScalarType, dims: Vec<usize>) -> Self {
        Self {
            ty: HirType::Pointer { pointee: element },
            array: Some(ArrayType::new(element, dims)),
        }
    }

    pub fn is_pointer(&self) -> bool {
        matches!(self.ty, HirType::Pointer { .. })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Symbol {
    pub id: SymbolId,
    pub name: String,
    pub kind: SymbolKind,
    pub ty: HirType,
    pub array: Option<ArrayType>,
    pub is_const: bool,
    pub const_value: Option<ConstValue>,
    pub signature: Option<FunctionSig>,
    pub common_c_signature: Option<TypeId>,
}

#[derive(Default, Clone)]
pub struct SymbolTable {
    symbols: Arena<Symbol>,
    function_contracts: BTreeMap<u32, FunctionContract>,
    function_abi_plans: BTreeMap<u32, FunctionAbiPlan>,
    abi_plan_mode: AbiPlanMode,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum AbiPlanMode {
    #[default]
    Legacy,
    Required(TargetAbiModel),
}

impl SymbolTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_for_abi(data_model: &TargetDataModel) -> Self {
        Self {
            abi_plan_mode: AbiPlanMode::Required(TargetAbiModel::from_data_model(data_model)),
            ..Self::default()
        }
    }

    pub fn alloc(&mut self, mut symbol: Symbol) -> SymbolId {
        let id = self.symbols.next_id();
        symbol.id = id;
        self.symbols.push(symbol);
        id
    }

    pub fn abi_model(&self) -> Option<TargetAbiModel> {
        match self.abi_plan_mode {
            AbiPlanMode::Legacy => None,
            AbiPlanMode::Required(model) => Some(model),
        }
    }

    pub fn install_function_abi_plan(
        &mut self,
        id: SymbolId,
        plan: FunctionAbiPlan,
    ) -> Result<(), CompileError> {
        let symbol = self
            .get(id)
            .ok_or_else(|| CompileError::new(format!("invalid function symbol {}", id.raw())))?;
        if !matches!(
            symbol.kind,
            SymbolKind::Function | SymbolKind::RuntimeFunction
        ) {
            return Err(CompileError::new(format!(
                "ABI plan target '{}' is not a function",
                symbol.name
            )));
        }
        if symbol.signature.is_none() {
            return Err(CompileError::new(format!(
                "ABI plan target '{}' has no lowered function signature",
                symbol.name
            )));
        }
        let AbiPlanMode::Required(model) = self.abi_plan_mode else {
            return Err(CompileError::new(
                "legacy symbol tables cannot store function ABI plans",
            ));
        };
        if plan.symbol != id {
            return Err(CompileError::new("function ABI plan symbol mismatch"));
        }
        if plan.model != model {
            return Err(CompileError::new("function ABI plan model mismatch"));
        }
        if self.function_abi_plans.insert(id.raw(), plan).is_some() {
            return Err(CompileError::new(format!(
                "duplicate function ABI plan for symbol {}",
                id.raw()
            )));
        }
        Ok(())
    }

    pub fn get_function_abi_plan(&self, id: SymbolId) -> Option<&FunctionAbiPlan> {
        self.function_abi_plans.get(&id.raw())
    }

    pub fn resolve_function_abi_plan(
        &self,
        id: SymbolId,
    ) -> Result<Cow<'_, FunctionAbiPlan>, CompileError> {
        if let Some(plan) = self.function_abi_plans.get(&id.raw()) {
            return Ok(Cow::Borrowed(plan));
        }
        let symbol = self
            .get(id)
            .ok_or_else(|| CompileError::new(format!("invalid function symbol {}", id.raw())))?;
        if matches!(self.abi_plan_mode, AbiPlanMode::Required(_)) {
            return Err(CompileError::new(format!(
                "missing production ABI plan for function '{}'",
                symbol.name
            )));
        }
        let signature = symbol.signature.as_ref().ok_or_else(|| {
            CompileError::new(format!(
                "missing legacy compatibility ABI signature for function '{}'",
                symbol.name
            ))
        })?;
        legacy_compat_function_abi_plan(id, signature).map(Cow::Owned)
    }

    pub fn get(&self, id: SymbolId) -> Option<&Symbol> {
        self.symbols.get(id)
    }

    pub fn get_mut(&mut self, id: SymbolId) -> Option<&mut Symbol> {
        self.symbols.get_mut(id)
    }

    pub fn set_function_contract(&mut self, id: SymbolId, contract: FunctionContract) {
        self.function_contracts.insert(id.raw(), contract);
    }

    pub fn function_contract(&self, id: SymbolId) -> FunctionContract {
        self.function_contracts
            .get(&id.raw())
            .copied()
            .unwrap_or_default()
    }

    pub fn iter(&self) -> impl Iterator<Item = (SymbolId, &Symbol)> {
        self.symbols.iter()
    }

    pub fn len(&self) -> usize {
        self.symbols.len()
    }

    pub fn is_empty(&self) -> bool {
        self.symbols.is_empty()
    }
}

impl std::fmt::Debug for SymbolTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.symbols.iter()).finish()
    }
}

pub trait SymbolLookup {
    fn resolve(&self, name: &str) -> Option<SymbolId>;
}

pub struct ScopeStack {
    scopes: Vec<BTreeMap<String, SymbolId>>,
}

impl ScopeStack {
    pub fn new() -> Self {
        Self {
            scopes: vec![BTreeMap::new()],
        }
    }

    pub fn push(&mut self) {
        self.scopes.push(BTreeMap::new());
    }

    pub fn pop(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    pub fn insert(&mut self, name: String, id: SymbolId) -> Result<(), CompileError> {
        let Some(scope) = self.scopes.last_mut() else {
            return Err(CompileError::new("internal error: missing scope"));
        };
        if scope.contains_key(&name) {
            return Err(CompileError::new(format!(
                "duplicate definition of '{name}'"
            )));
        }
        scope.insert(name, id);
        Ok(())
    }

    pub fn contains_current(&self, name: &str) -> bool {
        self.scopes
            .last()
            .is_some_and(|scope| scope.contains_key(name))
    }
}

impl Default for ScopeStack {
    fn default() -> Self {
        Self::new()
    }
}

impl SymbolLookup for ScopeStack {
    fn resolve(&self, name: &str) -> Option<SymbolId> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).copied())
    }
}

pub fn empty_symbol(name: String, kind: SymbolKind, ty: HirType) -> Symbol {
    Symbol {
        id: SymbolId::from_raw(u32::MAX),
        name,
        kind,
        ty,
        array: None,
        is_const: false,
        const_value: None,
        signature: None,
        common_c_signature: None,
    }
}
