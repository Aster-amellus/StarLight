use std::collections::BTreeMap;

use crate::collection::{Arena, Id};
use crate::error::CompileError;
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
}

impl SymbolTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn alloc(&mut self, mut symbol: Symbol) -> SymbolId {
        let id = self.symbols.next_id();
        symbol.id = id;
        self.symbols.push(symbol);
        id
    }

    pub fn get(&self, id: SymbolId) -> Option<&Symbol> {
        self.symbols.get(id)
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
