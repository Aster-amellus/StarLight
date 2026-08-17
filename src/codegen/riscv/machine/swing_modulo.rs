use std::collections::{BTreeSet, VecDeque};

use super::MachineSchedModel;
use super::modulo_schedule::{
    ModuloReservationTable, ModuloSchedule, ModuloScheduleError, ModuloSearchBudget,
};
use super::schedule_dag::{SchedEdge, ScheduleDag};

const MAX_RETURNED_SCHEDULES: usize = 4;
const SENTINEL_DISTANCE: usize = usize::MAX / 8;
const RECURRENCE_WEIGHT: i64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchSeed {
    Forward,
    Backward,
    Mobility,
    Recurrence,
}

#[derive(Debug, Clone)]
struct SwingAnalysis {
    ii: u32,
    nodes: Vec<NodeAnalysis>,
    scc_rank: Vec<usize>,
    node_to_scc: Vec<usize>,
}

#[derive(Debug, Clone)]
struct NodeAnalysis {
    asap: i64,
    alap: i64,
    mobility: i64,
    recurrence_score: i64,
    critical_span: i64,
}

#[derive(Debug, Clone)]
struct NodeChoice {
    node: usize,
    lower: i64,
    upper: i64,
    width: i64,
}

#[derive(Debug, Clone)]
struct SearchOutcome {
    schedule: Option<ModuloSchedule>,
    exhausted: bool,
}

pub(crate) fn find_swing_modulo_schedules(
    dag: &ScheduleDag,
    model: &MachineSchedModel,
    ii: u32,
    budget: ModuloSearchBudget,
) -> Result<Vec<ModuloSchedule>, ModuloScheduleError> {
    if ii == 0 || budget.max_states == 0 {
        return Err(ModuloScheduleError::InvalidInitiationInterval);
    }
    dag.verify()?;
    model
        .validate()
        .map_err(|_| ModuloScheduleError::InvalidModel)?;
    let analysis = SwingAnalysis::new(dag, ii)?;
    let mut seen = BTreeSet::<Vec<i64>>::new();
    let mut schedules = Vec::new();
    let mut budget_exhausted = false;

    for seed in [
        SearchSeed::Forward,
        SearchSeed::Backward,
        SearchSeed::Mobility,
        SearchSeed::Recurrence,
    ] {
        if schedules.len() >= MAX_RETURNED_SCHEDULES {
            break;
        }
        let outcome = search_seeded_schedule(&analysis, dag, model, budget, seed, &seen)?;
        if outcome.exhausted {
            budget_exhausted = true;
        }
        if let Some(schedule) = outcome.schedule {
            {
                let signature = schedule.cycles.clone();
                if seen.insert(signature) {
                    schedules.push(schedule);
                }
            }
        }
        if schedules.len() >= MAX_RETURNED_SCHEDULES {
            break;
        }
    }

    if !schedules.is_empty() {
        schedules.sort_by(|lhs, rhs| lhs.cycles.cmp(&rhs.cycles));
        return Ok(schedules);
    }
    if budget_exhausted {
        return Err(ModuloScheduleError::SearchBudgetExhausted);
    }
    Err(ModuloScheduleError::NoSchedule)
}

impl SwingAnalysis {
    fn new(dag: &ScheduleDag, ii: u32) -> Result<Self, ModuloScheduleError> {
        let node_count = dag.nodes.len();
        let weights = edge_weights(dag, ii)?;
        let asap = longest_path_bounds(node_count, &dag.edges, &weights, false)?;
        let tail = longest_path_bounds(node_count, &dag.edges, &weights, true)?;
        let critical_span = asap.iter().zip(&tail).try_fold(
            0i64,
            |current, (start, finish)| -> Result<i64, ModuloScheduleError> {
                let span = start
                    .checked_add(*finish)
                    .ok_or(ModuloScheduleError::InvalidModel)?;
                Ok(current.max(span))
            },
        )?;
        let horizon = critical_span
            .checked_add(i64::try_from(node_count).map_err(|_| ModuloScheduleError::InvalidModel)?)
            .ok_or(ModuloScheduleError::InvalidModel)?;
        let alap = tail.iter().map(|value| horizon - value).collect::<Vec<_>>();
        let mobility = asap
            .iter()
            .zip(&alap)
            .map(|(start, finish)| finish - start)
            .collect::<Vec<_>>();

        let (node_to_scc, sccs) = tarjan_scc(dag);
        let scc_rank = condensation_rank(dag, &node_to_scc, sccs.len())?;
        let recurrence_scores = recurrence_scores(dag, &node_to_scc)?;

        let nodes = (0..node_count)
            .map(|node| NodeAnalysis {
                asap: asap[node],
                alap: alap[node],
                mobility: mobility[node],
                recurrence_score: recurrence_scores[node],
                critical_span: asap[node] + tail[node],
            })
            .collect();

        Ok(Self {
            ii,
            nodes,
            scc_rank,
            node_to_scc,
        })
    }

    fn bounds(&self, dag: &ScheduleDag, placed: &[Option<i64>], node: usize) -> Option<NodeChoice> {
        let mut lower = self.nodes[node].asap;
        let mut upper = self.nodes[node].alap;
        for edge in &dag.edges {
            let weight = edge_weight(edge, self.ii);
            if edge.sink.0 == node {
                let Some(source_cycle) = placed[edge.source.0] else {
                    continue;
                };
                lower = lower.max(source_cycle + weight);
            }
            if edge.source.0 == node {
                let Some(sink_cycle) = placed[edge.sink.0] else {
                    continue;
                };
                upper = upper.min(sink_cycle - weight);
            }
        }
        if lower > upper {
            return None;
        }
        Some(NodeChoice {
            node,
            lower,
            upper,
            width: upper - lower,
        })
    }
}

fn search_seeded_schedule(
    analysis: &SwingAnalysis,
    dag: &ScheduleDag,
    model: &MachineSchedModel,
    budget: ModuloSearchBudget,
    seed: SearchSeed,
    excluded: &BTreeSet<Vec<i64>>,
) -> Result<SearchOutcome, ModuloScheduleError> {
    let mut placed = vec![None; dag.nodes.len()];
    let table = ModuloReservationTable::new(analysis.ii, model)?;
    let mut states = 0u64;
    let mut exhausted = false;
    let mut result = None;

    search_recursive(
        analysis,
        dag,
        model,
        budget,
        seed,
        &mut placed,
        table,
        &mut states,
        &mut exhausted,
        &mut result,
        excluded,
    )?;
    Ok(SearchOutcome {
        schedule: result,
        exhausted,
    })
}

#[allow(clippy::too_many_arguments)]
fn search_recursive(
    analysis: &SwingAnalysis,
    dag: &ScheduleDag,
    model: &MachineSchedModel,
    budget: ModuloSearchBudget,
    seed: SearchSeed,
    placed: &mut [Option<i64>],
    table: ModuloReservationTable,
    states: &mut u64,
    exhausted: &mut bool,
    result: &mut Option<ModuloSchedule>,
    excluded: &BTreeSet<Vec<i64>>,
) -> Result<(), ModuloScheduleError> {
    if result.is_some() {
        return Ok(());
    }
    if *states >= budget.max_states {
        *exhausted = true;
        return Ok(());
    }
    *states = states
        .checked_add(1)
        .ok_or(ModuloScheduleError::SearchBudgetExhausted)?;

    if placed.iter().all(Option::is_some) {
        let schedule = finish_schedule(analysis.ii, placed)?;
        schedule.verify(dag, model)?;
        if !excluded.contains(&schedule.cycles) {
            *result = Some(schedule);
        }
        return Ok(());
    }

    let Some(choice) = choose_node(analysis, dag, placed, seed) else {
        return Ok(());
    };
    let candidates = cycle_candidates(choice.lower, choice.upper, analysis.ii, seed);
    for cycle in candidates {
        if *states >= budget.max_states {
            *exhausted = true;
            return Ok(());
        }
        let mut next_table = table.clone();
        if next_table
            .reserve(cycle, &dag.nodes[choice.node].class, model)
            .is_err()
        {
            continue;
        }
        placed[choice.node] = Some(cycle);
        search_recursive(
            analysis, dag, model, budget, seed, placed, next_table, states, exhausted, result,
            excluded,
        )?;
        placed[choice.node] = None;
        if result.is_some() {
            return Ok(());
        }
        if *exhausted {
            return Ok(());
        }
    }
    Ok(())
}

fn choose_node(
    analysis: &SwingAnalysis,
    dag: &ScheduleDag,
    placed: &[Option<i64>],
    seed: SearchSeed,
) -> Option<NodeChoice> {
    let mut forward_best: Option<NodeChoice> = None;
    let mut backward_best: Option<NodeChoice> = None;
    let mut mobility_best: Option<NodeChoice> = None;
    let mut recurrence_best: Option<NodeChoice> = None;

    for node in 0..dag.nodes.len() {
        if placed[node].is_some() {
            continue;
        }
        let choice = analysis.bounds(dag, placed, node)?;
        if better_choice(&choice, forward_best.as_ref(), analysis, seed, true) {
            forward_best = Some(choice.clone());
        }
        if better_choice(&choice, backward_best.as_ref(), analysis, seed, false) {
            backward_best = Some(choice.clone());
        }
        if better_mobility_choice(&choice, mobility_best.as_ref(), analysis) {
            mobility_best = Some(choice.clone());
        }
        if better_recurrence_choice(&choice, recurrence_best.as_ref(), analysis) {
            recurrence_best = Some(choice.clone());
        }
    }

    match seed {
        SearchSeed::Forward => forward_best,
        SearchSeed::Backward => backward_best,
        SearchSeed::Mobility => mobility_best.or(forward_best),
        SearchSeed::Recurrence => recurrence_best.or(forward_best),
    }
}

fn better_choice(
    candidate: &NodeChoice,
    current: Option<&NodeChoice>,
    analysis: &SwingAnalysis,
    seed: SearchSeed,
    forward: bool,
) -> bool {
    let Some(current) = current else {
        return true;
    };
    let candidate_key = choice_key(candidate, analysis, seed, forward);
    let current_key = choice_key(current, analysis, seed, forward);
    candidate_key < current_key
}

fn choice_key(
    choice: &NodeChoice,
    analysis: &SwingAnalysis,
    seed: SearchSeed,
    forward: bool,
) -> (i64, i64, i64, i64, i64) {
    let node = choice.node;
    let node_analysis = &analysis.nodes[node];
    let scc_rank = analysis.scc_rank[analysis.node_to_scc[node]] as i64;
    let recurrence = node_analysis.recurrence_score;
    let mobility = node_analysis.mobility;
    let critical_span = node_analysis.critical_span;
    let node_key = node as i64;
    match (seed, forward) {
        (SearchSeed::Forward, true) | (SearchSeed::Mobility, true) => (
            choice.width,
            choice.lower,
            mobility,
            critical_span,
            node_key,
        ),
        (SearchSeed::Backward, false) => (
            choice.width,
            -choice.upper,
            mobility,
            critical_span,
            -node_key,
        ),
        (SearchSeed::Backward, true) => (
            choice.width,
            choice.lower,
            mobility,
            critical_span,
            -node_key,
        ),
        (SearchSeed::Forward, false) => (
            choice.width,
            -choice.upper,
            mobility,
            critical_span,
            node_key,
        ),
        (SearchSeed::Recurrence, _) => (choice.width, -recurrence, scc_rank, mobility, node_key),
        (SearchSeed::Mobility, false) => (
            choice.width,
            -choice.upper,
            mobility,
            critical_span,
            -node_key,
        ),
    }
}

fn better_mobility_choice(
    candidate: &NodeChoice,
    current: Option<&NodeChoice>,
    analysis: &SwingAnalysis,
) -> bool {
    let Some(current) = current else {
        return true;
    };
    let candidate_key = (
        candidate.width,
        analysis.nodes[candidate.node].mobility,
        analysis.scc_rank[analysis.node_to_scc[candidate.node]] as i64,
        candidate.node,
    );
    let current_key = (
        current.width,
        analysis.nodes[current.node].mobility,
        analysis.scc_rank[analysis.node_to_scc[current.node]] as i64,
        current.node,
    );
    candidate_key < current_key
}

fn better_recurrence_choice(
    candidate: &NodeChoice,
    current: Option<&NodeChoice>,
    analysis: &SwingAnalysis,
) -> bool {
    let Some(current) = current else {
        return true;
    };
    let candidate_key = (
        candidate.width,
        -analysis.nodes[candidate.node].recurrence_score,
        analysis.nodes[candidate.node].critical_span,
        candidate.node,
    );
    let current_key = (
        current.width,
        -analysis.nodes[current.node].recurrence_score,
        analysis.nodes[current.node].critical_span,
        current.node,
    );
    candidate_key < current_key
}

fn cycle_candidates(lower: i64, upper: i64, ii: u32, seed: SearchSeed) -> Vec<i64> {
    let mut candidates = Vec::new();
    let midpoint = lower.saturating_add(upper.saturating_sub(lower) / 2);
    let mut push = |value: i64| {
        if value >= lower && value <= upper && !candidates.contains(&value) {
            candidates.push(value);
        }
    };
    match seed {
        SearchSeed::Forward => {
            push(lower);
            push(lower.saturating_add(1));
            push(midpoint);
            push(upper.saturating_sub(1));
            push(upper);
        }
        SearchSeed::Backward => {
            push(upper);
            push(upper.saturating_sub(1));
            push(midpoint);
            push(lower.saturating_add(1));
            push(lower);
        }
        SearchSeed::Mobility => {
            push(midpoint);
            push(lower);
            push(upper);
            push(lower.saturating_add(1));
            push(upper.saturating_sub(1));
        }
        SearchSeed::Recurrence => {
            push(midpoint);
            push(lower);
            push(upper);
            push(lower.saturating_add(i64::from(ii)));
            push(upper.saturating_sub(i64::from(ii)));
        }
    }
    candidates
}

fn finish_schedule(ii: u32, placed: &[Option<i64>]) -> Result<ModuloSchedule, ModuloScheduleError> {
    let mut cycles = placed
        .iter()
        .copied()
        .collect::<Option<Vec<_>>>()
        .ok_or(ModuloScheduleError::NoSchedule)?;
    let minimum = cycles.iter().copied().min().unwrap_or(0);
    if minimum != 0 {
        for cycle in &mut cycles {
            *cycle = cycle
                .checked_sub(minimum)
                .ok_or(ModuloScheduleError::InvalidModel)?;
        }
    }
    if cycles.iter().any(|cycle| *cycle < 0) {
        return Err(ModuloScheduleError::InvalidModel);
    }
    Ok(ModuloSchedule {
        initiation_interval: ii,
        cycles,
    })
}

fn edge_weights(dag: &ScheduleDag, ii: u32) -> Result<Vec<i128>, ModuloScheduleError> {
    let ii = i128::from(ii);
    let mut weights = Vec::with_capacity(dag.edges.len());
    for edge in &dag.edges {
        let weight = i128::from(edge.latency)
            .checked_sub(
                ii.checked_mul(i128::from(edge.iteration_distance))
                    .ok_or(ModuloScheduleError::InvalidModel)?,
            )
            .ok_or(ModuloScheduleError::InvalidModel)?;
        weights.push(weight);
    }
    Ok(weights)
}

fn edge_weight(edge: &SchedEdge, ii: u32) -> i64 {
    i64::try_from(i128::from(edge.latency) - i128::from(ii) * i128::from(edge.iteration_distance))
        .unwrap_or(i64::MIN)
}

fn longest_path_bounds(
    node_count: usize,
    edges: &[SchedEdge],
    weights: &[i128],
    reversed: bool,
) -> Result<Vec<i64>, ModuloScheduleError> {
    let mut dist = vec![0i128; node_count];
    for iteration in 0..node_count {
        let mut changed = false;
        for (edge, weight) in edges.iter().zip(weights) {
            let (source, sink) = if reversed {
                (edge.sink.0, edge.source.0)
            } else {
                (edge.source.0, edge.sink.0)
            };
            let candidate = dist[source]
                .checked_add(*weight)
                .ok_or(ModuloScheduleError::InvalidModel)?;
            if candidate > dist[sink] {
                dist[sink] = candidate;
                changed = true;
                if iteration + 1 == node_count {
                    return Err(ModuloScheduleError::UnschedulableDistanceZeroCycle);
                }
            }
        }
        if !changed {
            break;
        }
    }
    dist.into_iter()
        .map(|value| i64::try_from(value).map_err(|_| ModuloScheduleError::InvalidModel))
        .collect()
}

fn tarjan_scc(dag: &ScheduleDag) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut index = 0usize;
    let mut stack = Vec::new();
    let mut on_stack = vec![false; dag.nodes.len()];
    let mut indices = vec![None; dag.nodes.len()];
    let mut lowlink = vec![0usize; dag.nodes.len()];
    let mut node_to_scc = vec![0usize; dag.nodes.len()];
    let mut sccs = Vec::new();

    fn strongconnect(
        node: usize,
        dag: &ScheduleDag,
        index: &mut usize,
        stack: &mut Vec<usize>,
        on_stack: &mut [bool],
        indices: &mut [Option<usize>],
        lowlink: &mut [usize],
        node_to_scc: &mut [usize],
        sccs: &mut Vec<Vec<usize>>,
    ) {
        indices[node] = Some(*index);
        lowlink[node] = *index;
        *index += 1;
        stack.push(node);
        on_stack[node] = true;

        for edge in &dag.edges {
            if edge.source.0 != node {
                continue;
            }
            let next = edge.sink.0;
            if indices[next].is_none() {
                strongconnect(
                    next,
                    dag,
                    index,
                    stack,
                    on_stack,
                    indices,
                    lowlink,
                    node_to_scc,
                    sccs,
                );
                lowlink[node] = lowlink[node].min(lowlink[next]);
            } else if on_stack[next] {
                lowlink[node] = lowlink[node].min(indices[next].unwrap_or(0));
            }
        }

        if lowlink[node] == indices[node].unwrap_or(0) {
            let mut component = Vec::new();
            while let Some(member) = stack.pop() {
                on_stack[member] = false;
                node_to_scc[member] = sccs.len();
                component.push(member);
                if member == node {
                    break;
                }
            }
            sccs.push(component);
        }
    }

    for node in 0..dag.nodes.len() {
        if indices[node].is_none() {
            strongconnect(
                node,
                dag,
                &mut index,
                &mut stack,
                &mut on_stack,
                &mut indices,
                &mut lowlink,
                &mut node_to_scc,
                &mut sccs,
            );
        }
    }

    (node_to_scc, sccs)
}

fn condensation_rank(
    dag: &ScheduleDag,
    node_to_scc: &[usize],
    scc_count: usize,
) -> Result<Vec<usize>, ModuloScheduleError> {
    let mut indegree = vec![0usize; scc_count];
    let mut adjacency = vec![Vec::<usize>::new(); scc_count];
    for edge in &dag.edges {
        let source = node_to_scc[edge.source.0];
        let sink = node_to_scc[edge.sink.0];
        if source != sink && !adjacency[source].contains(&sink) {
            adjacency[source].push(sink);
            indegree[sink] = indegree[sink]
                .checked_add(1)
                .ok_or(ModuloScheduleError::InvalidModel)?;
        }
    }
    let mut queue = VecDeque::new();
    for (scc, degree) in indegree.iter().enumerate() {
        if *degree == 0 {
            queue.push_back(scc);
        }
    }
    let mut rank = vec![0usize; scc_count];
    let mut next_rank = 0usize;
    while let Some(scc) = queue.pop_front() {
        rank[scc] = next_rank;
        next_rank = next_rank
            .checked_add(1)
            .ok_or(ModuloScheduleError::InvalidModel)?;
        for &sink in &adjacency[scc] {
            indegree[sink] -= 1;
            if indegree[sink] == 0 {
                queue.push_back(sink);
            }
        }
    }
    Ok(rank)
}

fn recurrence_scores(
    dag: &ScheduleDag,
    node_to_scc: &[usize],
) -> Result<Vec<i64>, ModuloScheduleError> {
    let mut internal = vec![Vec::<usize>::new(); dag.nodes.len()];
    let mut reverse_internal = vec![Vec::<usize>::new(); dag.nodes.len()];
    let mut seed_nodes = vec![false; dag.nodes.len()];
    let mut incident = vec![0i64; dag.nodes.len()];

    for edge in &dag.edges {
        if node_to_scc[edge.source.0] != node_to_scc[edge.sink.0] {
            continue;
        }
        internal[edge.source.0].push(edge.sink.0);
        reverse_internal[edge.sink.0].push(edge.source.0);
        if edge.iteration_distance > 0 {
            incident[edge.source.0] += 1;
            incident[edge.sink.0] += 1;
            seed_nodes[edge.source.0] = true;
            seed_nodes[edge.sink.0] = true;
        }
    }

    let forward = bfs_distance(&internal, &seed_nodes);
    let backward = bfs_distance(&reverse_internal, &seed_nodes);

    let mut scores = vec![0i64; dag.nodes.len()];
    for node in 0..dag.nodes.len() {
        let forward_distance = forward[node].unwrap_or(SENTINEL_DISTANCE);
        let backward_distance = backward[node].unwrap_or(SENTINEL_DISTANCE);
        let distance_sum = forward_distance.saturating_add(backward_distance);
        scores[node] = incident[node]
            .checked_mul(RECURRENCE_WEIGHT)
            .and_then(|base| {
                base.checked_sub(
                    i64::try_from(distance_sum)
                        .unwrap_or(i64::MAX)
                        .min(RECURRENCE_WEIGHT),
                )
            })
            .ok_or(ModuloScheduleError::InvalidModel)?;
    }
    Ok(scores)
}

fn bfs_distance(adjacency: &[Vec<usize>], seeds: &[bool]) -> Vec<Option<usize>> {
    let mut distance = vec![None; adjacency.len()];
    let mut queue = VecDeque::new();
    for (node, is_seed) in seeds.iter().enumerate() {
        if *is_seed {
            distance[node] = Some(0);
            queue.push_back(node);
        }
    }
    while let Some(node) = queue.pop_front() {
        let next_distance = distance[node].unwrap_or(0usize).saturating_add(1);
        for &next in &adjacency[node] {
            if distance[next].is_none() {
                distance[next] = Some(next_distance);
                queue.push_back(next);
            }
        }
    }
    distance
}

#[cfg(test)]
mod tests {
    use super::super::MachineReg;
    use super::super::sched_model::{InstructionSchedClass, RiscvSchedResource};
    use super::super::schedule_dag::{SchedEdgeKind, SchedNodeId};
    use super::*;

    fn class() -> InstructionSchedClass {
        InstructionSchedClass::single_resource(1, 1, RiscvSchedResource::Integer, 1)
    }

    fn node(index: usize) -> super::super::schedule_dag::SchedNode {
        super::super::schedule_dag::SchedNode {
            id: SchedNodeId(index),
            original_index: index,
            class: class(),
        }
    }

    fn edge(source: usize, sink: usize, distance: u32) -> SchedEdge {
        SchedEdge {
            source: SchedNodeId(source),
            sink: SchedNodeId(sink),
            kind: SchedEdgeKind::Data,
            latency: 1,
            iteration_distance: distance,
            reason: super::super::schedule_dag::SchedEdgeReason::Register(MachineReg::virt(
                super::super::MachineVRegId::from_raw(0),
            )),
        }
    }

    #[test]
    fn tarjan_finds_loop_component() {
        let dag = ScheduleDag {
            nodes: vec![node(0), node(1), node(2), node(3)],
            edges: vec![edge(0, 1, 1), edge(1, 2, 1), edge(2, 0, 1), edge(2, 3, 0)],
            is_loop: true,
        };
        let analysis = SwingAnalysis::new(&dag, 1).expect("analysis");
        assert_eq!(analysis.node_to_scc[0], analysis.node_to_scc[1]);
        assert_eq!(analysis.node_to_scc[1], analysis.node_to_scc[2]);
        assert_ne!(analysis.node_to_scc[2], analysis.node_to_scc[3]);
    }

    #[test]
    fn swing_scheduler_returns_multiple_verified_schedules() {
        let dag = ScheduleDag {
            nodes: vec![node(0), node(1)],
            edges: Vec::new(),
            is_loop: true,
        };
        let model = MachineSchedModel::calibrated_for_test(2);
        let schedules =
            find_swing_modulo_schedules(&dag, &model, 1, ModuloSearchBudget { max_states: 64 })
                .expect("schedules");
        assert!(schedules.len() >= 2);
        assert_ne!(schedules[0].cycles, schedules[1].cycles);
        for schedule in &schedules {
            schedule.verify(&dag, &model).expect("verified schedule");
        }
    }

    #[test]
    fn asap_and_alap_bounds_are_consistent() {
        let dag = ScheduleDag {
            nodes: vec![node(0), node(1)],
            edges: vec![edge(0, 1, 0)],
            is_loop: true,
        };
        let analysis = SwingAnalysis::new(&dag, 1).expect("analysis");
        assert!(analysis.nodes[0].asap <= analysis.nodes[0].alap);
        assert!(analysis.nodes[1].asap <= analysis.nodes[1].alap);
        assert!(analysis.nodes[1].mobility >= 0);
    }
}
