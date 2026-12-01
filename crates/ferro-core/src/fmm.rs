//! Fast multipole method for point-dipole interactions in open space.
//!
//! Cartesian Taylor expansions (see `multi.rs`) on an adaptive octree.
//! Pipeline:
//!
//! 1. build: breadth-first octree, so every level is a contiguous node range.
//! 2. upward: P2M at leaves, M2M toward the root, one level at a time.
//! 3. walk: symmetric dual-tree traversal (Dehnen 2002). A cell pair is "far"
//!    when (r_A + r_B) < theta * |c_A - c_B|; otherwise the larger cell is split.
//!    Produces interaction lists grouped by target.
//! 4. M2L: each node sums the expansions of its far sources.
//! 5. L2L: local expansions pushed down, one level at a time.
//! 6. eval: each particle gets L2P from its leaf plus a direct sum over near leaves.
//!
//! Steps 2 and 4-6 run in parallel (see `par.rs`); each task writes only its
//! own node or particle, so the result doesn't depend on the thread count.
use crate::multi::{Multi, NONE};
use crate::{pair, par};
use glam::DVec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FmmParams {
    /// Expansion order p (forces are accurate to roughly order p - 2).
    pub order: usize,
    /// Opening angle: smaller is more accurate and slower.
    pub theta: f64,
    /// Max particles per leaf.
    pub leaf_size: usize,
}

impl Default for FmmParams {
    fn default() -> Self {
        FmmParams { order: 5, theta: 0.7, leaf_size: 16 }
    }
}

/// Dipole forces, torques and total energy for all particles.
#[derive(Clone, Debug, Default)]
pub struct DipoleResult {
    pub force: Vec<DVec3>,
    pub torque: Vec<DVec3>,
    pub energy: f64,
}

impl DipoleResult {
    fn zeros(n: usize) -> Self {
        DipoleResult { force: vec![DVec3::ZERO; n], torque: vec![DVec3::ZERO; n], energy: 0.0 }
    }

    /// Assemble from per-particle (force, torque, energy share) tuples.
    fn from_parts(parts: Vec<(DVec3, DVec3, f64)>) -> Self {
        let mut out = DipoleResult::zeros(parts.len());
        for (i, (f, t, e)) in parts.into_iter().enumerate() {
            out.force[i] = f;
            out.torque[i] = t;
            out.energy += e;
        }
        out
    }
}

/// O(N^2) reference sum over all pairs (no cutoff, open boundaries).
pub fn dipole_direct(pos: &[DVec3], m: &[DVec3]) -> DipoleResult {
    let n = pos.len();
    if par::PARALLEL {
        // Each particle sums over all others: twice the arithmetic of the
        // pairwise loop below, but every thread writes only its own particle.
        return DipoleResult::from_parts(par::map_range(n, |i| {
            let (mut f, mut t, mut e) = (DVec3::ZERO, DVec3::ZERO, 0.0);
            for j in 0..n {
                if j != i {
                    let p = pair::dipole(pos[i] - pos[j], m[i], m[j]);
                    f += p.f_i;
                    t += p.t_i;
                    e += 0.5 * p.energy;
                }
            }
            (f, t, e)
        }));
    }
    let mut out = DipoleResult::zeros(n);
    for i in 0..n {
        for j in i + 1..n {
            let p = pair::dipole(pos[i] - pos[j], m[i], m[j]);
            out.force[i] += p.f_i;
            out.force[j] -= p.f_i;
            out.torque[i] += p.t_i;
            out.torque[j] += p.t_j;
            out.energy += p.energy;
        }
    }
    out
}

#[derive(Clone, Debug)]
struct Node {
    center: DVec3,
    half: f64,
    rmax: f64,
    start: usize,
    end: usize,
    first_child: u32,
    n_children: u8,
    parent: u32,
}

impl Node {
    fn is_leaf(&self) -> bool {
        self.n_children == 0
    }
    fn count(&self) -> usize {
        self.end - self.start
    }
    fn children(&self) -> std::ops::Range<usize> {
        self.first_child as usize..self.first_child as usize + self.n_children as usize
    }
}

/// Lists grouped by target, compressed-row style: the entries for target t
/// are `src[start[t]..start[t + 1]]`.
#[derive(Default)]
struct Csr {
    start: Vec<usize>,
    src: Vec<u32>,
}

impl Csr {
    fn build(n: usize, pairs: &[(u32, u32)]) -> Self {
        let mut start = vec![0usize; n + 1];
        for &(t, _) in pairs {
            start[t as usize + 1] += 1;
        }
        for i in 0..n {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut src = vec![0u32; pairs.len()];
        for &(t, s) in pairs {
            src[fill[t as usize]] = s;
            fill[t as usize] += 1;
        }
        Csr { start, src }
    }
    fn of(&self, t: usize) -> &[u32] {
        &self.src[self.start[t]..self.start[t + 1]]
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FmmStats {
    pub nodes: usize,
    /// Far-field cell pairs (each handled in both directions).
    pub m2l: usize,
    /// Near-field particle pairs summed directly.
    pub p2p_pairs: usize,
}

/// Reusable FMM solver (keeps its tables and buffers between calls).
pub struct Fmm {
    pub params: FmmParams,
    multi: Multi,
    nodes: Vec<Node>,
    /// Node index ranges of each tree level (root first).
    levels: Vec<std::ops::Range<usize>>,
    /// Sorted order: sorted particle s is input particle perm[s].
    perm: Vec<usize>,
    pos: Vec<DVec3>,
    mom: Vec<DVec3>,
    leaf_of: Vec<u32>,
    q: Vec<f64>,
    l: Vec<f64>,
    m2l_list: Csr,
    p2p_list: Csr,
    pub stats: FmmStats,
}

impl Fmm {
    pub fn new(params: FmmParams) -> Self {
        Fmm {
            params,
            multi: Multi::new(params.order),
            nodes: vec![],
            levels: vec![],
            perm: vec![],
            pos: vec![],
            mom: vec![],
            leaf_of: vec![],
            q: vec![],
            l: vec![],
            m2l_list: Csr::default(),
            p2p_list: Csr::default(),
            stats: FmmStats::default(),
        }
    }

    pub fn evaluate(&mut self, pos: &[DVec3], m: &[DVec3]) -> DipoleResult {
        let n = pos.len();
        if n < 2 {
            return DipoleResult::zeros(n);
        }
        self.stats = FmmStats::default();
        self.build_tree(pos, m);
        self.upward();
        self.walk();
        self.m2l();
        self.l2l();
        let mut sorted = self.evaluate_particles();
        if !par::PARALLEL {
            self.near_field_pairwise(&mut sorted);
        }
        // Back to input order.
        let mut out = DipoleResult::zeros(n);
        for (s, (f, t, e)) in sorted.into_iter().enumerate() {
            out.force[self.perm[s]] = f;
            out.torque[self.perm[s]] = t;
            out.energy += e;
        }
        self.stats.nodes = self.nodes.len();
        out
    }

    /// Breadth-first octree: children of a node are contiguous and every
    /// level is a contiguous index range.
    fn build_tree(&mut self, pos: &[DVec3], m: &[DVec3]) {
        let n = pos.len();
        let (mut lo, mut hi) = (pos[0], pos[0]);
        for &p in pos {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let center = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo).max_element() * (1.0 + 1e-9) + 1e-12;
        self.perm = (0..n).collect();
        self.nodes.clear();
        self.nodes.push(Node { center, half, rmax: 0.0, start: 0, end: n, first_child: NONE, n_children: 0, parent: NONE });
        self.levels = std::iter::once(0..1).collect();
        let mut buckets: [Vec<usize>; 8] = Default::default();
        let mut level_start = 0;
        loop {
            let level_end = self.nodes.len();
            for ni in level_start..level_end {
                let nd = self.nodes[ni].clone();
                if nd.count() <= self.params.leaf_size || nd.half < 1e-9 {
                    continue;
                }
                buckets.iter_mut().for_each(|b| b.clear());
                for &i in &self.perm[nd.start..nd.end] {
                    let p = pos[i];
                    let o = ((p.x >= nd.center.x) as usize) << 2 | ((p.y >= nd.center.y) as usize) << 1 | (p.z >= nd.center.z) as usize;
                    buckets[o].push(i);
                }
                let first = self.nodes.len() as u32;
                let mut off = nd.start;
                for (o, b) in buckets.iter().enumerate() {
                    if b.is_empty() {
                        continue;
                    }
                    self.perm[off..off + b.len()].copy_from_slice(b);
                    let h = 0.5 * nd.half;
                    let sign = |bit: usize| if o & bit != 0 { h } else { -h };
                    let c = nd.center + DVec3::new(sign(4), sign(2), sign(1));
                    self.nodes.push(Node { center: c, half: h, rmax: 0.0, start: off, end: off + b.len(), first_child: NONE, n_children: 0, parent: ni as u32 });
                    off += b.len();
                }
                self.nodes[ni].first_child = first;
                self.nodes[ni].n_children = (self.nodes.len() as u32 - first) as u8;
            }
            if self.nodes.len() == level_end {
                break;
            }
            self.levels.push(level_end..self.nodes.len());
            level_start = level_end;
        }
        self.pos = self.perm.iter().map(|&i| pos[i]).collect();
        self.mom = self.perm.iter().map(|&i| m[i]).collect();
        self.leaf_of = vec![0; n];
        for (ni, nd) in self.nodes.iter_mut().enumerate() {
            nd.rmax = self.pos[nd.start..nd.end].iter().map(|p| (*p - nd.center).length()).fold(0.0, f64::max);
            if nd.is_leaf() {
                self.leaf_of[nd.start..nd.end].iter_mut().for_each(|x| *x = ni as u32);
            }
        }
    }

    /// P2M at the leaves and M2M toward the root, deepest level first. Each
    /// level is one parallel loop; a node reads only its (deeper) children.
    fn upward(&mut self) {
        let nt = self.multi.len();
        let Fmm { multi, nodes, levels, pos, mom, q, .. } = self;
        q.clear();
        q.resize(nodes.len() * nt, 0.0);
        for lv in levels.iter().rev() {
            let (front, deeper) = q.split_at_mut(lv.end * nt);
            let base = lv.start;
            let deeper = &*deeper;
            par::for_each_chunk_mut(&mut front[lv.start * nt..], nt, |k, qn| {
                let nd = &nodes[base + k];
                let mut mono = vec![0.0; nt];
                if nd.is_leaf() {
                    for s in nd.start..nd.end {
                        multi.scaled_monomials(pos[s] - nd.center, &mut mono);
                        let mk = mom[s];
                        for b in 1..nt {
                            let d = multi.down1[b];
                            for k in 0..3 {
                                if d[k] != NONE {
                                    qn[b] += mk[k] * mono[d[k] as usize];
                                }
                            }
                        }
                    }
                } else {
                    for c in nd.children() {
                        multi.scaled_monomials(nodes[c].center - nd.center, &mut mono);
                        let qc = &deeper[(c - lv.end) * nt..(c - lv.end + 1) * nt];
                        for &(lo, hi, d) in &multi.shift {
                            qn[hi as usize] += qc[lo as usize] * mono[d as usize];
                        }
                    }
                }
            });
        }
    }

    /// Dual-tree traversal; fills the M2L and P2P lists (both directions).
    fn walk(&mut self) {
        let mut m2l = vec![];
        let mut p2p = vec![];
        self.interact(0, 0, &mut m2l, &mut p2p);
        let nn = self.nodes.len();
        self.m2l_list = Csr::build(nn, &m2l);
        self.p2p_list = Csr::build(nn, &p2p);
    }

    fn interact(&mut self, a: usize, b: usize, m2l: &mut Vec<(u32, u32)>, p2p: &mut Vec<(u32, u32)>) {
        let (na, nb) = (&self.nodes[a], &self.nodes[b]);
        if a == b {
            if na.is_leaf() {
                p2p.push((a as u32, a as u32));
                self.stats.p2p_pairs += na.count() * (na.count() - 1) / 2;
            } else {
                let ch: Vec<usize> = na.children().collect();
                for (k, &c1) in ch.iter().enumerate() {
                    for &c2 in &ch[k..] {
                        self.interact(c1, c2, m2l, p2p);
                    }
                }
            }
            return;
        }
        let dist = (na.center - nb.center).length();
        // Tiny leaf pairs are cheaper to sum directly than to expand.
        let small = na.is_leaf() && nb.is_leaf() && na.count() * nb.count() <= 2 * self.multi.len();
        if na.rmax + nb.rmax < self.params.theta * dist && !small {
            m2l.push((a as u32, b as u32));
            m2l.push((b as u32, a as u32));
            self.stats.m2l += 1;
        } else if na.is_leaf() && nb.is_leaf() {
            p2p.push((a as u32, b as u32));
            p2p.push((b as u32, a as u32));
            self.stats.p2p_pairs += na.count() * nb.count();
        } else if !na.is_leaf() && (nb.is_leaf() || na.rmax >= nb.rmax) {
            for c in na.children() {
                self.interact(c, b, m2l, p2p);
            }
        } else {
            for c in nb.children() {
                self.interact(a, c, m2l, p2p);
            }
        }
    }

    /// Every node gathers the far field of its M2L sources (one task per node).
    fn m2l(&mut self) {
        let nt = self.multi.len();
        let Fmm { multi, nodes, q, l, m2l_list, .. } = self;
        l.clear();
        l.resize(nodes.len() * nt, 0.0);
        par::for_each_chunk_mut(l, nt, |t, lt| {
            let srcs = m2l_list.of(t);
            if srcs.is_empty() {
                return;
            }
            let mut a = vec![0.0; nt];
            for &s in srcs {
                let s = s as usize;
                multi.taylor_inv_r(nodes[t].center - nodes[s].center, &mut a);
                let qs = &q[s * nt..(s + 1) * nt];
                for &(al, be, ab, c, _) in &multi.m2l {
                    lt[al as usize] += c * a[ab as usize] * qs[be as usize];
                }
            }
        });
    }

    /// Push local expansions down, one level at a time (parents first).
    fn l2l(&mut self) {
        let nt = self.multi.len();
        let Fmm { multi, nodes, levels, l, .. } = self;
        for lv in levels.iter().skip(1) {
            let (above, here) = l.split_at_mut(lv.start * nt);
            let above = &*above;
            let base = lv.start;
            par::for_each_chunk_mut(&mut here[..lv.len() * nt], nt, |k, lc| {
                let ci = base + k;
                let parent = nodes[ci].parent as usize;
                let mut mono = vec![0.0; nt];
                multi.scaled_monomials(nodes[ci].center - nodes[parent].center, &mut mono);
                let lp = &above[parent * nt..(parent + 1) * nt];
                for &(lo, hi, d) in &multi.shift {
                    lc[lo as usize] += lp[hi as usize] * mono[d as usize];
                }
            });
        }
    }

    /// Single-threaded near field: each leaf pair once, using Newton's third
    /// law (half the work of the per-particle version).
    fn near_field_pairwise(&self, out: &mut [(DVec3, DVec3, f64)]) {
        let mut add = |i: usize, j: usize| {
            let r = self.pos[i] - self.pos[j];
            if r.length_squared() == 0.0 {
                return;
            }
            let p = pair::dipole(r, self.mom[i], self.mom[j]);
            out[i].0 += p.f_i;
            out[j].0 -= p.f_i;
            out[i].1 += p.t_i;
            out[j].1 += p.t_j;
            out[i].2 += p.energy;
        };
        for t in 0..self.nodes.len() {
            let nt = &self.nodes[t];
            for &src in self.p2p_list.of(t) {
                let src = src as usize;
                if src < t {
                    continue; // each leaf pair once
                }
                let ns = &self.nodes[src];
                for i in nt.start..nt.end {
                    let j0 = if src == t { i + 1 } else { ns.start };
                    for j in j0..ns.end {
                        add(i, j);
                    }
                }
            }
        }
    }

    /// Per particle (sorted order): far field from its leaf's local expansion,
    /// plus (threaded build) the direct sum over its near-field leaves.
    /// Returns (force, torque, energy share); pair energies are split half
    /// to each particle in the threaded build, whole to i in the serial one.
    fn evaluate_particles(&self) -> Vec<(DVec3, DVec3, f64)> {
        let nt = self.multi.len();
        par::map_range(self.pos.len(), |s| {
            let leaf = self.leaf_of[s] as usize;
            let nd = &self.nodes[leaf];
            let (ps, ms) = (self.pos[s], self.mom[s]);
            let (mut f, mut t, mut e) = (DVec3::ZERO, DVec3::ZERO, 0.0);
            // Far field: grad phi and Hessian at the particle (L2P).
            let mut mono = vec![0.0; nt];
            self.multi.scaled_monomials(ps - nd.center, &mut mono);
            let lo = &self.l[leaf * nt..(leaf + 1) * nt];
            let mut grad = DVec3::ZERO;
            let mut hess = [[0.0f64; 3]; 3];
            for a in 1..nt {
                let la = lo[a];
                if la == 0.0 {
                    continue;
                }
                let d1 = self.multi.down1[a];
                for k in 0..3 {
                    if d1[k] == NONE {
                        continue;
                    }
                    grad[k] += la * mono[d1[k] as usize];
                    let d2 = self.multi.down1[d1[k] as usize];
                    for j in k..3 {
                        if d2[j] != NONE {
                            hess[k][j] += la * mono[d2[j] as usize];
                        }
                    }
                }
            }
            let h = glam::DMat3::from_cols(
                DVec3::new(hess[0][0], hess[0][1], hess[0][2]),
                DVec3::new(hess[0][1], hess[1][1], hess[1][2]),
                DVec3::new(hess[0][2], hess[1][2], hess[2][2]),
            );
            // phi = magnetic scalar potential, B = -grad phi.
            f -= h * ms;
            t -= ms.cross(grad);
            e += 0.5 * ms.dot(grad);
            // Near field (threaded build; the serial build does it pairwise below).
            if !par::PARALLEL {
                return (f, t, e);
            }
            for &src in self.p2p_list.of(leaf) {
                let sn = &self.nodes[src as usize];
                for j in sn.start..sn.end {
                    let r = ps - self.pos[j];
                    if j == s || r.length_squared() == 0.0 {
                        continue; // self, or coincident points (would be NaN)
                    }
                    let p = pair::dipole(r, ms, self.mom[j]);
                    f += p.f_i;
                    t += p.t_i;
                    e += 0.5 * p.energy;
                }
            }
            (f, t, e)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn rel_err(a: &[DVec3], b: &[DVec3]) -> f64 {
        let num: f64 = a.iter().zip(b).map(|(x, y)| (*x - *y).length_squared()).sum();
        let den: f64 = b.iter().map(|y| y.length_squared()).sum();
        (num / den).sqrt()
    }

    fn setup(n: usize, seed: u64) -> (Vec<DVec3>, Vec<DVec3>) {
        let mut rng = Rng::new(seed);
        let pos = (0..n).map(|_| 10.0 * DVec3::new(rng.uniform(), rng.uniform(), rng.uniform())).collect();
        let m = (0..n).map(|_| 1.7 * rng.unit_vector()).collect();
        (pos, m)
    }

    #[test]
    fn fmm_matches_direct_sum() {
        let (pos, m) = setup(3000, 11);
        let reference = dipole_direct(&pos, &m);
        for (order, theta, tol) in [(4, 0.5, 2e-2), (8, 0.5, 2e-4), (12, 0.4, 2e-6)] {
            let mut f = Fmm::new(FmmParams { order, theta, leaf_size: 16 });
            let r = f.evaluate(&pos, &m);
            let ef = rel_err(&r.force, &reference.force);
            let et = rel_err(&r.torque, &reference.torque);
            let ee = ((r.energy - reference.energy) / reference.energy).abs();
            eprintln!("p={order} theta={theta}: force {ef:.2e} torque {et:.2e} energy {ee:.2e} {:?}", f.stats);
            assert!(ef < tol && et < tol && ee < tol, "p={order}: {ef} {et} {ee}");
        }
    }

    #[test]
    fn tiny_inputs() {
        let mut f = Fmm::new(FmmParams::default());
        assert_eq!(f.evaluate(&[], &[]).force.len(), 0);
        let r = f.evaluate(&[DVec3::ZERO], &[DVec3::Z]);
        assert_eq!((r.force[0], r.energy), (DVec3::ZERO, 0.0));
        // Two particles: a single leaf, so exactly the pair formula.
        let pos = [DVec3::ZERO, DVec3::new(0.0, 0.0, 2.0)];
        let m = [DVec3::Z, DVec3::Z];
        let r = f.evaluate(&pos, &m);
        assert!((r.energy + 0.25).abs() < 1e-14);
    }

    #[test]
    fn coincident_points_do_not_produce_nan() {
        let pos = vec![DVec3::new(1.0, 1.0, 1.0); 50];
        let m = vec![DVec3::X; 50];
        let r = Fmm::new(FmmParams::default()).evaluate(&pos, &m);
        assert!(r.energy.is_finite() && r.force.iter().all(|f| f.is_finite()));
    }

    #[test]
    fn net_force_vanishes_and_is_translation_invariant() {
        let (pos, m) = setup(2000, 5);
        let mut f = Fmm::new(FmmParams::default());
        let a = f.evaluate(&pos, &m);
        let scale = a.force.iter().map(|x| x.length()).sum::<f64>();
        assert!(a.force.iter().copied().sum::<DVec3>().length() < 1e-4 * scale);
        let shifted: Vec<DVec3> = pos.iter().map(|p| *p + DVec3::new(123.4, -56.7, 8.9)).collect();
        let b = f.evaluate(&shifted, &m);
        assert!(rel_err(&b.force, &a.force) < 1e-6);
        assert!(((b.energy - a.energy) / a.energy).abs() < 1e-6);
    }

    #[test]
    fn error_drops_with_order() {
        let (pos, m) = setup(4000, 9);
        let d = dipole_direct(&pos, &m);
        let err = |order| {
            let r = Fmm::new(FmmParams { order, theta: 0.7, leaf_size: 16 }).evaluate(&pos, &m);
            rel_err(&r.torque, &d.torque)
        };
        let (e3, e6, e10) = (err(3), err(6), err(10));
        assert!(e6 < e3 && e10 < e6, "{e3} {e6} {e10}");
    }

    #[test]
    fn clustered_distribution() {
        // Strongly non-uniform input exercises the adaptive tree.
        let mut rng = Rng::new(21);
        let mut pos = vec![];
        for c in [DVec3::ZERO, DVec3::new(30.0, 0.0, 0.0), DVec3::new(0.0, 0.0, 60.0)] {
            for _ in 0..700 {
                pos.push(c + 2.0 * rng.normal3());
            }
        }
        let m: Vec<DVec3> = (0..pos.len()).map(|_| rng.unit_vector()).collect();
        let d = dipole_direct(&pos, &m);
        let r = Fmm::new(FmmParams::default()).evaluate(&pos, &m);
        assert!(rel_err(&r.torque, &d.torque) < 1e-3);
        assert!(rel_err(&r.force, &d.force) < 1e-3);
    }
}
