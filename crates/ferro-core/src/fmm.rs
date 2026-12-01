//! Fast multipole method for point-dipole interactions in open space.
//!
//! Cartesian Taylor expansions (see `multi.rs`) on an adaptive octree, with a
//! Dehnen-style symmetric dual-tree walk: a pair of cells interacts through
//! one M2L (both directions) when (r_A + r_B) < theta * |c_A - c_B|, otherwise
//! the larger cell is split; leaf-leaf pairs are summed directly (P2P).
//! Cost is O(N) for fixed order and theta.
use crate::multi::{Multi, NONE};
use crate::pair;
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
}

/// O(N^2) reference sum over all pairs (no cutoff, open boundaries).
pub fn dipole_direct(pos: &[DVec3], m: &[DVec3]) -> DipoleResult {
    let n = pos.len();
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
}

impl Node {
    fn is_leaf(&self) -> bool {
        self.n_children == 0
    }
    fn count(&self) -> usize {
        self.end - self.start
    }
}

/// Reusable FMM solver (keeps its tables and buffers between calls).
pub struct Fmm {
    pub params: FmmParams,
    multi: Multi,
    nodes: Vec<Node>,
    perm: Vec<usize>,
    pos: Vec<DVec3>, // sorted copies
    mom: Vec<DVec3>,
    q: Vec<f64>,     // multipoles, nodes x nterms
    l: Vec<f64>,     // locals, nodes x nterms
    scratch_a: Vec<f64>,
    // Per sorted particle near-field results.
    force: Vec<DVec3>,
    torque: Vec<DVec3>,
    near_energy: f64,
    /// Counters from the last evaluation (for diagnostics).
    pub stats: FmmStats,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FmmStats {
    pub nodes: usize,
    pub m2l: usize,
    pub p2p_pairs: usize,
}

impl Fmm {
    pub fn new(params: FmmParams) -> Self {
        let multi = Multi::new(params.order);
        let nt = multi.len();
        Fmm {
            params,
            multi,
            nodes: vec![],
            perm: vec![],
            pos: vec![],
            mom: vec![],
            q: vec![],
            l: vec![],
            scratch_a: vec![0.0; nt],
            force: vec![],
            torque: vec![],
            near_energy: 0.0,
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
        self.l = vec![0.0; self.nodes.len() * self.multi.len()];
        self.near_energy = 0.0;
        self.force = vec![DVec3::ZERO; n];
        self.torque = vec![DVec3::ZERO; n];
        self.interact(0, 0);
        let far_energy = self.downward();
        let mut out = DipoleResult::zeros(n);
        for (s, &i) in self.perm.iter().enumerate() {
            out.force[i] = self.force[s];
            out.torque[i] = self.torque[s];
        }
        out.energy = self.near_energy + far_energy;
        self.stats.nodes = self.nodes.len();
        out
    }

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
        self.nodes.push(Node { center, half, rmax: 0.0, start: 0, end: n, first_child: NONE, n_children: 0 });
        let mut stack = vec![0usize];
        let mut buckets: [Vec<usize>; 8] = Default::default();
        while let Some(ni) = stack.pop() {
            let nd = self.nodes[ni].clone();
            if nd.count() <= self.params.leaf_size || nd.half < 1e-9 {
                continue;
            }
            for b in buckets.iter_mut() {
                b.clear();
            }
            for &i in &self.perm[nd.start..nd.end] {
                let p = pos[i];
                let o = ((p.x >= nd.center.x) as usize) << 2 | ((p.y >= nd.center.y) as usize) << 1 | (p.z >= nd.center.z) as usize;
                buckets[o].push(i);
            }
            let first = self.nodes.len() as u32;
            let mut off = nd.start;
            let mut nc = 0u8;
            for (o, b) in buckets.iter().enumerate() {
                if b.is_empty() {
                    continue;
                }
                self.perm[off..off + b.len()].copy_from_slice(b);
                let h = 0.5 * nd.half;
                let c = nd.center
                    + DVec3::new(
                        if o & 4 != 0 { h } else { -h },
                        if o & 2 != 0 { h } else { -h },
                        if o & 1 != 0 { h } else { -h },
                    );
                self.nodes.push(Node { center: c, half: h, rmax: 0.0, start: off, end: off + b.len(), first_child: NONE, n_children: 0 });
                off += b.len();
                nc += 1;
            }
            self.nodes[ni].first_child = first;
            self.nodes[ni].n_children = nc;
            for c in 0..nc as usize {
                stack.push(first as usize + c);
            }
        }
        self.pos = self.perm.iter().map(|&i| pos[i]).collect();
        self.mom = self.perm.iter().map(|&i| m[i]).collect();
        for nd in self.nodes.iter_mut() {
            nd.rmax = self.pos[nd.start..nd.end].iter().map(|p| (*p - nd.center).length()).fold(0.0, f64::max);
        }
    }

    fn upward(&mut self) {
        let nt = self.multi.len();
        self.q = vec![0.0; self.nodes.len() * nt];
        let mut mono = vec![0.0; nt];
        // Children always have larger indices than their parent.
        for ni in (0..self.nodes.len()).rev() {
            let nd = &self.nodes[ni];
            let q = &mut self.q[ni * nt..(ni + 1) * nt];
            if nd.is_leaf() {
                for s in nd.start..nd.end {
                    self.multi.scaled_monomials(self.pos[s] - nd.center, &mut mono);
                    let mk = self.mom[s];
                    for b in 1..nt {
                        let d = self.multi.down1[b];
                        let mut acc = 0.0;
                        for k in 0..3 {
                            if d[k] != NONE {
                                acc += mk[k] * mono[d[k] as usize];
                            }
                        }
                        q[b] += acc;
                    }
                }
            } else {
                for c in 0..nd.n_children as usize {
                    let ci = nd.first_child as usize + c;
                    self.multi.scaled_monomials(self.nodes[ci].center - nd.center, &mut mono);
                    let (parent, child) = self.q.split_at_mut(ci * nt);
                    let qp = &mut parent[ni * nt..(ni + 1) * nt];
                    let qc = &child[..nt];
                    for &(lo, hi, d) in &self.multi.shift {
                        qp[hi as usize] += qc[lo as usize] * mono[d as usize];
                    }
                }
            }
        }
    }

    fn children(&self, ni: usize) -> std::ops::Range<usize> {
        let nd = &self.nodes[ni];
        nd.first_child as usize..nd.first_child as usize + nd.n_children as usize
    }

    fn interact(&mut self, a: usize, b: usize) {
        if a == b {
            if self.nodes[a].is_leaf() {
                self.p2p_self(a);
            } else {
                let ch: Vec<usize> = self.children(a).collect();
                for (k, &c1) in ch.iter().enumerate() {
                    for &c2 in &ch[k..] {
                        self.interact(c1, c2);
                    }
                }
            }
            return;
        }
        let (na, nb) = (&self.nodes[a], &self.nodes[b]);
        let dist = (na.center - nb.center).length();
        let small = na.count() * nb.count() <= 2 * self.multi.len();
        if na.rmax + nb.rmax < self.params.theta * dist && !(small && na.is_leaf() && nb.is_leaf()) {
            self.m2l(a, b);
        } else if na.is_leaf() && nb.is_leaf() {
            self.p2p(a, b);
        } else if !na.is_leaf() && (nb.is_leaf() || na.rmax >= nb.rmax) {
            for c in self.children(a) {
                self.interact(c, b);
            }
        } else {
            for c in self.children(b) {
                self.interact(a, c);
            }
        }
    }

    fn m2l(&mut self, a: usize, b: usize) {
        self.stats.m2l += 1;
        let nt = self.multi.len();
        let x = self.nodes[b].center - self.nodes[a].center; // target b, source a
        self.multi.taylor_inv_r(x, &mut self.scratch_a);
        let ta = &self.scratch_a;
        let (qa, qb) = (a * nt, b * nt);
        for &(al, be, ab, c, sab) in &self.multi.m2l {
            let t = c * ta[ab as usize];
            self.l[b * nt + al as usize] += t * self.q[qa + be as usize];
            self.l[a * nt + al as usize] += sab * t * self.q[qb + be as usize];
        }
    }

    fn p2p_self(&mut self, a: usize) {
        let (s, e) = (self.nodes[a].start, self.nodes[a].end);
        for i in s..e {
            for j in i + 1..e {
                self.p2p_one(i, j);
            }
        }
    }

    fn p2p(&mut self, a: usize, b: usize) {
        let (sa, ea) = (self.nodes[a].start, self.nodes[a].end);
        let (sb, eb) = (self.nodes[b].start, self.nodes[b].end);
        for i in sa..ea {
            for j in sb..eb {
                self.p2p_one(i, j);
            }
        }
    }

    #[inline]
    fn p2p_one(&mut self, i: usize, j: usize) {
        let r = self.pos[i] - self.pos[j];
        if r.length_squared() == 0.0 {
            return; // coincident points: skip rather than produce NaN
        }
        self.stats.p2p_pairs += 1;
        let p = pair::dipole(r, self.mom[i], self.mom[j]);
        self.force[i] += p.f_i;
        self.force[j] -= p.f_i;
        self.torque[i] += p.t_i;
        self.torque[j] += p.t_j;
        self.near_energy += p.energy;
    }

    /// L2L down the tree and L2P at the leaves. Returns the far-field energy.
    fn downward(&mut self) -> f64 {
        let nt = self.multi.len();
        let mut mono = vec![0.0; nt];
        let mut energy = 0.0;
        for ni in 0..self.nodes.len() {
            let nd = self.nodes[ni].clone();
            if nd.is_leaf() {
                for s in nd.start..nd.end {
                    self.multi.scaled_monomials(self.pos[s] - nd.center, &mut mono);
                    let lo = &self.l[ni * nt..(ni + 1) * nt];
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
                            for l in k..3 {
                                if d2[l] != NONE {
                                    hess[k][l] += la * mono[d2[l] as usize];
                                }
                            }
                        }
                    }
                    // Off-diagonal entries were reached once via (k, l) with k <= l.
                    let h = glam::DMat3::from_cols(
                        DVec3::new(hess[0][0], hess[0][1], hess[0][2]),
                        DVec3::new(hess[0][1], hess[1][1], hess[1][2]),
                        DVec3::new(hess[0][2], hess[1][2], hess[2][2]),
                    );
                    let m = self.mom[s];
                    // phi = magnetic scalar potential, B = -grad phi
                    self.force[s] -= h * m;
                    self.torque[s] -= m.cross(grad);
                    energy += 0.5 * m.dot(grad);
                }
            } else {
                for c in self.children(ni) {
                    self.multi.scaled_monomials(self.nodes[c].center - nd.center, &mut mono);
                    let (parent, child) = self.l.split_at_mut(c * nt);
                    let lp = &parent[ni * nt..(ni + 1) * nt];
                    let lc = &mut child[..nt];
                    for &(lo, hi, d) in &self.multi.shift {
                        lc[lo as usize] += lp[hi as usize] * mono[d as usize];
                    }
                }
            }
        }
        energy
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
