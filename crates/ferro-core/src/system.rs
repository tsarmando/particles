//! The simulation: state, force evaluation and the BAOAB Langevin integrator.
//!
//! Reduced units: particle diameter sigma = 1, energy kT_ref = 1, mass = 1,
//! mu0/(4 pi) = 1. Each particle carries a dipole of magnitude sqrt(lambda),
//! where lambda = mu0 m^2 / (4 pi sigma^3 kT) is the dipolar coupling constant.
use crate::fmm::{dipole_direct, DipoleResult, Fmm, FmmParams};
use crate::geom::{for_each_neighbor, for_each_pair, Boundary, CellList, SimBox};
use crate::par;
use crate::pair::{self, Pair, WCA_CUT};
use crate::pme::{self, Pme, PmeParams};
use crate::rng::Rng;
use glam::{DQuat, DVec3};

pub const MASS: f64 = 1.0;
/// Moment of inertia of a uniform sphere with m = 1, diameter 1.
pub const INERTIA: f64 = 0.1;
/// Width of the smooth switch-off region for the truncated dipole interaction.
pub const SWITCH_WIDTH: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Solver {
    /// Dipoles truncated (smoothly) at `rc`, found with a cell list. Works with
    /// periodic boxes. O(N).
    Cutoff { rc: f64 },
    /// Exact O(N^2) sum over all pairs. Walls only.
    Direct,
    /// Fast multipole method. Walls only. O(N).
    Fmm(FmmParams),
    /// Full periodic dipolar Ewald sum: erfc-screened pairs within rc plus
    /// smooth particle-mesh Ewald for the rest. Periodic only. O(N log N).
    Pme(PmeParams),
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub n: usize,
    pub bx: SimBox,
    /// Dipolar coupling constant lambda.
    pub lambda: f64,
    /// Temperature (1 = the reference kT used to define lambda).
    pub kt: f64,
    /// Langevin friction for translation and rotation (0 = energy-conserving).
    pub gamma: f64,
    pub dt: f64,
    /// Uniform applied field H; Zeeman energy is -mu u.H.
    pub field: DVec3,
    pub solver: Solver,
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            n: 1000,
            bx: SimBox::cube(side_for_fraction(1000, 0.1), Boundary::Periodic),
            lambda: 3.0,
            kt: 1.0,
            gamma: 1.0,
            dt: 0.002,
            field: DVec3::ZERO,
            solver: Solver::Cutoff { rc: 4.0 },
            seed: 1,
        }
    }
}

/// Cube side giving volume fraction `phi` for `n` unit-diameter spheres.
pub fn side_for_fraction(n: usize, phi: f64) -> f64 {
    (n as f64 * std::f64::consts::PI / (6.0 * phi)).cbrt()
}

impl Params {
    // `!(x > 0.0)` is deliberate: it also rejects NaN.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn validate(&self) -> Result<(), String> {
        let l = self.bx.length();
        if self.n == 0 {
            return Err("need at least one particle".into());
        }
        if l.min_element() <= 0.0 {
            return Err("box upper bounds must exceed lower bounds".into());
        }
        if !(self.dt > 0.0) {
            return Err("dt must be positive".into());
        }
        if self.lambda < 0.0 || self.kt < 0.0 || self.gamma < 0.0 {
            return Err("lambda, kT and gamma must be non-negative".into());
        }
        match self.solver {
            Solver::Cutoff { rc } => {
                if !(rc > WCA_CUT) {
                    return Err(format!("cutoff must exceed {WCA_CUT:.3}"));
                }
                if self.bx.periodic() && rc > 0.5 * l.min_element() {
                    return Err("cutoff must be at most half the smallest box side".into());
                }
            }
            Solver::Direct | Solver::Fmm(_) => {
                if self.bx.periodic() {
                    return Err("direct and FMM solvers need --boundary walls (open-space sums)".into());
                }
            }
            Solver::Pme(pp) => {
                if !self.bx.periodic() {
                    return Err("the Ewald/PME solver needs a periodic box".into());
                }
                if !(pp.rc > WCA_CUT) || pp.rc > 0.5 * l.min_element() {
                    return Err("PME real-space cutoff must be in (1.12, half the smallest box side]".into());
                }
                if !(pp.tol > 0.0 && pp.tol < 0.1) {
                    return Err("PME tolerance must be in (0, 0.1)".into());
                }
                if !(4..=8).contains(&pp.order) {
                    return Err("PME spline order must be 4..=8".into());
                }
            }
        }
        // Lattice start needs room for n particles at spacing >= ~0.9.
        let usable = if self.bx.periodic() { l } else { l - DVec3::splat(1.0) };
        let m = (self.n as f64).cbrt().ceil();
        if (usable / m).min_element() < 0.85 {
            return Err(format!("box too small for {} particles", self.n));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Energies {
    pub kinetic: f64,
    pub rotational: f64,
    pub dipole: f64,
    pub wca: f64,
    pub field: f64,
}

impl Energies {
    pub fn potential(&self) -> f64 {
        self.dipole + self.wca + self.field
    }
    pub fn total(&self) -> f64 {
        self.kinetic + self.rotational + self.potential()
    }
}

pub struct System {
    pub params: Params,
    pub pos: Vec<DVec3>,
    pub vel: Vec<DVec3>,
    /// Unit dipole orientations.
    pub u: Vec<DVec3>,
    /// Angular velocities (kept perpendicular to u).
    pub omega: Vec<DVec3>,
    pub force: Vec<DVec3>,
    pub torque: Vec<DVec3>,
    pub steps: u64,
    energy: Energies,
    rng: Rng,
    fmm: Option<Fmm>,
    pme: Option<Pme>,
}

impl System {
    pub fn new(params: Params) -> Result<Self, String> {
        params.validate()?;
        let n = params.n;
        let mut rng = Rng::new(params.seed);
        let bx = params.bx;
        let margin = if bx.periodic() { DVec3::ZERO } else { DVec3::splat(0.5) };
        let lo = bx.lo + margin;
        let span = bx.length() - 2.0 * margin;
        let m = (n as f64).cbrt().ceil() as usize;
        let a = span / m as f64;
        // Fill a simple cubic lattice in random order so partial fills are uniform.
        let mut sites: Vec<usize> = (0..m * m * m).collect();
        for i in (1..sites.len()).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            sites.swap(i, j);
        }
        let pos: Vec<DVec3> = sites[..n]
            .iter()
            .map(|&s| {
                let c = DVec3::new((s % m) as f64, ((s / m) % m) as f64, (s / (m * m)) as f64);
                lo + (c + 0.5) * a
            })
            .collect();
        let u: Vec<DVec3> = (0..n).map(|_| rng.unit_vector()).collect();
        let sv = (params.kt / MASS).sqrt();
        let sw = (params.kt / INERTIA).sqrt();
        let mut vel: Vec<DVec3> = (0..n).map(|_| sv * rng.normal3()).collect();
        let vcm = vel.iter().copied().sum::<DVec3>() / n as f64;
        vel.iter_mut().for_each(|v| *v -= vcm);
        let omega = u
            .iter()
            .map(|&ui| {
                let w = sw * rng.normal3();
                w - w.dot(ui) * ui
            })
            .collect();
        let mut s = System {
            params,
            pos,
            vel,
            u,
            omega,
            force: vec![DVec3::ZERO; n],
            torque: vec![DVec3::ZERO; n],
            steps: 0,
            energy: Energies::default(),
            rng,
            fmm: None,
            pme: None,
        };
        s.compute_forces();
        Ok(s)
    }

    /// Change parameters that don't alter the particle count or box.
    pub fn update_params(&mut self, p: Params) -> Result<(), String> {
        if p.n != self.params.n {
            return Err("particle count can't change; create a new System".into());
        }
        p.validate()?;
        self.params = p;
        self.compute_forces();
        Ok(())
    }

    pub fn time(&self) -> f64 {
        self.steps as f64 * self.params.dt
    }

    pub fn energies(&self) -> Energies {
        let mut e = self.energy;
        e.kinetic = 0.5 * MASS * self.vel.iter().map(|v| v.length_squared()).sum::<f64>();
        e.rotational = 0.5 * INERTIA * self.omega.iter().map(|w| w.length_squared()).sum::<f64>();
        e
    }

    /// Mean dipole orientation (reduced magnetization, 0..1).
    pub fn magnetization(&self) -> DVec3 {
        self.u.iter().copied().sum::<DVec3>() / self.u.len() as f64
    }

    pub fn fmm_stats(&self) -> Option<crate::fmm::FmmStats> {
        self.fmm.as_ref().map(|f| f.stats)
    }

    pub fn compute_forces(&mut self) {
        let p = self.params;
        let n = p.n;
        let mu = p.lambda.sqrt();
        self.force.iter_mut().for_each(|f| *f = DVec3::ZERO);
        self.torque.iter_mut().for_each(|t| *t = DVec3::ZERO);
        let mut e = Energies::default();

        // Short-range part: WCA always, plus the pairwise dipole term of the
        // cutoff solver (switched) or of PME (erfc-screened real space).
        let pme_alpha = match p.solver {
            Solver::Pme(pp) => {
                if !matches!(&self.pme, Some(x) if x.matches(&pp, &p.bx)) {
                    self.pme = Some(Pme::new(pp, p.bx));
                }
                self.pme.as_ref().map(|x| x.alpha)
            }
            _ => None,
        };
        let kernel = match p.solver {
            _ if mu == 0.0 => ShortDipole::None,
            Solver::Cutoff { rc } => ShortDipole::Switched { rc },
            Solver::Pme(pp) => ShortDipole::EwaldReal { rc: pp.rc, alpha: pme_alpha.unwrap() },
            _ => ShortDipole::None,
        };
        let rcut = kernel.range().max(WCA_CUT);
        if par::PARALLEL {
            // One task per particle over its neighbors (each pair seen from
            // both sides): no shared writes, same result for any thread count.
            let (pos, u, bx) = (&self.pos, &self.u, &p.bx);
            let cl = CellList::new(pos, bx, rcut);
            let parts = par::map_range(n, |i| {
                let (mut f, mut t, mut ew, mut ed) = (DVec3::ZERO, DVec3::ZERO, 0.0, 0.0);
                for_each_neighbor(cl.as_ref(), i, pos, bx, rcut, |j, r| {
                    let (fw, w) = pair::wca(r, 1.0);
                    f += fw;
                    ew += 0.5 * w;
                    if let Some(d) = kernel.eval(r, mu * u[i], mu * u[j]) {
                        f += d.f_i;
                        t += d.t_i;
                        ed += 0.5 * d.energy;
                    }
                });
                (f, t, ew, ed)
            });
            for (i, (f, t, ew, ed)) in parts.into_iter().enumerate() {
                self.force[i] = f;
                self.torque[i] = t;
                e.wca += ew;
                e.dipole += ed;
            }
        } else {
            // Single thread: visit each pair once and apply Newton's third law.
            let (force, torque, u) = (&mut self.force, &mut self.torque, &self.u);
            for_each_pair(&self.pos, &p.bx, rcut, |i, j, r| {
                let (fw, ew) = pair::wca(r, 1.0);
                force[i] += fw;
                force[j] -= fw;
                e.wca += ew;
                if let Some(d) = kernel.eval(r, mu * u[i], mu * u[j]) {
                    force[i] += d.f_i;
                    force[j] -= d.f_i;
                    torque[i] += d.t_i;
                    torque[j] += d.t_j;
                    e.dipole += d.energy;
                }
            });
        }

        if p.bx.boundary == Boundary::Walls {
            for i in 0..n {
                for k in 0..3 {
                    let (f1, e1) = pair::wca_wall(self.pos[i][k] - p.bx.lo[k], 0.5);
                    let (f2, e2) = pair::wca_wall(p.bx.hi[k] - self.pos[i][k], 0.5);
                    self.force[i][k] += f1 - f2;
                    e.wca += e1 + e2;
                }
            }
        }

        // Long-range dipoles.
        if mu > 0.0 {
            let m: Vec<DVec3> = self.u.iter().map(|&ui| mu * ui).collect();
            let res: Option<DipoleResult> = match p.solver {
                Solver::Direct => Some(dipole_direct(&self.pos, &m)),
                Solver::Fmm(fp) => {
                    let reuse = matches!(&self.fmm, Some(f) if f.params.order == fp.order);
                    if !reuse {
                        self.fmm = Some(Fmm::new(fp));
                    }
                    let f = self.fmm.as_mut().unwrap();
                    f.params = fp;
                    Some(f.evaluate(&self.pos, &m))
                }
                Solver::Pme(_) => {
                    let pm = self.pme.as_ref().unwrap();
                    let mut r = pm.reciprocal(&self.pos, &m);
                    r.energy += pme::self_energy(&m, pm.alpha);
                    Some(r)
                }
                Solver::Cutoff { .. } => None,
            };
            if let Some(res) = res {
                for i in 0..n {
                    self.force[i] += res.force[i];
                    self.torque[i] += res.torque[i];
                }
                e.dipole += res.energy;
            }
        }

        if p.field != DVec3::ZERO && mu > 0.0 {
            for i in 0..n {
                let m = mu * self.u[i];
                self.torque[i] += m.cross(p.field);
                e.field -= m.dot(p.field);
            }
        }
        self.energy = e;
    }

    /// Advance one step with the BAOAB Langevin splitting (translation and
    /// rotation). With gamma = 0 this is velocity Verlet and conserves energy.
    pub fn step(&mut self) {
        let p = self.params;
        let h = p.dt;
        let thermo = p.gamma > 0.0;
        let c = (-p.gamma * h).exp();
        let sv = ((1.0 - c * c) * p.kt / MASS).sqrt();
        let sw = ((1.0 - c * c) * p.kt / INERTIA).sqrt();
        for i in 0..p.n {
            let ui = self.u[i];
            let mut v = self.vel[i] + 0.5 * h / MASS * self.force[i];
            let mut w = self.omega[i] + 0.5 * h / INERTIA * self.torque[i];
            w -= w.dot(ui) * ui;
            let mut r = self.pos[i] + 0.5 * h * v;
            let mut u = rotate(ui, w, 0.5 * h);
            if thermo {
                v = c * v + sv * self.rng.normal3();
                w = c * w + sw * self.rng.normal3();
            }
            w -= w.dot(u) * u;
            r += 0.5 * h * v;
            u = rotate(u, w, 0.5 * h).normalize();
            self.pos[i] = self.contain(r, &mut v);
            self.vel[i] = v;
            self.u[i] = u;
            self.omega[i] = w;
        }
        self.compute_forces();
        for i in 0..p.n {
            self.vel[i] += 0.5 * h / MASS * self.force[i];
            let w = self.omega[i] + 0.5 * h / INERTIA * self.torque[i];
            self.omega[i] = w - w.dot(self.u[i]) * self.u[i];
        }
        self.steps += 1;
    }

    pub fn run(&mut self, n: usize) {
        for _ in 0..n {
            self.step();
        }
    }

    fn contain(&self, r: DVec3, v: &mut DVec3) -> DVec3 {
        let bx = &self.params.bx;
        if bx.periodic() {
            return bx.wrap(r);
        }
        // Walls are soft; this only catches particles kicked straight through.
        let mut r = r;
        for k in 0..3 {
            if r[k] < bx.lo[k] {
                r[k] = 2.0 * bx.lo[k] - r[k];
                v[k] = v[k].abs();
            } else if r[k] > bx.hi[k] {
                r[k] = 2.0 * bx.hi[k] - r[k];
                v[k] = -v[k].abs();
            }
        }
        r.clamp(bx.lo, bx.hi)
    }
}

/// Pairwise dipole term evaluated in the short-range (cell list) loop.
#[derive(Clone, Copy)]
enum ShortDipole {
    None,
    /// Bare interaction, smoothly switched off at rc (cutoff solver).
    Switched { rc: f64 },
    /// erfc-screened real-space Ewald term (PME solver).
    EwaldReal { rc: f64, alpha: f64 },
}

impl ShortDipole {
    fn range(&self) -> f64 {
        match *self {
            ShortDipole::None => 0.0,
            ShortDipole::Switched { rc } | ShortDipole::EwaldReal { rc, .. } => rc,
        }
    }

    #[inline]
    fn eval(&self, r: DVec3, mi: DVec3, mj: DVec3) -> Option<Pair> {
        match *self {
            ShortDipole::None => None,
            ShortDipole::Switched { rc } => Some(pair::switched(pair::dipole(r, mi, mj), r, rc, SWITCH_WIDTH)),
            ShortDipole::EwaldReal { rc, alpha } => {
                (r.length_squared() < rc * rc).then(|| pair::dipole_ewald_real(r, mi, mj, alpha))
            }
        }
    }
}

/// Rotate u about axis w by angle |w| t.
fn rotate(u: DVec3, w: DVec3, t: f64) -> DVec3 {
    let wn = w.length();
    if wn * t < 1e-14 {
        return u;
    }
    DQuat::from_axis_angle(w / wn, wn * t) * u
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drift(solver: Solver, boundary: Boundary, steps: usize) -> f64 {
        let n = 216;
        let p = Params {
            n,
            bx: SimBox::cube(10.0, boundary),
            lambda: 2.0,
            gamma: 0.0,
            dt: 0.002,
            solver,
            ..Default::default()
        };
        let mut s = System::new(p).unwrap();
        let e0 = s.energies().total();
        s.run(steps);
        let e1 = s.energies().total();
        ((e1 - e0) / n as f64).abs()
    }

    #[test]
    fn nve_conserves_energy() {
        // Per-particle energy drift over 2000 steps (t = 4) must be tiny.
        assert!(drift(Solver::Cutoff { rc: 4.0 }, Boundary::Periodic, 2000) < 2e-3);
        assert!(drift(Solver::Cutoff { rc: 4.0 }, Boundary::Walls, 2000) < 2e-3);
        assert!(drift(Solver::Direct, Boundary::Walls, 2000) < 2e-3);
        let fmm = FmmParams { order: 8, theta: 0.5, leaf_size: 16 };
        assert!(drift(Solver::Fmm(fmm), Boundary::Walls, 2000) < 2e-3);
        let pme = PmeParams::default();
        assert!(drift(Solver::Pme(pme), Boundary::Periodic, 2000) < 2e-3);
    }

    #[test]
    fn thermostat_reaches_temperature() {
        let p = Params { n: 343, lambda: 0.0, kt: 1.5, ..Default::default() };
        let mut s = System::new(p).unwrap();
        s.run(2000);
        let (mut kin, mut rot) = (0.0, 0.0);
        for _ in 0..200 {
            s.run(10);
            let e = s.energies();
            kin += e.kinetic;
            rot += e.rotational;
        }
        let n = 343.0 * 200.0;
        let kt = 1.5;
        // Equipartition: 3/2 kT translational, kT rotational (2 axes) per particle.
        assert!((kin / n - 1.5 * kt).abs() < 0.05 * 1.5 * kt, "{}", kin / n);
        assert!((rot / n - kt).abs() < 0.05 * kt, "{}", rot / n);
    }

    #[test]
    fn field_aligns_dipoles() {
        let p = Params { n: 300, lambda: 2.0, field: DVec3::new(0.0, 0.0, 3.0), ..Default::default() };
        let mut s = System::new(p).unwrap();
        s.run(3000);
        // Langevin parameter alpha = mu H / kT = sqrt(2) * 3 ~ 4.2 -> L(alpha) ~ 0.76.
        assert!(s.magnetization().z > 0.6, "{:?}", s.magnetization());
    }

    #[test]
    fn forces_match_pairwise_reference() {
        // Whichever path compute_forces takes (per-particle when threaded,
        // pairwise otherwise), it must match a plain pairwise sum.
        for boundary in [Boundary::Periodic, Boundary::Walls] {
            let p = Params { n: 400, bx: SimBox::cube(11.0, boundary), lambda: 3.0, ..Default::default() };
            let mut s = System::new(p).unwrap();
            s.run(50);
            s.compute_forces();
            let rc = 4.0;
            let mu = p.lambda.sqrt();
            let mut f = vec![DVec3::ZERO; p.n];
            let mut t = vec![DVec3::ZERO; p.n];
            let mut ed = 0.0;
            for i in 0..p.n {
                for j in i + 1..p.n {
                    let r = p.bx.delta(s.pos[i], s.pos[j]);
                    if r.length() >= rc {
                        continue;
                    }
                    let d = pair::switched(pair::dipole(r, mu * s.u[i], mu * s.u[j]), r, rc, SWITCH_WIDTH);
                    let (fw, _) = pair::wca(r, 1.0);
                    f[i] += d.f_i + fw;
                    f[j] -= d.f_i + fw;
                    t[i] += d.t_i;
                    t[j] += d.t_j;
                    ed += d.energy;
                }
            }
            if !p.bx.periodic() {
                for i in 0..p.n {
                    for k in 0..3 {
                        f[i][k] += pair::wca_wall(s.pos[i][k] - p.bx.lo[k], 0.5).0 - pair::wca_wall(p.bx.hi[k] - s.pos[i][k], 0.5).0;
                    }
                }
            }
            for i in 0..p.n {
                assert!((s.force[i] - f[i]).length() < 1e-9 * (1.0 + f[i].length()), "{boundary:?} f[{i}]");
                assert!((s.torque[i] - t[i]).length() < 1e-9 * (1.0 + t[i].length()));
            }
            assert!((s.energies().dipole - ed).abs() < 1e-9 * ed.abs());
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn results_do_not_depend_on_thread_count() {
        let fmm = Solver::Fmm(FmmParams::default());
        for (bx, solver) in [
            (SimBox::cube(12.0, Boundary::Periodic), Solver::Cutoff { rc: 4.0 }),
            (SimBox::cube(12.0, Boundary::Walls), Solver::Direct),
            (SimBox::cube(12.0, Boundary::Walls), fmm),
            (SimBox::cube(12.0, Boundary::Periodic), Solver::Pme(PmeParams::default())),
        ] {
            let p = Params { n: 800, bx, solver, ..Default::default() };
            let run = |threads| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(|| {
                    let mut s = System::new(p).unwrap();
                    s.run(30);
                    let e = s.energies().total();
                    (s.pos, s.u, e)
                })
            };
            let one = run(1);
            for threads in [3, 8] {
                let many = run(threads);
                // Bitwise equal, not just close.
                assert_eq!(one.0, many.0, "{solver:?} positions, {threads} threads");
                assert_eq!(one.1, many.1);
                assert_eq!(one.2.to_bits(), many.2.to_bits());
            }
        }
    }

    #[test]
    fn pme_does_not_depend_on_the_cutoff() {
        // Changing rc moves work between real and reciprocal space (alpha
        // follows rc) but must not change the physics.
        let base = Params { n: 500, bx: SimBox::cube(11.0, Boundary::Periodic), lambda: 3.0, ..Default::default() };
        let mut a = System::new(Params { solver: Solver::Pme(PmeParams { rc: 3.0, tol: 1e-6, order: 8 }), ..base }).unwrap();
        a.run(100);
        let mut b = System::new(Params { solver: Solver::Pme(PmeParams { rc: 5.0, tol: 1e-6, order: 8 }), ..base }).unwrap();
        b.pos = a.pos.clone();
        b.u = a.u.clone();
        b.compute_forces();
        let rel = |x: &[DVec3], y: &[DVec3]| {
            let num: f64 = x.iter().zip(y).map(|(p, q)| (*p - *q).length_squared()).sum();
            (num / y.iter().map(|q| q.length_squared()).sum::<f64>()).sqrt()
        };
        let (ea, eb) = (a.energies().dipole, b.energies().dipole);
        assert!(((ea - eb) / ea).abs() < 1e-5, "{ea} {eb}");
        assert!(rel(&a.force, &b.force) < 1e-5);
        assert!(rel(&a.torque, &b.torque) < 1e-5);
    }

    #[test]
    #[ignore]
    fn scan_pme_on_equilibrated_config() {
        let base = Params { n: 500, bx: SimBox::cube(11.0, Boundary::Periodic), lambda: 3.0, ..Default::default() };
        let mut a = System::new(base).unwrap(); // cutoff solver, just to equilibrate
        a.run(300);
        let mu = 3f64.sqrt();
        let m: Vec<DVec3> = a.u.iter().map(|u| mu * *u).collect();
        for rc in [3.0, 4.0] {
            let alpha = pme::alpha_for(rc, 1e-5);
            let nmax = (2.0 * alpha * 5.0 * 11.0 / (2.0 * std::f64::consts::PI)).ceil() as i32;
            let rex = pme::ewald_reciprocal_exact(&a.pos, &m, &base.bx, alpha, nmax);
            let mut total = rex.force.clone();
            for i in 0..500 {
                for j in 0..500 {
                    let r = base.bx.delta(a.pos[i], a.pos[j]);
                    if i != j && r.length() < rc {
                        total[i] += pair::dipole_ewald_real(r, m[i], m[j], alpha).f_i;
                    }
                }
            }
            let den: f64 = total.iter().map(|q| q.length_squared()).sum();
            for order in [6, 8] {
                for h in [0.25, 0.2, 0.15, 0.1] {
                    let k = ((11.0 / h) as usize + 1) & !1;
                    let pm = Pme::with_mesh(PmeParams { rc, tol: 1e-5, order }, base.bx, alpha, [k; 3]);
                    let r = pm.reciprocal(&a.pos, &m);
                    let num: f64 = r.force.iter().zip(&rex.force).map(|(p, q)| (*p - *q).length_squared()).sum();
                    let numt: f64 = r.torque.iter().zip(&rex.torque).map(|(p, q)| (*p - *q).length_squared()).sum();
                    let dent: f64 = rex.torque.iter().map(|q| q.length_squared()).sum();
                    eprintln!("rc {rc} alpha {alpha:.3} p={order} K={k} (alpha*h={:.3}): force err/total {:.2e}  torque err/recip {:.2e}",
                        alpha * 11.0 / k as f64, (num / den).sqrt(), (numt / dent).sqrt());
                }
            }
        }
    }
}
