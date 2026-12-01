//! Pair interactions in reduced units (sigma = 1, kT = 1, mu0/4pi = 1).
use glam::DVec3;

/// Result of one pair evaluation. `r = r_i - r_j`; the force on j is `-f_i`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pair {
    pub f_i: DVec3,
    pub t_i: DVec3,
    pub t_j: DVec3,
    pub energy: f64,
}

/// Point dipole-dipole interaction between moments `mi`, `mj`.
/// U = (mi.mj - 3 (mi.r^)(mj.r^)) / r^3
#[inline]
pub fn dipole(r: DVec3, mi: DVec3, mj: DVec3) -> Pair {
    let d2 = r.length_squared();
    let d = d2.sqrt();
    let rh = r / d;
    let inv3 = 1.0 / (d2 * d);
    let inv4 = inv3 / d;
    let (ai, aj, mm) = (mi.dot(rh), mj.dot(rh), mi.dot(mj));
    let b_i = (3.0 * aj * rh - mj) * inv3; // field of j at i
    let b_j = (3.0 * ai * rh - mi) * inv3; // field of i at j
    Pair {
        f_i: 3.0 * inv4 * (ai * mj + aj * mi + (mm - 5.0 * ai * aj) * rh),
        t_i: mi.cross(b_i),
        t_j: mj.cross(b_j),
        energy: (mm - 3.0 * ai * aj) * inv3,
    }
}

/// Multiply a pair interaction by a smooth switch S(r) that goes from 1 at
/// `rc - width` to 0 at `rc` (C2 quintic), so a truncated potential still
/// conserves energy.
#[inline]
pub fn switched(p: Pair, r: DVec3, rc: f64, width: f64) -> Pair {
    let d = r.length();
    let rs = (rc - width).max(0.0);
    if d <= rs {
        return p;
    }
    if d >= rc {
        return Pair::default();
    }
    let w = rc - rs;
    let x = (d - rs) / w;
    let s = 1.0 - x * x * x * (10.0 - 15.0 * x + 6.0 * x * x);
    let ds = -30.0 * x * x * (1.0 - x) * (1.0 - x) / w;
    Pair {
        f_i: s * p.f_i - p.energy * ds / d * r,
        t_i: s * p.t_i,
        t_j: s * p.t_j,
        energy: s * p.energy,
    }
}

pub const WCA_CUT: f64 = 1.122_462_048_309_373; // 2^(1/6)

/// Weeks-Chandler-Andersen repulsion (LJ cut and shifted at its minimum),
/// epsilon = kT. Returns (force along r on i, energy); zero beyond 2^(1/6) sigma.
#[inline]
pub fn wca(r: DVec3, sigma: f64) -> (DVec3, f64) {
    let d2 = r.length_squared();
    let rc = WCA_CUT * sigma;
    if d2 >= rc * rc {
        return (DVec3::ZERO, 0.0);
    }
    let s2 = sigma * sigma / d2;
    let s6 = s2 * s2 * s2;
    let s12 = s6 * s6;
    (24.0 * (2.0 * s12 - s6) / d2 * r, 4.0 * (s12 - s6) + 1.0)
}

/// WCA repulsion from a flat wall at distance `h` (>0) along the inward normal.
/// Returns (force magnitude along the normal, energy).
#[inline]
pub fn wca_wall(h: f64, sigma: f64) -> (f64, f64) {
    if h >= WCA_CUT * sigma {
        return (0.0, 0.0);
    }
    let h = h.max(0.05 * sigma); // escaped particles get a large but finite push
    let s6 = (sigma / h).powi(6);
    let s12 = s6 * s6;
    (24.0 * (2.0 * s12 - s6) / h, 4.0 * (s12 - s6) + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn energy(r: DVec3, mi: DVec3, mj: DVec3) -> f64 {
        dipole(r, mi, mj).energy
    }

    #[test]
    fn dipole_force_is_minus_gradient() {
        let r = DVec3::new(1.3, -0.4, 0.7);
        let mi = DVec3::new(0.3, 1.1, -0.5);
        let mj = DVec3::new(-0.8, 0.2, 0.9);
        let p = dipole(r, mi, mj);
        let h = 1e-6;
        for k in 0..3 {
            let mut e = DVec3::ZERO;
            e[k] = h;
            let g = (energy(r + e, mi, mj) - energy(r - e, mi, mj)) / (2.0 * h);
            assert!((p.f_i[k] + g).abs() < 1e-6, "k={k} f={} -g={}", p.f_i[k], -g);
        }
    }

    #[test]
    fn dipole_torque_matches_rotation_derivative() {
        // dU/dtheta for rotating mi about axis n equals -n . torque.
        let r = DVec3::new(0.9, 0.8, -1.1);
        let mi = DVec3::new(0.3, 1.1, -0.5);
        let mj = DVec3::new(-0.8, 0.2, 0.9);
        let p = dipole(r, mi, mj);
        let h = 1e-6;
        for n in [DVec3::X, DVec3::Y, DVec3::Z] {
            let rot = |a: f64| glam::DQuat::from_axis_angle(n, a) * mi;
            let g = (energy(r, rot(h), mj) - energy(r, rot(-h), mj)) / (2.0 * h);
            assert!((p.t_i.dot(n) + g).abs() < 1e-6);
            let rotj = |a: f64| glam::DQuat::from_axis_angle(n, a) * mj;
            let g = (energy(r, mi, rotj(h)) - energy(r, mi, rotj(-h))) / (2.0 * h);
            assert!((p.t_j.dot(n) + g).abs() < 1e-6);
        }
    }

    #[test]
    fn head_to_tail_attracts() {
        let p = dipole(DVec3::Z, DVec3::Z, DVec3::Z); // i above j, both pointing up
        assert!(p.f_i.z < 0.0 && p.energy < 0.0);
    }

    #[test]
    fn switched_force_is_minus_gradient() {
        let mi = DVec3::new(0.3, 1.1, -0.5);
        let mj = DVec3::new(-0.8, 0.2, 0.9);
        let r = DVec3::new(1.9, 1.2, 0.8); // inside the switching region for rc=3
        let e = |r: DVec3| switched(dipole(r, mi, mj), r, 3.0, 1.0).energy;
        let p = switched(dipole(r, mi, mj), r, 3.0, 1.0);
        let h = 1e-6;
        for k in 0..3 {
            let mut d = DVec3::ZERO;
            d[k] = h;
            let g = (e(r + d) - e(r - d)) / (2.0 * h);
            assert!((p.f_i[k] + g).abs() < 1e-7);
        }
    }
}
