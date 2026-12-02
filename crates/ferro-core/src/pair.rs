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

/// Real-space part of the dipolar Ewald sum: the bare interaction screened by
/// erfc(alpha r). With r = r_i - r_j:
///   U = (mi.mj) B(r) - (mi.r)(mj.r) C(r)
///   B = [erfc(ar) + (2ar/sqrt(pi)) e^(-a^2 r^2)] / r^3
///   C = [3 erfc(ar) + (2ar/sqrt(pi)) (3 + 2a^2 r^2) e^(-a^2 r^2)] / r^5
///   D = [15 erfc(ar) + (2ar/sqrt(pi)) (15 + 10a^2 r^2 + 4a^4 r^4) e^(-a^2 r^2)] / r^7
/// using B' = -r C and C' = -r D. As alpha -> 0 this is `dipole`.
#[inline]
pub fn dipole_ewald_real(r: DVec3, mi: DVec3, mj: DVec3, alpha: f64) -> Pair {
    let d2 = r.length_squared();
    let d = d2.sqrt();
    let ar = alpha * d;
    let a2r2 = ar * ar;
    let g = 2.0 * ar / std::f64::consts::PI.sqrt() * (-a2r2).exp();
    let erfc = libm::erfc(ar);
    let inv2 = 1.0 / d2;
    let b = (erfc + g) * inv2 / d;
    let c = (3.0 * erfc + g * (3.0 + 2.0 * a2r2)) * inv2 * inv2 / d;
    let dd = (15.0 * erfc + g * (15.0 + a2r2 * (10.0 + 4.0 * a2r2))) * inv2 * inv2 * inv2 / d;
    let (ai, aj, mm) = (mi.dot(r), mj.dot(r), mi.dot(mj));
    let e_i = c * aj * r - b * mj; // field of j at i
    let e_j = c * ai * r - b * mi;
    Pair {
        f_i: c * (mm * r + aj * mi + ai * mj) - dd * ai * aj * r,
        t_i: mi.cross(e_i),
        t_j: mj.cross(e_j),
        energy: mm * b - ai * aj * c,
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

    #[test]
    fn known_dipole_configurations() {
        let z = DVec3::Z;
        let a = dipole(2.0 * z, z, z); // head to tail: U = -2/r^3, F = -6/r^4
        assert!((a.energy + 0.25).abs() < 1e-12 && (a.f_i.z + 6.0 / 16.0).abs() < 1e-12);
        let b = dipole(2.0 * DVec3::X, z, z); // side by side: U = +1/r^3, repulsive
        assert!((b.energy - 0.125).abs() < 1e-12 && b.f_i.x > 0.0);
        let c = dipole(2.0 * z, DVec3::X, z); // field of j at i is 2/r^3 z
        assert!((c.t_i - DVec3::new(0.0, -0.25, 0.0)).length() < 1e-12);
    }

    #[test]
    fn swapping_particles_is_consistent() {
        let r = DVec3::new(1.3, -0.4, 0.7);
        let (mi, mj) = (DVec3::new(0.3, 1.1, -0.5), DVec3::new(-0.8, 0.2, 0.9));
        let (ij, ji) = (dipole(r, mi, mj), dipole(-r, mj, mi));
        assert!((ij.f_i + ji.f_i).length() < 1e-12);
        assert!((ij.t_i - ji.t_j).length() < 1e-12);
        assert!((ij.energy - ji.energy).abs() < 1e-12);
    }

    #[test]
    fn switch_is_identity_inside_and_zero_outside() {
        let (mi, mj) = (DVec3::X, DVec3::Y + DVec3::Z);
        let r_in = DVec3::new(1.5, 0.3, 0.0);
        let p = dipole(r_in, mi, mj);
        let s = switched(p, r_in, 4.0, 1.0);
        assert_eq!(s.energy, p.energy);
        let r_out = DVec3::new(4.01, 0.0, 0.0);
        assert_eq!(switched(dipole(r_out, mi, mj), r_out, 4.0, 1.0).energy, 0.0);
        let r_edge = DVec3::new(4.0 - 1e-7, 0.0, 0.0);
        assert!(switched(dipole(r_edge, mi, mj), r_edge, 4.0, 1.0).energy.abs() < 1e-15);
    }

    #[test]
    fn wca_is_repulsive_continuous_and_conservative() {
        let (f, e) = wca(DVec3::new(WCA_CUT + 1e-9, 0.0, 0.0), 1.0);
        assert_eq!((f, e), (DVec3::ZERO, 0.0));
        let (_, e) = wca(DVec3::new(WCA_CUT - 1e-6, 0.0, 0.0), 1.0);
        assert!(e.abs() < 1e-9);
        let r = DVec3::new(0.6, 0.5, 0.3);
        let (f, _) = wca(r, 1.0);
        assert!(f.dot(r) > 0.0);
        let h = 1e-7;
        for k in 0..3 {
            let mut d = DVec3::ZERO;
            d[k] = h;
            let g = (wca(r + d, 1.0).1 - wca(r - d, 1.0).1) / (2.0 * h);
            assert!((f[k] + g).abs() < 1e-4 * g.abs() + 1e-6);
        }
    }

    #[test]
    fn wall_force_is_conservative_and_finite() {
        let h = 1e-7;
        for x in [0.3, 0.45, 0.55] {
            let (f, _) = wca_wall(x, 0.5);
            let g = (wca_wall(x + h, 0.5).1 - wca_wall(x - h, 0.5).1) / (2.0 * h);
            assert!((f + g).abs() < 1e-4 * g.abs() + 1e-6, "x={x}");
            assert!(f > 0.0);
        }
        assert_eq!(wca_wall(0.6, 0.5), (0.0, 0.0));
        assert!(wca_wall(-1.0, 0.5).0.is_finite());
    }

    #[test]
    fn ewald_real_kernel() {
        let r = DVec3::new(1.3, -0.4, 0.7);
        let (mi, mj) = (DVec3::new(0.3, 1.1, -0.5), DVec3::new(-0.8, 0.2, 0.9));
        // alpha -> 0 recovers the bare interaction.
        let (a, b) = (dipole_ewald_real(r, mi, mj, 1e-9), dipole(r, mi, mj));
        assert!((a.energy - b.energy).abs() < 1e-12 && (a.f_i - b.f_i).length() < 1e-12);
        assert!((a.t_i - b.t_i).length() < 1e-12 && (a.t_j - b.t_j).length() < 1e-12);
        // Force = -grad U and torque = -dU/dtheta for a finite alpha.
        let alpha = 0.9;
        let e = |r: DVec3, mi: DVec3, mj: DVec3| dipole_ewald_real(r, mi, mj, alpha).energy;
        let p = dipole_ewald_real(r, mi, mj, alpha);
        let h = 1e-6;
        for k in 0..3 {
            let mut d = DVec3::ZERO;
            d[k] = h;
            let g = (e(r + d, mi, mj) - e(r - d, mi, mj)) / (2.0 * h);
            assert!((p.f_i[k] + g).abs() < 1e-7, "force {k}");
        }
        for n in [DVec3::X, DVec3::Y, DVec3::Z] {
            let rot = |m: DVec3, a: f64| glam::DQuat::from_axis_angle(n, a) * m;
            let gi = (e(r, rot(mi, h), mj) - e(r, rot(mi, -h), mj)) / (2.0 * h);
            let gj = (e(r, mi, rot(mj, h)) - e(r, mi, rot(mj, -h))) / (2.0 * h);
            assert!((p.t_i.dot(n) + gi).abs() < 1e-7 && (p.t_j.dot(n) + gj).abs() < 1e-7);
        }
        // Screened to nothing far away.
        assert!(dipole_ewald_real(DVec3::new(6.0, 0.0, 0.0), mi, mj, 1.0).energy.abs() < 1e-15);
    }
}
