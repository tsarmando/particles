//! Long-range dipolar interactions in a periodic box: Ewald summation.
//!
//! The lattice sum is split with a Gaussian screen of width 1/alpha:
//!
//!   U = U_real + U_rec + U_self      ("tinfoil" boundary: no surface term)
//!
//! * U_real: erfc-screened pairs within rc (`pair::dipole_ewald_real`), done
//!   by the caller with the cell list.
//! * U_rec = (2 pi / V) sum_{k != 0} exp(-k^2 / 4 alpha^2) / k^2 |S(k)|^2,
//!   S(k) = sum_j (m_j . k) exp(i k . r_j).
//! * U_self = -(2 alpha^3 / (3 sqrt(pi))) sum_j |m_j|^2.
//!
//! `ewald_reciprocal_exact` sums U_rec over k vectors directly (O(N K^3),
//! used as the reference). `Pme` evaluates it with smooth particle-mesh Ewald
//! (Essmann et al. 1995, extended to dipoles): each dipole is spread onto a
//! mesh as m . grad(W), where W is a product of cardinal B-splines of order p;
//! a 3D FFT, a multiply by the influence function, and an inverse FFT give
//! the mesh potential Phi; fields and forces come from the B-spline gradient
//! and Hessian against Phi. Cost O(N p^3 + M log M) for M mesh points.
use crate::fmm::DipoleResult;
use crate::geom::SimBox;
use crate::par;
use glam::{DMat3, DVec3};
use rustfft::num_complex::Complex64;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PmeParams {
    /// Real-space cutoff.
    pub rc: f64,
    /// Target relative accuracy; sets alpha (from rc) and the mesh size.
    /// 1e-4 (the default) gives force errors ~1e-5 relative to the total
    /// dipolar force; NVE energy drift is then set by the time step, not PME.
    pub tol: f64,
    /// B-spline order p (4..=8). Forces need the Hessian, so p >= 5 is advised.
    pub order: usize,
}

impl Default for PmeParams {
    fn default() -> Self {
        PmeParams { rc: 4.0, tol: 1e-4, order: 8 }
    }
}

/// Relative size of the screened dipolar force tensor D(r) at x = alpha r,
/// compared to the bare one: the largest real-space truncation factor.
fn screen(x: f64) -> f64 {
    libm::erfc(x) + 2.0 * x / PI.sqrt() * (1.0 + x * x * (2.0 / 3.0 + 4.0 / 15.0 * x * x)) * (-x * x).exp()
}

/// x = alpha rc such that the truncation factor at the cutoff equals tol.
/// (Plain erfc(x) = tol underestimates the force error by ~(alpha rc)^4.)
pub fn screening_x(tol: f64) -> f64 {
    let (mut lo, mut hi) = (0.1, 12.0);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if screen(mid) > tol { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// Splitting parameter for a real-space cutoff and target accuracy.
pub fn alpha_for(rc: f64, tol: f64) -> f64 {
    screening_x(tol) / rc
}

/// Self energy of the Gaussian screening charges.
pub fn self_energy(m: &[DVec3], alpha: f64) -> f64 {
    -2.0 * alpha.powi(3) / (3.0 * PI.sqrt()) * m.iter().map(|x| x.length_squared()).sum::<f64>()
}

/// Reciprocal-space part by direct summation over k = 2 pi n / L, |n_d| <= nmax.
/// Returns forces, torques and U_rec (no real-space or self term).
pub fn ewald_reciprocal_exact(pos: &[DVec3], m: &[DVec3], bx: &SimBox, alpha: f64, nmax: i32) -> DipoleResult {
    let l = bx.length();
    let v = bx.volume();
    let n = pos.len();
    let mut ks = vec![];
    // Half space: k and -k contribute equally.
    for a in 0..=nmax {
        for b in -nmax..=nmax {
            for c in -nmax..=nmax {
                if a == 0 && (b < 0 || (b == 0 && c <= 0)) {
                    continue;
                }
                let k = 2.0 * PI * DVec3::new(a as f64 / l.x, b as f64 / l.y, c as f64 / l.z);
                let k2 = k.length_squared();
                ks.push((k, 2.0 * (-k2 / (4.0 * alpha * alpha)).exp() / k2));
            }
        }
    }
    // Structure factors S(k) = sum_j (m_j.k) e^{i k.r_j}.
    let sk: Vec<Complex64> = par::map_range(ks.len(), |q| {
        let k = ks[q].0;
        (0..n).fold(Complex64::new(0.0, 0.0), |acc, j| acc + Complex64::from_polar(m[j].dot(k), k.dot(pos[j])))
    });
    let pref = 2.0 * PI / v;
    let energy = pref * ks.iter().zip(&sk).map(|((_, a), s)| a * s.norm_sqr()).sum::<f64>();
    let parts = par::map_range(n, |i| {
        let (mut f, mut e) = (DVec3::ZERO, DVec3::ZERO);
        for ((k, a), s) in ks.iter().zip(&sk) {
            // e^{i k.r_i} S*(k)
            let z = Complex64::from_polar(1.0, k.dot(pos[i])) * s.conj();
            e -= 2.0 * pref * a * z.re * *k;
            f += 2.0 * pref * a * m[i].dot(*k) * z.im * *k;
        }
        (f, m[i].cross(e))
    });
    DipoleResult {
        force: parts.iter().map(|p| p.0).collect(),
        torque: parts.iter().map(|p| p.1).collect(),
        energy,
    }
}

const MAX_ORDER: usize = 8;

/// Forward and inverse plans of one complex FFT size.
type FftPair = (Arc<dyn Fft<f64>>, Arc<dyn Fft<f64>>);

/// B-spline weights for one coordinate: grid points base - j (mod K) with
/// values M_p(w + j) and first and second derivatives, j = 0..p.
#[derive(Clone, Copy)]
struct Spline {
    idx: [usize; MAX_ORDER],
    v: [f64; MAX_ORDER],
    d1: [f64; MAX_ORDER],
    d2: [f64; MAX_ORDER],
}

/// Values M_p(w + j), M_p'(w + j), M_p''(w + j) for j = 0..p, 0 <= w < 1,
/// from M_{n+1}(x) = [x M_n(x) + (n + 1 - x) M_n(x - 1)] / n and
/// M_p' (x) = M_{p-1}(x) - M_{p-1}(x - 1).
fn bspline(w: f64, p: usize) -> ([f64; MAX_ORDER], [f64; MAX_ORDER], [f64; MAX_ORDER]) {
    let mut a = [0.0; MAX_ORDER + 1];
    a[0] = w;
    a[1] = 1.0 - w;
    // Keep M_{p-2} and M_{p-1} for the derivatives.
    let (mut am1, mut am2) = ([0.0; MAX_ORDER + 1], [0.0; MAX_ORDER + 1]);
    for n in 2..p {
        // Here a[j] = M_n(w + j).
        if n == p - 2 {
            am2 = a;
        }
        if n == p - 1 {
            am1 = a;
        }
        let mut next = [0.0; MAX_ORDER + 1];
        for j in 0..=n {
            let x = w + j as f64;
            let prev = if j > 0 { a[j - 1] } else { 0.0 };
            next[j] = (x * a[j] + (n as f64 + 1.0 - x) * prev) / n as f64;
        }
        a = next;
    }
    let at = |arr: &[f64; MAX_ORDER + 1], j: isize| if j < 0 { 0.0 } else { arr[j as usize] };
    let (mut v, mut d1, mut d2) = ([0.0; MAX_ORDER], [0.0; MAX_ORDER], [0.0; MAX_ORDER]);
    for j in 0..p {
        let ji = j as isize;
        v[j] = a[j];
        d1[j] = at(&am1, ji) - at(&am1, ji - 1);
        d2[j] = at(&am2, ji) - 2.0 * at(&am2, ji - 1) + at(&am2, ji - 2);
    }
    (v, d1, d2)
}

/// |b(m)|^2 for the Euler exponential spline (Essmann eq. 4.4).
fn bmod2(k: usize, p: usize) -> Vec<f64> {
    let (mp, _, _) = bspline(0.0, p); // mp[j] = M_p(j)
    let mut out: Vec<f64> = (0..k)
        .map(|m| {
            let mut s = Complex64::new(0.0, 0.0);
            for j in 0..p - 1 {
                s += Complex64::from_polar(mp[j + 1], 2.0 * PI * (m * j) as f64 / k as f64);
            }
            s.norm_sqr()
        })
        .collect();
    // Guard the (odd-order) zeros by averaging neighbors.
    for m in 0..k {
        if out[m] < 1e-10 {
            out[m] = 0.5 * (out[(m + k - 1) % k] + out[(m + 1) % k]);
        }
    }
    out.iter().map(|x| 1.0 / x).collect()
}

/// Smooth particle-mesh Ewald solver for the reciprocal-space dipole sum.
pub struct Pme {
    pub params: PmeParams,
    pub alpha: f64,
    pub mesh: [usize; 3],
    bx: SimBox,
    /// Complex FFTs (forward, inverse) along axes 0 and 1.
    ffts: [FftPair; 2],
    /// Real <-> half-complex FFTs along axis 2 (the mesh is real).
    r2c: Arc<dyn RealToComplex<f64>>,
    c2r: Arc<dyn ComplexToReal<f64>>,
    /// Influence function G(m) (B-spline moduli included) on the half
    /// spectrum: k0 x k1 x (k2/2 + 1).
    green: Vec<f64>,
}

/// Mesh size along one axis. Two constraints:
/// * truncation: by symmetry of the Gaussian split the k-sum needs
///   pi m_max / alpha = x (the real-space screening value), i.e. a mesh
///   resolving 2 m_max per unit length;
/// * interpolation (binding in practice): the B-spline force error scales as
///   ~ (alpha h)^p for mesh spacing h. Measured on equilibrated
///   configurations, err <~ (alpha h)^p, so alpha h = tol^(1/p).
fn mesh_size(alpha: f64, len: f64, tol: f64, p: usize) -> usize {
    let truncation = 2.0 * alpha * screening_x(tol) / PI * len;
    let interpolation = alpha * len / tol.powf(1.0 / p as f64);
    let k = truncation.max(interpolation).ceil() as usize;
    fft_friendly(k.max(2 * p))
}

/// Smallest even n >= k whose only prime factors are 2, 3 and 5 (fast FFT
/// sizes; a large prime factor makes the transform several times slower).
fn fft_friendly(k: usize) -> usize {
    (k..)
        .find(|&n| {
            let mut m = n;
            for f in [2, 3, 5] {
                while m % f == 0 {
                    m /= f;
                }
            }
            m == 1 && n % 2 == 0
        })
        .unwrap()
}

impl Pme {
    pub fn new(params: PmeParams, bx: SimBox) -> Self {
        Self::with_alpha(params, bx, alpha_for(params.rc, params.tol))
    }

    /// Like `new` but with an explicit splitting parameter.
    pub fn with_alpha(params: PmeParams, bx: SimBox, alpha: f64) -> Self {
        let l = bx.length();
        let mesh = [0, 1, 2].map(|d| mesh_size(alpha, l[d], params.tol, params.order));
        Self::with_mesh(params, bx, alpha, mesh)
    }

    /// Fully explicit construction (splitting parameter and mesh size).
    pub fn with_mesh(params: PmeParams, bx: SimBox, alpha: f64, mesh: [usize; 3]) -> Self {
        assert!((4..=MAX_ORDER).contains(&params.order), "PME order must be 4..=8");
        assert!(mesh.iter().all(|&k| k >= params.order), "mesh must be at least the spline order");
        let l = bx.length();
        let mut planner = FftPlanner::new();
        let ffts = [mesh[0], mesh[1]].map(|k| (planner.plan_fft_forward(k), planner.plan_fft_inverse(k)));
        let mut rplanner = RealFftPlanner::<f64>::new();
        let r2c = rplanner.plan_fft_forward(mesh[2]);
        let c2r = rplanner.plan_fft_inverse(mesh[2]);
        let bm = mesh.map(|k| bmod2(k, params.order));
        let v = bx.volume();
        let [k0, k1, k2] = mesh;
        let kh = k2 / 2 + 1;
        let mut green = vec![0.0; k0 * k1 * kh];
        let freq = |m: usize, k: usize| if m <= k / 2 { m as f64 } else { m as f64 - k as f64 };
        for a in 0..k0 {
            for b in 0..k1 {
                for c in 0..kh {
                    if a == 0 && b == 0 && c == 0 {
                        continue;
                    }
                    let mv = DVec3::new(freq(a, k0) / l.x, freq(b, k1) / l.y, c as f64 / l.z);
                    let m2 = mv.length_squared();
                    green[(a * k1 + b) * kh + c] =
                        (-PI * PI * m2 / (alpha * alpha)).exp() / (PI * v * m2) * bm[0][a] * bm[1][b] * bm[2][c];
                }
            }
        }
        Pme { params, alpha, mesh, bx, ffts, r2c, c2r, green }
    }

    /// True if this solver was built for these parameters and box.
    pub fn matches(&self, params: &PmeParams, bx: &SimBox) -> bool {
        self.params == *params && self.bx.lo == bx.lo && self.bx.hi == bx.hi
    }

    fn splines(&self, pos: &[DVec3]) -> Vec<[Spline; 3]> {
        let p = self.params.order;
        let l = self.bx.length();
        let lo = self.bx.lo;
        let mesh = self.mesh;
        par::map_range(pos.len(), |i| {
            [0, 1, 2].map(|d| {
                let k = mesh[d];
                let mut u = (pos[i][d] - lo[d]) / l[d] * k as f64;
                u -= k as f64 * (u / k as f64).floor(); // into [0, K)
                let base = u.floor();
                let (v, d1, d2) = bspline(u - base, p);
                let mut idx = [0; MAX_ORDER];
                for (j, x) in idx.iter_mut().enumerate().take(p) {
                    *x = (base as isize - j as isize).rem_euclid(k as isize) as usize;
                }
                Spline { idx, v, d1, d2 }
            })
        })
    }

    /// Real mesh -> half spectrum (k0 x k1 x kh), unnormalized forward 3D FFT.
    fn forward(&self, q: &[f64]) -> Vec<Complex64> {
        let [k0, k1, k2] = self.mesh;
        let kh = k2 / 2 + 1;
        let mut spec = vec![Complex64::new(0.0, 0.0); k0 * k1 * kh];
        // Axis 2, real-to-complex, one task per plane.
        par::for_each_chunk_mut(&mut spec, k1 * kh, |a, plane| {
            let mut row = vec![0.0; k2];
            for b in 0..k1 {
                row.copy_from_slice(&q[(a * k1 + b) * k2..(a * k1 + b + 1) * k2]);
                self.r2c.process(&mut row, &mut plane[b * kh..(b + 1) * kh]).expect("r2c sizes");
            }
        });
        self.complex_axes(&mut spec, false);
        spec
    }

    /// Half spectrum -> real mesh, unnormalized inverse 3D FFT.
    fn inverse(&self, mut spec: Vec<Complex64>) -> Vec<f64> {
        let [k0, k1, k2] = self.mesh;
        let kh = k2 / 2 + 1;
        self.complex_axes(&mut spec, true);
        let mut out = vec![0.0; k0 * k1 * k2];
        par::for_each_chunk_mut(&mut out, k1 * k2, |a, plane| {
            let mut row = vec![Complex64::new(0.0, 0.0); kh];
            for b in 0..k1 {
                row.copy_from_slice(&spec[(a * k1 + b) * kh..(a * k1 + b + 1) * kh]);
                // A real signal's DC and Nyquist bins are real; drop round-off.
                row[0].im = 0.0;
                if k2 % 2 == 0 {
                    row[kh - 1].im = 0.0;
                }
                self.c2r.process(&mut row, &mut plane[b * k2..(b + 1) * k2]).expect("c2r sizes");
            }
        });
        out
    }

    /// Complex FFTs along axes 0 and 1 of a k0 x k1 x n array (n = kh).
    /// Each task transforms a batch of lines with one rustfft call; the
    /// strided side of each transpose is a small per-task buffer.
    fn complex_axes(&self, grid: &mut [Complex64], inverse: bool) {
        let [k0, k1, k2] = self.mesh;
        let n = k2 / 2 + 1;
        let pick = |axis: usize| if inverse { &self.ffts[axis].1 } else { &self.ffts[axis].0 };

        // Axis 1: within plane a, element (b, c) at b*n + c; transpose to (c, b).
        let f1 = pick(1);
        par::for_each_chunk_mut(grid, k1 * n, |_, plane| {
            let mut t = vec![Complex64::new(0.0, 0.0); k1 * n];
            for b in 0..k1 {
                for c in 0..n {
                    t[c * k1 + b] = plane[b * n + c];
                }
            }
            f1.process(&mut t);
            for b in 0..k1 {
                for c in 0..n {
                    plane[b * n + c] = t[c * k1 + b];
                }
            }
        });

        // Axis 0: slab b gathered as (c, a); slabs interleave in memory, so
        // transform into separate buffers, then scatter back per plane.
        let f0 = pick(0);
        let src = &*grid;
        let slabs = par::map_range(k1, |b| {
            let mut t = vec![Complex64::new(0.0, 0.0); k0 * n];
            for a in 0..k0 {
                for (c, z) in src[(a * k1 + b) * n..(a * k1 + b + 1) * n].iter().enumerate() {
                    t[c * k0 + a] = *z;
                }
            }
            f0.process(&mut t);
            t
        });
        par::for_each_chunk_mut(grid, k1 * n, |a, plane| {
            for (b, t) in slabs.iter().enumerate() {
                for (c, z) in plane[b * n..(b + 1) * n].iter_mut().enumerate() {
                    *z = t[c * k0 + a];
                }
            }
        });
    }

    /// Reciprocal-space forces, torques and energy for dipoles m at pos.
    pub fn reciprocal(&self, pos: &[DVec3], m: &[DVec3]) -> DipoleResult {
        let p = self.params.order;
        let [_, k1, k2] = self.mesh;
        let l = self.bx.length();
        let s = DVec3::new(self.mesh[0] as f64 / l.x, k1 as f64 / l.y, k2 as f64 / l.z); // du/dr
        let sp = self.splines(pos);

        // Spread: Q(g) = sum_j m_j . grad_r W(u_j - g). Parallel over mesh
        // planes (first index): plane a receives from the particles whose x
        // stencil covers it, i.e. base x index a + j for stencil offset j.
        // Particles are bucketed by base index, so each plane sums in a
        // fixed order and the result doesn't depend on the thread count.
        let k0 = self.mesh[0];
        let mut buckets: Vec<Vec<u32>> = vec![vec![]; k0];
        for (j, sx) in sp.iter().enumerate() {
            buckets[sx[0].idx[0]].push(j as u32);
        }
        let mut q = vec![0.0f64; self.mesh[0] * k1 * k2];
        par::for_each_chunk_mut(&mut q, k1 * k2, |a, plane| {
            for jx in 0..p {
                // Particles with base index a + jx reach plane a through x.d*[jx].
                for &j in &buckets[(a + jx) % k0] {
                    let [x, y, z] = &sp[j as usize];
                    let mj = m[j as usize];
                    let (vx, dx) = (x.v[jx], x.d1[jx]);
                    for b in 0..p {
                        let row = y.idx[b] * k2;
                        let wx = mj.x * s.x * dx * y.v[b];
                        let wy = mj.y * s.y * vx * y.d1[b];
                        let wz = mj.z * s.z * vx * y.v[b];
                        for c in 0..p {
                            plane[row + z.idx[c]] += (wx + wy) * z.v[c] + wz * z.d1[c];
                        }
                    }
                }
            }
        });

        // Phi = IFFT(G * FFT(Q)); U = 1/2 sum Q Phi. Q is real, so only the
        // half spectrum is transformed (real-to-complex along the last axis).
        let mut spec = self.forward(&q);
        let green = &self.green;
        let half_plane = k1 * (k2 / 2 + 1);
        par::for_each_chunk_mut(&mut spec, half_plane, |a, plane| {
            for (z, g) in plane.iter_mut().zip(&green[a * half_plane..(a + 1) * half_plane]) {
                *z *= *g;
            }
        });
        let phi = self.inverse(spec);
        let plane_len = k1 * k2;
        let energy = 0.5 * par::map_range(k0, |a| {
            (a * plane_len..(a + 1) * plane_len).map(|i| q[i] * phi[i]).sum::<f64>()
        })
        .iter()
        .sum::<f64>();

        // Gather: E_i = -sum grad W Phi, F_i = -sum (Hess W) m_i Phi.
        let parts = par::map_range(pos.len(), |i| {
            let [x, y, z] = &sp[i];
            let mut e = DVec3::ZERO;
            let mut h = [0.0f64; 6]; // xx yy zz xy xz yz
            for a in 0..p {
                for b in 0..p {
                    let row = (x.idx[a] * k1 + y.idx[b]) * k2;
                    let (vx, dx, ddx) = (x.v[a], x.d1[a], x.d2[a]);
                    let (vy, dy, ddy) = (y.v[b], y.d1[b], y.d2[b]);
                    for c in 0..p {
                        let ph = phi[row + z.idx[c]];
                        let (vz, dz, ddz) = (z.v[c], z.d1[c], z.d2[c]);
                        e.x -= dx * vy * vz * ph;
                        e.y -= vx * dy * vz * ph;
                        e.z -= vx * vy * dz * ph;
                        h[0] += ddx * vy * vz * ph;
                        h[1] += vx * ddy * vz * ph;
                        h[2] += vx * vy * ddz * ph;
                        h[3] += dx * dy * vz * ph;
                        h[4] += dx * vy * dz * ph;
                        h[5] += vx * dy * dz * ph;
                    }
                }
            }
            let e = e * s;
            let hm = DMat3::from_cols(
                DVec3::new(h[0] * s.x * s.x, h[3] * s.x * s.y, h[4] * s.x * s.z),
                DVec3::new(h[3] * s.x * s.y, h[1] * s.y * s.y, h[5] * s.y * s.z),
                DVec3::new(h[4] * s.x * s.z, h[5] * s.y * s.z, h[2] * s.z * s.z),
            );
            (-(hm * m[i]), m[i].cross(e))
        });
        DipoleResult {
            force: parts.iter().map(|p| p.0).collect(),
            torque: parts.iter().map(|p| p.1).collect(),
            energy,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{Boundary, SimBox};
    use crate::pair;
    use crate::rng::Rng;

    /// Full Ewald sum with an O(N^2) real-space loop (minimum image).
    fn ewald_total(pos: &[DVec3], m: &[DVec3], bx: &SimBox, alpha: f64, rc: f64, nmax: i32) -> DipoleResult {
        let mut r = ewald_reciprocal_exact(pos, m, bx, alpha, nmax);
        for i in 0..pos.len() {
            for j in i + 1..pos.len() {
                let d = bx.delta(pos[i], pos[j]);
                if d.length() < rc {
                    let p = pair::dipole_ewald_real(d, m[i], m[j], alpha);
                    r.force[i] += p.f_i;
                    r.force[j] -= p.f_i;
                    r.torque[i] += p.t_i;
                    r.torque[j] += p.t_j;
                    r.energy += p.energy;
                }
            }
        }
        r.energy += self_energy(m, alpha);
        r
    }

    fn setup(n: usize, side: f64, seed: u64) -> (Vec<DVec3>, Vec<DVec3>, SimBox) {
        let bx = SimBox::cube(side, Boundary::Periodic);
        let mut rng = Rng::new(seed);
        let pos = (0..n).map(|_| bx.lo + side * DVec3::new(rng.uniform(), rng.uniform(), rng.uniform())).collect();
        let m = (0..n).map(|_| 1.5 * rng.unit_vector()).collect();
        (pos, m, bx)
    }

    /// Jittered simple-cubic lattice: no near-overlaps, like a real fluid.
    /// (Random placement creates r << 1 pairs whose huge forces would make
    /// any relative error look tiny.)
    fn lattice(per_side: usize, side: f64, seed: u64) -> (Vec<DVec3>, Vec<DVec3>, SimBox) {
        let bx = SimBox::cube(side, Boundary::Periodic);
        let mut rng = Rng::new(seed);
        let a = side / per_side as f64;
        let mut pos = vec![];
        for i in 0..per_side {
            for j in 0..per_side {
                for k in 0..per_side {
                    let c = DVec3::new(i as f64, j as f64, k as f64) + 0.5;
                    let jitter = 0.3 * a * (DVec3::new(rng.uniform(), rng.uniform(), rng.uniform()) - 0.5);
                    pos.push(bx.wrap(bx.lo + a * c + jitter));
                }
            }
        }
        let m = (0..pos.len()).map(|_| 3f64.sqrt() * rng.unit_vector()).collect();
        (pos, m, bx)
    }

    fn rel(a: &[DVec3], b: &[DVec3]) -> f64 {
        let num: f64 = a.iter().zip(b).map(|(x, y)| (*x - *y).length_squared()).sum();
        let den: f64 = b.iter().map(|y| y.length_squared()).sum();
        (num / den).sqrt()
    }

    #[test]
    fn bspline_partition_of_unity_and_derivatives() {
        for p in 4..=8 {
            for w in [0.0, 0.13, 0.5, 0.97] {
                let (v, d1, d2) = bspline(w, p);
                assert!((v[..p].iter().sum::<f64>() - 1.0).abs() < 1e-14, "p={p}");
                assert!(d1[..p].iter().sum::<f64>().abs() < 1e-13);
                assert!(d2[..p].iter().sum::<f64>().abs() < 1e-12);
                // First moment: sum (w + j) M_p(w + j) = p/2.
                let mom: f64 = (0..p).map(|j| (w + j as f64) * v[j]).sum();
                assert!((mom - p as f64 / 2.0).abs() < 1e-13);
                // Derivatives against finite differences of the values.
                let h = 1e-6;
                if w > h && w < 1.0 - h {
                    let (vp, d1p, _) = bspline(w + h, p);
                    let (vm, d1m, _) = bspline(w - h, p);
                    for j in 0..p {
                        assert!(((vp[j] - vm[j]) / (2.0 * h) - d1[j]).abs() < 1e-7);
                        assert!(((d1p[j] - d1m[j]) / (2.0 * h) - d2[j]).abs() < 1e-6);
                    }
                }
            }
        }
    }

    #[test]
    fn ewald_is_independent_of_alpha() {
        // The split is arbitrary: converged totals must not depend on alpha.
        let (pos, m, bx) = setup(60, 9.0, 1);
        let rc = 4.5;
        let results: Vec<DipoleResult> = [1.0, 1.2, 1.4].iter().map(|&a| ewald_total(&pos, &m, &bx, a, rc, 20)).collect();
        for r in &results[1..] {
            assert!(((r.energy - results[0].energy) / results[0].energy).abs() < 1e-7, "{} vs {}", r.energy, results[0].energy);
            assert!(rel(&r.force, &results[0].force) < 1e-6);
            assert!(rel(&r.torque, &results[0].torque) < 1e-6);
        }
    }

    #[test]
    fn ewald_matches_spherical_lattice_sum() {
        // Independent check of the whole convention: sum the bare interaction
        // over periodic images in growing spheres (vacuum boundary) and remove
        // the known surface term 2 pi |M|^2 / (3 V) to get the tinfoil value.
        let (pos, m, bx) = setup(4, 3.0, 2);
        let l = 3.0;
        let ew = ewald_total(&pos, &m, &bx, 1.4, 1.5, 12).energy;
        let total_m: DVec3 = m.iter().copied().sum();
        let surface = 2.0 * PI * total_m.length_squared() / (3.0 * bx.volume());
        let sum_in_sphere = |rmax: i32| {
            let mut e = 0.0;
            for a in -rmax..=rmax {
                for b in -rmax..=rmax {
                    for c in -rmax..=rmax {
                        if a * a + b * b + c * c > rmax * rmax {
                            continue;
                        }
                        let shift = l * DVec3::new(a as f64, b as f64, c as f64);
                        for i in 0..pos.len() {
                            for j in 0..pos.len() {
                                if (a, b, c) == (0, 0, 0) && i == j {
                                    continue;
                                }
                                e += 0.5 * pair::dipole(pos[i] - pos[j] + shift, m[i], m[j]).energy;
                            }
                        }
                    }
                }
            }
            e - surface
        };
        let (e30, e40) = (sum_in_sphere(30), sum_in_sphere(40));
        assert!((e40 - e30).abs() < 2e-3 * ew.abs(), "lattice sum not converged: {e30} {e40}");
        assert!((e40 - ew).abs() < 2e-3 * ew.abs(), "lattice {e40} vs Ewald {ew}");
    }

    #[test]
    fn pme_matches_exact_ewald() {
        // Errors are measured against the full dipolar interaction (real +
        // reciprocal + self), which is what the particles feel; the
        // reciprocal part alone is a small, smooth fraction of it.
        for (tol, order, rc) in [(1e-4, 8, 4.0), (1e-6, 8, 4.0), (1e-5, 8, 3.0), (1e-5, 6, 4.0)] {
            let (pos, m, bx) = lattice(8, 11.0, 3);
            let pme = Pme::new(PmeParams { rc, tol, order }, bx);
            let nmax = (2.0 * pme.alpha * screening_x(tol * 0.1) * 11.0 / (2.0 * PI)).ceil() as i32;
            let exact = ewald_total(&pos, &m, &bx, pme.alpha, rc, nmax);
            let recip_exact = ewald_reciprocal_exact(&pos, &m, &bx, pme.alpha, nmax);
            let recip = pme.reciprocal(&pos, &m);
            let mut approx = exact.clone();
            for i in 0..pos.len() {
                approx.force[i] += recip.force[i] - recip_exact.force[i];
                approx.torque[i] += recip.torque[i] - recip_exact.torque[i];
            }
            approx.energy += recip.energy - recip_exact.energy;
            let ee = ((approx.energy - exact.energy) / exact.energy).abs();
            let (ef, et) = (rel(&approx.force, &exact.force), rel(&approx.torque, &exact.torque));
            eprintln!("tol {tol:.0e} p={order} rc={rc} mesh {:?} alpha {:.3}: energy {ee:.2e} force {ef:.2e} torque {et:.2e}", pme.mesh, pme.alpha);
            // Energy is a small difference of large reciprocal and self terms,
            // so its relative error is larger; forces and torques drive the dynamics.
            assert!(ef < tol && et < tol, "tol {tol}: force/torque");
            assert!(ee < 5.0 * tol, "tol {tol}: energy");
        }
    }

    #[test]
    fn pme_error_drops_with_order() {
        let (pos, m, bx) = setup(200, 10.0, 4);
        let alpha = 0.9;
        let exact = ewald_reciprocal_exact(&pos, &m, &bx, alpha, 16);
        let err = |order| {
            let pme = Pme::with_alpha(PmeParams { rc: 4.0, tol: 1e-5, order }, bx, alpha);
            rel(&pme.reciprocal(&pos, &m).torque, &exact.torque)
        };
        let (e4, e6, e8) = (err(4), err(6), err(8));
        eprintln!("order 4/6/8: {e4:.2e} {e6:.2e} {e8:.2e}");
        assert!(e6 < e4 && e8 < e6);
    }

    #[test]
    fn pme_forces_are_minus_gradient() {
        let (mut pos, m, bx) = setup(40, 8.0, 5);
        let pme = Pme::new(PmeParams { rc: 3.5, tol: 1e-6, order: 6 }, bx);
        let r = pme.reciprocal(&pos, &m);
        let h = 1e-5;
        for (i, k) in [(0, 0), (7, 1), (23, 2)] {
            let x0 = pos[i][k];
            pos[i][k] = x0 + h;
            let ep = pme.reciprocal(&pos, &m).energy;
            pos[i][k] = x0 - h;
            let em = pme.reciprocal(&pos, &m).energy;
            pos[i][k] = x0;
            let g = (ep - em) / (2.0 * h);
            assert!((r.force[i][k] + g).abs() < 1e-6 * (1.0 + g.abs()), "{} vs {}", r.force[i][k], -g);
        }
    }

    #[test]
    #[ignore]
    fn scan_accuracy() {
        let (pos, m, bx) = setup(300, 10.0, 3);
        let alpha = alpha_for(4.0, 1e-6);
        let exact = ewald_reciprocal_exact(&pos, &m, &bx, alpha, 16);
        // Total dipolar force scale (real + reciprocal), for a fairer relative error.
        let mut total = exact.force.clone();
        for i in 0..pos.len() {
            for j in 0..pos.len() {
                let d = bx.delta(pos[i], pos[j]);
                if i != j && d.length() < 4.0 {
                    total[i] += pair::dipole_ewald_real(d, m[i], m[j], alpha).f_i;
                }
            }
        }
        for order in [6, 8] {
            for k in [32, 42, 54, 64] {
                let pme = Pme::with_mesh(PmeParams { rc: 4.0, tol: 1e-6, order }, bx, alpha, [k; 3]);
                let r = pme.reciprocal(&pos, &m);
                let num: f64 = r.force.iter().zip(&exact.force).map(|(a, b)| (*a - *b).length_squared()).sum();
                let den: f64 = total.iter().map(|b| b.length_squared()).sum();
                let etot = ewald_total(&pos, &m, &bx, alpha, 4.0, 16).energy;
                eprintln!("p={order} K={k}: recip force {:.2e}  vs total force {:.2e}  torque {:.2e}  dE/E_tot {:.2e}  dE {:.3e} E_rec {:.4}",
                    rel(&r.force, &exact.force), (num / den).sqrt(), rel(&r.torque, &exact.torque),
                    ((r.energy - exact.energy) / etot).abs(), r.energy - exact.energy, exact.energy);
            }
        }
    }

    #[test]
    #[ignore]
    fn profile_phases() {
        use std::time::Instant;
        for (per_side, side) in [(6, 10.0), (20, 34.0)] {
            let (pos, m, bx) = lattice(per_side, side, 1);
            let pme = Pme::new(PmeParams::default(), bx);
            let reps = 10;
            let time = |f: &mut dyn FnMut()| {
                f();
                let t = Instant::now();
                for _ in 0..reps {
                    f();
                }
                t.elapsed() / reps
            };
            let q = vec![0.5; pme.mesh[0] * pme.mesh[1] * pme.mesh[2]];
            let fft = time(&mut || drop(pme.forward(&q)));
            let spl = time(&mut || drop(pme.splines(&pos)));
            let full = time(&mut || drop(pme.reciprocal(&pos, &m)));
            eprintln!("N={} mesh {:?}: splines {spl:?}  forward fft {fft:?}  full reciprocal {full:?}", pos.len(), pme.mesh);
        }
    }
}
