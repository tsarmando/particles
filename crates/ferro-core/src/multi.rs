//! Multi-index bookkeeping for Cartesian Taylor expansions up to total order P.
//!
//! Conventions (G(x) = 1/|x|, dipole sources):
//!  * multipole moments are stored scaled: Qs_b = sum_j sum_k m_jk h^(b-e_k)/(b-e_k)!,
//!    with h = r_j - c, so that phi(x) = sum_b (-1)^|b| b! Qs_b / b! d^b G(x - c)
//!  * local expansions are stored as derivatives: L_a = d^a phi(c)
//!  * `taylor_inv_r` gives a_g = d^g G(x) / g!

pub const NONE: u32 = u32::MAX;

#[derive(Debug)]
pub struct Multi {
    pub p: usize,
    pub idx: Vec<[u8; 3]>,
    pub deg: Vec<u8>,
    lookup: Vec<u32>,
    pub inv_fact: Vec<f64>,
    /// down1[g][k] = index of g - e_k (or NONE)
    pub down1: Vec<[u32; 3]>,
    /// (parent index, axis) such that g = parent + e_axis; entry 0 unused.
    pub build: Vec<(u32, u8)>,
    /// Pairs (lo, hi, hi - lo) with lo <= hi componentwise (shifts, M2M, L2L).
    pub shift: Vec<(u32, u32, u32)>,
    /// M2L terms (a, b, a+b, (-1)^|b| (a+b)!, (-1)^(|a|+|b|)) for |b| >= 1, |a|+|b| <= p.
    pub m2l: Vec<(u32, u32, u32, f64, f64)>,
}

fn fact(n: usize) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

impl Multi {
    pub fn new(p: usize) -> Self {
        assert!((2..=20).contains(&p), "expansion order must be in 2..=20");
        let mut idx = vec![];
        for d in 0..=p {
            for a in (0..=d).rev() {
                for b in (0..=d - a).rev() {
                    idx.push([a as u8, b as u8, (d - a - b) as u8]);
                }
            }
        }
        let s = p + 1;
        let mut lookup = vec![NONE; s * s * s];
        for (i, g) in idx.iter().enumerate() {
            lookup[(g[0] as usize * s + g[1] as usize) * s + g[2] as usize] = i as u32;
        }
        let get = |g: [i32; 3]| -> u32 {
            if g.iter().any(|&c| c < 0) || g.iter().sum::<i32>() > p as i32 {
                NONE
            } else {
                lookup[(g[0] as usize * s + g[1] as usize) * s + g[2] as usize]
            }
        };
        let gi = |g: [u8; 3]| [g[0] as i32, g[1] as i32, g[2] as i32];
        let deg: Vec<u8> = idx.iter().map(|g| g[0] + g[1] + g[2]).collect();
        let inv_fact = idx.iter().map(|g| 1.0 / (fact(g[0] as usize) * fact(g[1] as usize) * fact(g[2] as usize))).collect();
        let down1: Vec<[u32; 3]> = idx
            .iter()
            .map(|&g| {
                let g = gi(g);
                [0, 1, 2].map(|k| {
                    let mut h = g;
                    h[k] -= 1;
                    get(h)
                })
            })
            .collect();
        let build = (0..idx.len())
            .map(|i| match (0..3).find(|&k| down1[i][k] != NONE) {
                Some(k) => (down1[i][k], k as u8),
                None => (NONE, 0),
            })
            .collect();
        let mut shift = vec![];
        let mut m2l = vec![];
        for (hi_i, &hi) in idx.iter().enumerate() {
            for (lo_i, &lo) in idx.iter().enumerate() {
                let d = [0, 1, 2].map(|k| hi[k] as i32 - lo[k] as i32);
                let di = get(d);
                if di != NONE {
                    shift.push((lo_i as u32, hi_i as u32, di));
                }
            }
        }
        for (a_i, &a) in idx.iter().enumerate() {
            for (b_i, &b) in idx.iter().enumerate() {
                let (da, db) = (deg[a_i] as usize, deg[b_i] as usize);
                if db == 0 || da + db > p {
                    continue;
                }
                let ab = [0, 1, 2].map(|k| a[k] as i32 + b[k] as i32);
                let abi = get(ab);
                let f = fact(ab[0] as usize) * fact(ab[1] as usize) * fact(ab[2] as usize);
                let sb = if db % 2 == 0 { 1.0 } else { -1.0 };
                let sab = if (da + db) % 2 == 0 { 1.0 } else { -1.0 };
                m2l.push((a_i as u32, b_i as u32, abi, sb * f, sab));
            }
        }
        Multi { p, idx, deg, lookup, inv_fact, down1, build, shift, m2l }
    }

    pub fn len(&self) -> usize {
        self.idx.len()
    }

    pub fn is_empty(&self) -> bool {
        self.idx.is_empty()
    }

    pub fn index(&self, g: [usize; 3]) -> u32 {
        let s = self.p + 1;
        if g.iter().sum::<usize>() > self.p {
            return NONE;
        }
        self.lookup[(g[0] * s + g[1]) * s + g[2]]
    }

    /// out[g] = h^g / g!
    pub fn scaled_monomials(&self, h: glam::DVec3, out: &mut [f64]) {
        out[0] = 1.0;
        for i in 1..self.len() {
            let (par, k) = self.build[i];
            // h^g/g! = h^(g-e_k)/(g-e_k)! * h_k / g_k
            out[i] = out[par as usize] * h[k as usize] / self.idx[i][k as usize] as f64;
        }
    }

    /// out[g] = (1/g!) d^g (1/|x|), via the recurrence
    /// n r^2 a_g + (2n-1) sum_i x_i a_{g-e_i} + (n-1) sum_i a_{g-2e_i} = 0.
    pub fn taylor_inv_r(&self, x: glam::DVec3, out: &mut [f64]) {
        let r2 = x.length_squared();
        out[0] = 1.0 / r2.sqrt();
        for i in 1..self.len() {
            let n = self.deg[i] as f64;
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            for k in 0..3 {
                let d1 = self.down1[i][k];
                if d1 != NONE {
                    s1 += x[k] * out[d1 as usize];
                    let d2 = self.down1[d1 as usize][k];
                    if d2 != NONE {
                        s2 += out[d2 as usize];
                    }
                }
            }
            out[i] = -((2.0 * n - 1.0) * s1 + (n - 1.0) * s2) / (n * r2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    #[test]
    fn taylor_coefficients_match_closed_forms() {
        let m = Multi::new(6);
        let x = DVec3::new(0.7, -1.2, 0.4);
        let mut a = vec![0.0; m.len()];
        m.taylor_inv_r(x, &mut a);
        let r = x.length();
        let id = |g| m.index(g) as usize;
        assert!((a[id([1, 0, 0])] + x.x / r.powi(3)).abs() < 1e-14);
        // d2/dx dy (1/r) = 3xy / r^5
        assert!((a[id([1, 1, 0])] - 3.0 * x.x * x.y / r.powi(5)).abs() < 1e-13);
        // (1/2) d2/dz2 (1/r) = (3z^2 - r^2) / (2 r^5)
        assert!((a[id([0, 0, 2])] - (3.0 * x.z * x.z - r * r) / (2.0 * r.powi(5))).abs() < 1e-13);
        // Check a 6th-order coefficient against Taylor expansion of 1/|x + h| numerically:
        // sum_g a_g h^g should match 1/|x+h| to high order for small h.
        let h = DVec3::new(0.01, 0.02, -0.015);
        let mut mono = vec![0.0; m.len()];
        m.scaled_monomials(h, &mut mono);
        let approx: f64 = (0..m.len()).map(|i| a[i] * mono[i] / m.inv_fact[i]).sum();
        assert!((approx - 1.0 / (x + h).length()).abs() < 1e-11);
    }

    #[test]
    fn table_sizes() {
        for p in 2..=10 {
            let m = Multi::new(p);
            assert_eq!(m.len(), (p + 1) * (p + 2) * (p + 3) / 6);
            assert_eq!(m.idx[0], [0, 0, 0]);
            // Degree-sorted, so the recurrence can run in index order.
            assert!(m.deg.windows(2).all(|w| w[0] <= w[1]));
        }
    }

    #[test]
    fn multipole_shift_is_exact_for_a_single_dipole() {
        // P2M at c1 then M2M to c2 must equal P2M directly at c2 (the shift is
        // exact for moments up to the truncation order).
        let m = Multi::new(6);
        let n = m.len();
        let (y, mom) = (DVec3::new(0.3, -0.2, 0.1), DVec3::new(0.7, 0.1, -0.4));
        let p2m = |c: DVec3| {
            let mut mono = vec![0.0; n];
            m.scaled_monomials(y - c, &mut mono);
            let mut q = vec![0.0; n];
            for b in 1..n {
                for k in 0..3 {
                    let d = m.down1[b][k];
                    if d != NONE {
                        q[b] += mom[k] * mono[d as usize];
                    }
                }
            }
            q
        };
        let (c1, c2) = (DVec3::new(0.25, -0.25, 0.25), DVec3::new(0.5, -0.5, 0.0));
        let q1 = p2m(c1);
        let mut mono = vec![0.0; n];
        m.scaled_monomials(c1 - c2, &mut mono);
        let mut q2 = vec![0.0; n];
        for &(lo, hi, d) in &m.shift {
            q2[hi as usize] += q1[lo as usize] * mono[d as usize];
        }
        let direct = p2m(c2);
        for i in 0..n {
            assert!((q2[i] - direct[i]).abs() < 1e-13, "term {i}");
        }
    }
}
