//! Simulation box and a cell list for short-range pair searches.
use glam::DVec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Periodic in all three directions (minimum image).
    Periodic,
    /// Closed box with repulsive (WCA) walls; open-space electrostatics.
    Walls,
}

#[derive(Clone, Copy, Debug)]
pub struct SimBox {
    pub lo: DVec3,
    pub hi: DVec3,
    pub boundary: Boundary,
}

impl SimBox {
    pub fn cube(side: f64, boundary: Boundary) -> Self {
        let h = DVec3::splat(0.5 * side);
        SimBox { lo: -h, hi: h, boundary }
    }
    pub fn length(&self) -> DVec3 {
        self.hi - self.lo
    }
    pub fn volume(&self) -> f64 {
        let l = self.length();
        l.x * l.y * l.z
    }
    pub fn periodic(&self) -> bool {
        self.boundary == Boundary::Periodic
    }
    /// Displacement a - b (minimum image if periodic).
    #[inline]
    pub fn delta(&self, a: DVec3, b: DVec3) -> DVec3 {
        let d = a - b;
        if self.periodic() {
            let l = self.length();
            d - l * (d / l).round()
        } else {
            d
        }
    }
    /// Map into [lo, hi) if periodic; no-op otherwise.
    #[inline]
    pub fn wrap(&self, p: DVec3) -> DVec3 {
        if !self.periodic() {
            return p;
        }
        let l = self.length();
        let mut q = p - l * ((p - self.lo) / l).floor();
        for k in 0..3 {
            if q[k] >= self.hi[k] {
                q[k] = self.lo[k];
            }
        }
        q
    }
}

/// Visit every pair (i < j) closer than `rcut`, calling `f(i, j, r_i - r_j)`.
/// Uses a cell list with a half stencil, so each pair is visited once.
/// For periodic boxes `rcut` must be <= half the smallest box side.
pub fn for_each_pair<F: FnMut(usize, usize, DVec3)>(pos: &[DVec3], bx: &SimBox, rcut: f64, mut f: F) {
    let n = pos.len();
    let l = bx.length();
    let rc2 = rcut * rcut;
    let nc = [0, 1, 2].map(|k| ((l[k] / rcut).floor() as usize).clamp(1, 64));
    if bx.periodic() && nc.iter().any(|&c| c < 3) || n < 32 {
        // Box too small for a periodic cell list (or too few particles to bother).
        for i in 0..n {
            for j in i + 1..n {
                let r = bx.delta(pos[i], pos[j]);
                if r.length_squared() < rc2 {
                    f(i, j, r);
                }
            }
        }
        return;
    }
    let cs = DVec3::new(l.x / nc[0] as f64, l.y / nc[1] as f64, l.z / nc[2] as f64);
    let cell_of = |p: DVec3| -> [usize; 3] {
        let c = ((p - bx.lo) / cs).floor();
        [0, 1, 2].map(|k| (c[k].max(0.0) as usize).min(nc[k] - 1))
    };
    let lin = |c: [usize; 3]| (c[2] * nc[1] + c[1]) * nc[0] + c[0];
    let ncells = nc[0] * nc[1] * nc[2];

    // Counting sort of particles by cell.
    let mut start = vec![0usize; ncells + 1];
    let cells: Vec<usize> = pos.iter().map(|&p| lin(cell_of(p))).collect();
    for &c in &cells {
        start[c + 1] += 1;
    }
    for c in 0..ncells {
        start[c + 1] += start[c];
    }
    let mut fill = start.clone();
    let mut order = vec![0usize; n];
    for (i, &c) in cells.iter().enumerate() {
        order[fill[c]] = i;
        fill[c] += 1;
    }

    const HALF: [[i32; 3]; 13] = [
        [1, 0, 0], [-1, 1, 0], [0, 1, 0], [1, 1, 0],
        [-1, -1, 1], [0, -1, 1], [1, -1, 1], [-1, 0, 1], [0, 0, 1], [1, 0, 1],
        [-1, 1, 1], [0, 1, 1], [1, 1, 1],
    ];
    for cz in 0..nc[2] {
        for cy in 0..nc[1] {
            for cx in 0..nc[0] {
                let c = lin([cx, cy, cz]);
                let a = &order[start[c]..start[c + 1]];
                for (k, &i) in a.iter().enumerate() {
                    for &j in &a[k + 1..] {
                        let r = bx.delta(pos[i], pos[j]);
                        if r.length_squared() < rc2 {
                            if i < j { f(i, j, r) } else { f(j, i, -r) }
                        }
                    }
                }
                'stencil: for off in HALF {
                    let mut nb = [0usize; 3];
                    for k in 0..3 {
                        let v = [cx, cy, cz][k] as i32 + off[k];
                        let m = nc[k] as i32;
                        if bx.periodic() {
                            nb[k] = v.rem_euclid(m) as usize;
                        } else if v < 0 || v >= m {
                            continue 'stencil;
                        } else {
                            nb[k] = v as usize;
                        }
                    }
                    let c2 = lin(nb);
                    for &i in a {
                        for &j in &order[start[c2]..start[c2 + 1]] {
                            let r = bx.delta(pos[i], pos[j]);
                            if r.length_squared() < rc2 {
                                if i < j { f(i, j, r) } else { f(j, i, -r) }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn check(bx: SimBox, n: usize, rcut: f64) {
        let mut rng = Rng::new(3);
        let l = bx.length();
        let pos: Vec<DVec3> = (0..n)
            .map(|_| bx.lo + l * DVec3::new(rng.uniform(), rng.uniform(), rng.uniform()))
            .collect();
        let mut got = vec![];
        for_each_pair(&pos, &bx, rcut, |i, j, r| {
            assert!((r - bx.delta(pos[i], pos[j])).length() < 1e-12);
            got.push((i, j));
        });
        let mut want = vec![];
        for i in 0..n {
            for j in i + 1..n {
                if bx.delta(pos[i], pos[j]).length() < rcut {
                    want.push((i, j));
                }
            }
        }
        got.sort();
        assert_eq!(got, want);
    }

    #[test]
    fn cell_list_matches_brute_force() {
        // Every axis matters: an anisotropic box with an off-center origin
        // (the original octree bug only showed along one axis).
        let b = SimBox { lo: DVec3::new(-4.0, -1.0, 2.0), hi: DVec3::new(5.0, 7.5, 9.0), boundary: Boundary::Periodic };
        check(b, 800, 2.1);
        check(SimBox { boundary: Boundary::Walls, ..b }, 800, 2.1);
        check(SimBox::cube(6.0, Boundary::Periodic), 300, 3.0); // falls back to brute force
    }

    #[test]
    fn wrap_and_delta_periodic() {
        let b = SimBox { lo: DVec3::new(-4.0, -1.0, 2.0), hi: DVec3::new(5.0, 7.5, 9.0), boundary: Boundary::Periodic };
        for p in [DVec3::new(-4.5, 8.0, 1.0), DVec3::new(100.0, -100.0, 33.3), b.hi] {
            let q = b.wrap(p);
            for k in 0..3 {
                assert!(q[k] >= b.lo[k] && q[k] < b.hi[k], "{p:?} -> {q:?}");
                let s = (p[k] - q[k]) / b.length()[k];
                assert!((s - s.round()).abs() < 1e-9);
            }
        }
        let d = b.delta(DVec3::new(4.9, 7.4, 8.9), DVec3::new(-3.9, -0.9, 2.1));
        assert!((d - DVec3::splat(-0.2)).length() < 1e-12);
    }

    #[test]
    fn walls_do_not_wrap() {
        let b = SimBox::cube(10.0, Boundary::Walls);
        let p = DVec3::new(7.0, -9.0, 0.0);
        assert_eq!(b.wrap(p), p);
        assert_eq!(b.delta(DVec3::new(4.9, 0.0, 0.0), DVec3::new(-4.9, 0.0, 0.0)).x, 9.8);
        assert!((b.volume() - 1000.0).abs() < 1e-9);
    }

    #[test]
    fn cell_list_handles_tiny_and_empty_inputs() {
        let b = SimBox::cube(10.0, Boundary::Periodic);
        let mut count = 0;
        for_each_pair(&[], &b, 3.0, |_, _, _| count += 1);
        for_each_pair(&[DVec3::ZERO], &b, 3.0, |_, _, _| count += 1);
        assert_eq!(count, 0);
        // Two particles across the periodic boundary are neighbors.
        for_each_pair(&[DVec3::new(-4.9, 0.0, 0.0), DVec3::new(4.9, 0.0, 0.0)], &b, 1.0, |i, j, r| {
            assert_eq!((i, j), (0, 1));
            assert!((r.x - 0.2).abs() < 1e-12);
            count += 1;
        });
        assert_eq!(count, 1);
    }
}
