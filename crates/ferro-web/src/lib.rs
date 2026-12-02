//! WebAssembly bindings for the ferrofluid simulation.
use ferro_core::{side_for_fraction, Boundary, DVec3, FmmParams, Params, PmeParams, SimBox, Solver, System};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Sim {
    sys: System,
}

fn solver_from(name: &str, rc: f64) -> Result<Solver, JsError> {
    match name {
        "cutoff" => Ok(Solver::Cutoff { rc }),
        "direct" => Ok(Solver::Direct),
        "fmm" => Ok(Solver::Fmm(FmmParams::default())),
        "pme" => Ok(Solver::Pme(PmeParams { rc, ..Default::default() })),
        _ => Err(JsError::new(&format!("unknown solver {name}"))),
    }
}

#[wasm_bindgen]
impl Sim {
    /// Create a simulation. `solver` is "cutoff", "pme", "direct" or "fmm";
    /// "pme" needs a periodic box, "direct" and "fmm" need `walls = true`.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(n: usize, phi: f64, walls: bool, solver: &str, rc: f64, lambda: f64, kt: f64, gamma: f64, seed: u64) -> Result<Sim, JsError> {
        let boundary = if walls { Boundary::Walls } else { Boundary::Periodic };
        let p = Params {
            n,
            bx: SimBox::cube(side_for_fraction(n, phi), boundary),
            lambda,
            kt,
            gamma,
            dt: 0.002,
            field: DVec3::ZERO,
            solver: solver_from(solver, rc)?,
            seed,
        };
        Ok(Sim { sys: System::new(p).map_err(|e| JsError::new(&e))? })
    }

    pub fn step(&mut self, n: usize) {
        self.sys.run(n);
    }

    pub fn n(&self) -> usize {
        self.sys.params.n
    }

    /// Box side length (the box is a cube centered on the origin).
    pub fn side(&self) -> f64 {
        self.sys.params.bx.length().x
    }

    /// Positions as a flat [x0, y0, z0, x1, ...] array.
    pub fn positions(&self) -> Vec<f32> {
        self.sys.pos.iter().flat_map(|p| [p.x as f32, p.y as f32, p.z as f32]).collect()
    }

    /// Unit dipole orientations, flat like `positions`.
    pub fn orientations(&self) -> Vec<f32> {
        self.sys.u.iter().flat_map(|u| [u.x as f32, u.y as f32, u.z as f32]).collect()
    }

    /// [time, KE/N, KErot/N, Udip/N, Uwca/N, Ufield/N, Etot/N, Mx, My, Mz]
    pub fn stats(&self) -> Vec<f64> {
        let e = self.sys.energies();
        let n = self.sys.params.n as f64;
        let m = self.sys.magnetization();
        vec![self.sys.time(), e.kinetic / n, e.rotational / n, e.dipole / n, e.wca / n, e.field / n, e.total() / n, m.x, m.y, m.z]
    }

    pub fn set_lambda(&mut self, v: f64) -> Result<(), JsError> {
        self.update(|p| p.lambda = v)
    }
    pub fn set_kt(&mut self, v: f64) -> Result<(), JsError> {
        self.update(|p| p.kt = v)
    }
    pub fn set_gamma(&mut self, v: f64) -> Result<(), JsError> {
        self.update(|p| p.gamma = v)
    }
    pub fn set_field(&mut self, x: f64, y: f64, z: f64) -> Result<(), JsError> {
        self.update(|p| p.field = DVec3::new(x, y, z))
    }
    pub fn set_solver(&mut self, name: &str, rc: f64) -> Result<(), JsError> {
        let s = solver_from(name, rc)?;
        self.update(|p| p.solver = s)
    }

    fn update(&mut self, f: impl FnOnce(&mut Params)) -> Result<(), JsError> {
        let mut p = self.sys.params;
        f(&mut p);
        self.sys.update_params(p).map_err(|e| JsError::new(&e))
    }
}
