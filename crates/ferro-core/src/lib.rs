//! Ferrofluid simulation core: dipolar soft spheres with Langevin dynamics.
pub mod fmm;
pub mod geom;
pub mod multi;
pub mod pair;
pub mod pme;
pub mod par;
pub mod rng;
pub mod system;

pub use glam::DVec3;
pub use geom::{Boundary, SimBox};
pub use fmm::FmmParams;
pub use pme::PmeParams;
pub use pair::WCA_CUT;
pub use system::{side_for_fraction, Energies, Params, Solver, System};
