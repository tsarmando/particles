//! GPU vs CPU. Each test is skipped (with a note) if no adapter is found,
//! unless FERRO_REQUIRE_GPU is set.
//! Pick an adapter with WGPU_ADAPTER_NAME, e.g. "llvmpipe" for Mesa's
//! software Vulkan.
use ferro_core::{Boundary, DVec3, Params, SimBox, Solver, System};
use ferro_gpu::{blocking, GpuSim, Neighbors};

fn gpu_or_skip(sys: &System) -> Option<GpuSim> {
    match blocking::from_system(sys) {
        Ok(g) => Some(g),
        // CI sets FERRO_REQUIRE_GPU=1 so a missing adapter fails instead of
        // silently skipping every test.
        Err(e) if e.starts_with("no GPU adapter") && std::env::var_os("FERRO_REQUIRE_GPU").is_none() => {
            eprintln!("skipping: {e}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

fn rel(a: &[DVec3], b: &[DVec3]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (*x - *y).length_squared()).sum();
    let den: f64 = b.iter().map(|y| y.length_squared()).sum();
    (num / den).sqrt()
}

fn cases() -> Vec<(&'static str, Params)> {
    let base = Params { n: 1000, lambda: 4.0, field: DVec3::new(0.3, -0.2, 1.5), ..Default::default() };
    let side = base.bx.length().x;
    vec![
        ("cutoff, periodic (cells)", Params { bx: SimBox::cube(side, Boundary::Periodic), solver: Solver::Cutoff { rc: 4.0 }, ..base }),
        ("cutoff, walls (cells)", Params { bx: SimBox::cube(side, Boundary::Walls), solver: Solver::Cutoff { rc: 4.0 }, ..base }),
        ("direct, walls (all pairs)", Params { bx: SimBox::cube(side, Boundary::Walls), solver: Solver::Direct, ..base }),
        // Box under 3 cells wide: all-pairs with minimum image and a cutoff.
        ("cutoff, small periodic (all pairs)", Params { n: 200, bx: SimBox::cube(9.0, Boundary::Periodic), solver: Solver::Cutoff { rc: 4.0 }, ..base }),
        // Anisotropic, off-center box: every axis is different.
        ("cutoff, anisotropic periodic", Params {
            bx: SimBox { lo: DVec3::new(-3.0, 2.0, -11.0), hi: DVec3::new(14.0, 15.5, 9.0), boundary: Boundary::Periodic },
            solver: Solver::Cutoff { rc: 3.5 },
            ..base
        }),
    ]
}

#[test]
fn forces_and_energies_match_cpu() {
    for (name, p) in cases() {
        let mut cpu = System::new(p).unwrap();
        cpu.run(200); // a fluid-like configuration, not the lattice
        cpu.compute_forces();
        let Some(gpu) = gpu_or_skip(&cpu) else { return };
        let s = blocking::read(&gpu).unwrap();
        let e_cpu = cpu.energies();
        let (ef, et) = (rel(&s.force, &cpu.force), rel(&s.torque, &cpu.torque));
        let ed = ((s.energies.dipole - e_cpu.dipole) / e_cpu.dipole).abs();
        let ew = ((s.energies.wca - e_cpu.wca) / e_cpu.wca.max(1e-12)).abs();
        let ez = ((s.energies.field - e_cpu.field) / e_cpu.field).abs();
        eprintln!("{name} [{:?}, {}]: force {ef:.1e} torque {et:.1e} U_dip {ed:.1e} U_wca {ew:.1e} U_field {ez:.1e}",
            gpu.neighbors, gpu.adapter_info.name);
        assert!(!s.overflow, "{name}: cell overflow");
        assert!(ef < 2e-5 && et < 2e-5, "{name}: force {ef} torque {et}");
        assert!(ed < 2e-5 && ew < 1e-4 && ez < 1e-5, "{name}: energies {ed} {ew} {ez}");
    }
}

#[test]
fn neighbor_layout_choice() {
    for (name, p) in cases() {
        let cpu = System::new(p).unwrap();
        let Some(gpu) = gpu_or_skip(&cpu) else { return };
        let cells = matches!(gpu.neighbors, Neighbors::Cells { .. });
        assert_eq!(cells, name.contains("cells") || name.contains("anisotropic"), "{name}");
    }
}

#[test]
fn energy_is_conserved_without_thermostat() {
    let p = Params { n: 1000, lambda: 3.0, gamma: 0.0, solver: Solver::Cutoff { rc: 4.0 }, ..Default::default() };
    let Some(mut gpu) = gpu_or_skip(&System::new(p).unwrap()) else { return };
    let e0 = blocking::read(&gpu).unwrap().energies.total();
    gpu.step(4000);
    let s = blocking::read(&gpu).unwrap();
    let drift = (s.energies.total() - e0) / p.n as f64;
    eprintln!("NVE on GPU, 4000 steps: drift per particle {drift:.2e}");
    // f32 arithmetic: looser than the CPU bound (2e-3 over 2000 steps).
    assert!(drift.abs() < 5e-3);
    assert!(s.u.iter().all(|u| (u.length() - 1.0).abs() < 1e-5));
}

#[test]
fn thermostat_gives_equipartition() {
    let p = Params { n: 4000, lambda: 0.0, kt: 1.5, ..Default::default() };
    let Some(mut gpu) = gpu_or_skip(&System::new(p).unwrap()) else { return };
    gpu.step(2000);
    let (mut kin, mut rot) = (0.0, 0.0);
    let samples = 50;
    for _ in 0..samples {
        gpu.step(40);
        let e = blocking::read(&gpu).unwrap().energies;
        kin += e.kinetic;
        rot += e.rotational;
    }
    let n = (p.n * samples) as f64;
    eprintln!("GPU equipartition: KE/N {:.4} (want 2.25), KErot/N {:.4} (want 1.5)", kin / n, rot / n);
    assert!((kin / n - 2.25).abs() < 0.03 * 2.25);
    assert!((rot / n - 1.5).abs() < 0.03 * 1.5);
}

#[test]
fn same_statistics_as_cpu() {
    // Different RNG streams and precision, same physics: equilibrium averages
    // of the dipolar energy and field-induced magnetization must agree.
    let p = Params { n: 1000, lambda: 4.0, field: DVec3::new(0.0, 0.0, 1.0), solver: Solver::Cutoff { rc: 4.0 }, ..Default::default() };
    let mut cpu = System::new(p).unwrap();
    let Some(mut gpu) = gpu_or_skip(&cpu) else { return };
    cpu.run(3000);
    gpu.step(3000);
    let (mut uc, mut ug, mut mc, mut mg) = (0.0, 0.0, 0.0, 0.0);
    let samples = 40;
    for _ in 0..samples {
        cpu.run(100);
        gpu.step(100);
        let s = blocking::read(&gpu).unwrap();
        uc += cpu.energies().dipole;
        ug += s.energies.dipole;
        mc += cpu.magnetization().z;
        mg += s.magnetization().z;
    }
    let n = (p.n * samples) as f64;
    let (uc, ug, mc, mg) = (uc / n, ug / n, mc / samples as f64, mg / samples as f64);
    eprintln!("U_dip/N cpu {uc:.4} gpu {ug:.4};  Mz cpu {mc:.4} gpu {mg:.4}");
    assert!((uc - ug).abs() < 0.05 * uc.abs());
    assert!((mc - mg).abs() < 0.05);
}

#[test]
fn unsupported_solvers_are_rejected() {
    let p = Params { solver: Solver::Pme(Default::default()), ..Default::default() };
    match blocking::new(p) {
        Err(e) => assert!(e.contains("PME") || e.starts_with("no GPU adapter"), "{e}"),
        Ok(_) => panic!("PME should be rejected"),
    }
}

#[test]
fn live_parameter_changes() {
    let p = Params { n: 1000, ..Default::default() };
    let Some(mut gpu) = gpu_or_skip(&System::new(p).unwrap()) else { return };
    gpu.step(10);
    let e1 = blocking::read(&gpu).unwrap().energies.dipole;
    gpu.update_params(Params { lambda: 2.0 * p.lambda, ..p }).unwrap();
    let e2 = blocking::read(&gpu).unwrap().energies.dipole;
    assert!((e2 - 2.0 * e1).abs() < 1e-4 * e1.abs(), "{e1} {e2}");
    assert!(gpu.update_params(Params { n: 10, ..p }).is_err());
}
