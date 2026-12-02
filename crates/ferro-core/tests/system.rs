//! Integration tests through the public API.
use ferro_core::*;

fn base() -> Params {
    Params { n: 216, bx: SimBox::cube(10.0, Boundary::Periodic), ..Default::default() }
}

#[test]
fn validation_rejects_bad_parameters() {
    let walls = SimBox::cube(10.0, Boundary::Walls);
    let bad = [
        Params { n: 0, ..base() },
        Params { dt: 0.0, ..base() },
        Params { dt: f64::NAN, ..base() },
        Params { lambda: -1.0, ..base() },
        Params { solver: Solver::Cutoff { rc: 6.0 }, ..base() }, // > L/2
        Params { solver: Solver::Cutoff { rc: 1.0 }, ..base() }, // < WCA range
        Params { solver: Solver::Direct, ..base() },              // periodic
        Params { solver: Solver::Fmm(FmmParams::default()), ..base() },
        Params { bx: walls, solver: Solver::Pme(PmeParams::default()), ..base() }, // needs periodic
        Params { solver: Solver::Pme(PmeParams { rc: 6.0, ..Default::default() }), ..base() },
        Params { solver: Solver::Pme(PmeParams { order: 3, ..Default::default() }), ..base() },
        Params { n: 5000, ..base() },                              // doesn't fit
        Params { bx: SimBox { hi: DVec3::new(5.0, -6.0, 5.0), ..walls }, ..base() },
    ];
    for (i, p) in bad.iter().enumerate() {
        assert!(System::new(*p).is_err(), "case {i} should be rejected");
    }
    assert!(System::new(Params { bx: walls, solver: Solver::Direct, ..base() }).is_ok());
}

#[test]
fn same_seed_gives_identical_trajectories() {
    let mut a = System::new(base()).unwrap();
    let mut b = System::new(base()).unwrap();
    let mut c = System::new(Params { seed: 2, ..base() }).unwrap();
    a.run(200);
    b.run(200);
    c.run(200);
    assert_eq!(a.pos, b.pos);
    assert_eq!(a.u, b.u);
    assert_ne!(a.pos, c.pos);
}

#[test]
fn initial_state_is_sane() {
    for boundary in [Boundary::Periodic, Boundary::Walls] {
        let s = System::new(Params { n: 500, bx: SimBox::cube(12.0, boundary), ..base() }).unwrap();
        let mom: DVec3 = s.vel.iter().copied().sum();
        assert!(mom.length() < 1e-9);
        for i in 0..s.pos.len() {
            assert!((s.u[i].length() - 1.0).abs() < 1e-12);
            assert!(s.omega[i].dot(s.u[i]).abs() < 1e-12);
            for j in i + 1..s.pos.len() {
                assert!(s.params.bx.delta(s.pos[i], s.pos[j]).length() > 0.9);
            }
        }
    }
}

#[test]
fn newtons_third_law_for_every_solver() {
    let walls = SimBox::cube(10.0, Boundary::Walls);
    for (bx, solver) in [
        (SimBox::cube(10.0, Boundary::Periodic), Solver::Cutoff { rc: 4.0 }),
        (walls, Solver::Direct),
        (walls, Solver::Fmm(FmmParams::default())),
    ] {
        // No walls in the sum: check interparticle forces only (walls push).
        let mut s = System::new(Params { bx, solver, ..base() }).unwrap();
        s.run(100);
        s.compute_forces();
        let net: DVec3 = s.force.iter().copied().sum();
        let wall: DVec3 = s
            .pos
            .iter()
            .map(|p| {
                if !bx.periodic() {
                    let mut f = DVec3::ZERO;
                    for k in 0..3 {
                        f[k] += pair::wca_wall(p[k] - bx.lo[k], 0.5).0 - pair::wca_wall(bx.hi[k] - p[k], 0.5).0;
                    }
                    f
                } else {
                    DVec3::ZERO
                }
            })
            .sum();
        let scale: f64 = s.force.iter().map(|f| f.length()).sum();
        assert!((net - wall).length() < 1e-4 * scale, "{solver:?}: {:?}", net - wall);
    }
}

#[test]
fn momentum_conserved_without_thermostat_in_periodic_box() {
    let mut s = System::new(Params { gamma: 0.0, ..base() }).unwrap();
    s.run(500);
    let mom: DVec3 = s.vel.iter().copied().sum();
    assert!(mom.length() < 1e-9, "{mom:?}");
}

#[test]
fn walls_keep_particles_inside() {
    let bx = SimBox::cube(9.0, Boundary::Walls);
    let mut s = System::new(Params { n: 300, bx, kt: 3.0, lambda: 5.0, ..base() }).unwrap();
    for _ in 0..20 {
        s.run(50);
        for p in &s.pos {
            assert!(p.cmpge(bx.lo).all() && p.cmple(bx.hi).all(), "{p:?}");
        }
    }
}

#[test]
fn solvers_agree_for_large_cutoff() {
    // With all particles inside the cutoff's unswitched range, cutoff = direct = FMM.
    let bx = SimBox::cube(5.0, Boundary::Walls);
    let mk = |solver| System::new(Params { n: 60, bx, solver, ..base() }).unwrap();
    let a = mk(Solver::Direct);
    let b = mk(Solver::Cutoff { rc: 20.0 });
    let c = mk(Solver::Fmm(FmmParams { order: 10, theta: 0.5, leaf_size: 4 }));
    let (ea, eb, ec) = (a.energies().dipole, b.energies().dipole, c.energies().dipole);
    assert!((ea - eb).abs() < 1e-10 * ea.abs(), "{ea} {eb}");
    assert!((ea - ec).abs() < 1e-6 * ea.abs(), "{ea} {ec}");
    for i in 0..60 {
        assert!((a.torque[i] - b.torque[i]).length() < 1e-9);
        assert!((a.torque[i] - c.torque[i]).length() < 1e-5);
    }
}

#[test]
fn update_params_rules() {
    let mut s = System::new(base()).unwrap();
    assert!(s.update_params(Params { n: 100, ..s.params }).is_err());
    assert!(s.update_params(Params { solver: Solver::Direct, ..s.params }).is_err());
    let e0 = s.energies().dipole;
    s.update_params(Params { lambda: 2.0 * s.params.lambda, ..s.params }).unwrap();
    // Dipole energy is proportional to lambda at fixed configuration.
    assert!((s.energies().dipole - 2.0 * e0).abs() < 1e-9 * e0.abs());
}

#[test]
fn no_dipoles_no_dipole_energy_or_torque() {
    let s = System::new(Params { lambda: 0.0, field: DVec3::Z, ..base() }).unwrap();
    assert_eq!(s.energies().dipole, 0.0);
    assert!(s.torque.iter().all(|t| *t == DVec3::ZERO));
}

#[test]
fn zeeman_energy_and_torque() {
    let s = System::new(Params { n: 1, field: DVec3::new(0.0, 0.0, 2.0), lambda: 4.0, ..base() }).unwrap();
    let u = s.u[0];
    // U = -mu u.H with mu = sqrt(lambda) = 2; torque = mu u x H.
    assert!((s.energies().field + 2.0 * u.dot(DVec3::new(0.0, 0.0, 2.0))).abs() < 1e-12);
    assert!((s.torque[0] - 2.0 * u.cross(DVec3::new(0.0, 0.0, 2.0))).length() < 1e-12);
}

#[test]
fn side_for_fraction_roundtrip() {
    let side = side_for_fraction(1000, 0.2);
    let phi = 1000.0 * std::f64::consts::PI / 6.0 / side.powi(3);
    assert!((phi - 0.2).abs() < 1e-12);
}
