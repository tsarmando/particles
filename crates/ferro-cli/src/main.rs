//! Command-line driver for the ferrofluid simulation.
use clap::{Args, Parser, Subcommand, ValueEnum};
use ferro_core::fmm::{dipole_direct, Fmm};
use ferro_core::rng::Rng;
use ferro_core::{side_for_fraction, Boundary, DVec3, FmmParams, Params, PmeParams, SimBox, Solver, System};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Ferrofluid (dipolar soft sphere) molecular dynamics")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run a simulation, printing energies and optionally writing a trajectory.
    Run(RunArgs),
    /// Compare FMM accuracy and speed against the O(N^2) direct sum.
    FmmCheck(CheckArgs),
}

#[derive(Clone, Copy, ValueEnum)]
enum SolverKind {
    Cutoff,
    Direct,
    Fmm,
    /// Periodic Ewald sum with smooth particle-mesh Ewald.
    Pme,
}

#[derive(Clone, Copy, ValueEnum)]
enum BoundaryKind {
    Periodic,
    Walls,
}

#[derive(Args)]
struct RunArgs {
    /// Number of particles.
    #[arg(short, long, default_value_t = 1000)]
    n: usize,
    /// Volume fraction (sets a cubic box side); ignored if --side or --bounds is given.
    #[arg(long, default_value_t = 0.1)]
    phi: f64,
    /// Cubic box side length in particle diameters.
    #[arg(long)]
    side: Option<f64>,
    /// Box bounds xlo xhi ylo yhi zlo zhi (as in the original program).
    #[arg(long, num_args = 6, allow_negative_numbers = true)]
    bounds: Option<Vec<f64>>,
    #[arg(long, value_enum, default_value = "periodic")]
    boundary: BoundaryKind,
    #[arg(long, value_enum, default_value = "cutoff")]
    solver: SolverKind,
    /// Dipole cutoff radius (cutoff solver).
    #[arg(long, default_value_t = 4.0)]
    rc: f64,
    /// PME target relative accuracy (sets the Ewald splitting and mesh).
    #[arg(long, default_value_t = 1e-4)]
    tol: f64,
    /// PME B-spline order (4-8).
    #[arg(long, default_value_t = 8)]
    pme_order: usize,
    /// FMM expansion order.
    #[arg(long, default_value_t = 5)]
    order: usize,
    /// FMM opening angle.
    #[arg(long, default_value_t = 0.7)]
    theta: f64,
    /// Dipolar coupling constant lambda.
    #[arg(short, long, default_value_t = 3.0)]
    lambda: f64,
    /// Temperature.
    #[arg(long, default_value_t = 1.0)]
    kt: f64,
    /// Langevin friction (0 = energy-conserving dynamics).
    #[arg(long, default_value_t = 1.0)]
    gamma: f64,
    /// Applied field Hx Hy Hz.
    #[arg(long, num_args = 3, allow_negative_numbers = true)]
    field: Option<Vec<f64>>,
    #[arg(long, default_value_t = 0.002)]
    dt: f64,
    #[arg(short, long, default_value_t = 10000)]
    steps: usize,
    /// Report (and trajectory frame) interval.
    #[arg(long, default_value_t = 500)]
    every: usize,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Worker threads (default: all cores).
    #[arg(short = 't', long)]
    threads: Option<usize>,
    /// Extended-XYZ trajectory file (readable by OVITO / ASE).
    #[arg(short, long)]
    out: Option<String>,
}

#[derive(Args)]
struct CheckArgs {
    /// Particle counts to test.
    #[arg(short, long, num_args = 1.., default_values_t = [1000, 4000, 16000])]
    n: Vec<usize>,
    #[arg(long, default_value_t = 5)]
    order: usize,
    #[arg(long, default_value_t = 0.7)]
    theta: f64,
    #[arg(long, default_value_t = 16)]
    leaf: usize,
    #[arg(long, default_value_t = 0.1)]
    phi: f64,
    /// Worker threads (default: all cores).
    #[arg(short = 't', long)]
    threads: Option<usize>,
}

fn set_threads(t: Option<usize>) -> Result<(), String> {
    if let Some(t) = t {
        ferro_core::par::set_threads(t.max(1))?;
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::Run(a) => run(a),
        Cmd::FmmCheck(a) => fmm_check(a),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}

fn run(a: RunArgs) -> Result<(), String> {
    set_threads(a.threads)?;
    let boundary = match a.boundary {
        BoundaryKind::Periodic => Boundary::Periodic,
        BoundaryKind::Walls => Boundary::Walls,
    };
    let bx = if let Some(b) = &a.bounds {
        SimBox { lo: DVec3::new(b[0], b[2], b[4]), hi: DVec3::new(b[1], b[3], b[5]), boundary }
    } else {
        SimBox::cube(a.side.unwrap_or_else(|| side_for_fraction(a.n, a.phi)), boundary)
    };
    let solver = match a.solver {
        SolverKind::Cutoff => Solver::Cutoff { rc: a.rc },
        SolverKind::Direct => Solver::Direct,
        SolverKind::Fmm => Solver::Fmm(FmmParams { order: a.order, theta: a.theta, leaf_size: 16 }),
        SolverKind::Pme => Solver::Pme(PmeParams { rc: a.rc, tol: a.tol, order: a.pme_order }),
    };
    let field = a.field.as_ref().map_or(DVec3::ZERO, |f| DVec3::new(f[0], f[1], f[2]));
    let p = Params { n: a.n, bx, lambda: a.lambda, kt: a.kt, gamma: a.gamma, dt: a.dt, field, solver, seed: a.seed };
    let mut sys = System::new(p)?;
    let l = bx.length();
    eprintln!(
        "N={} box={:.2}x{:.2}x{:.2} phi={:.3} lambda={} kT={} gamma={} solver={:?} threads={}",
        a.n, l.x, l.y, l.z, a.n as f64 * std::f64::consts::PI / 6.0 / bx.volume(), a.lambda, a.kt, a.gamma, solver, ferro_core::par::threads()
    );
    let mut out = match &a.out {
        Some(path) => Some(BufWriter::new(File::create(path).map_err(|e| format!("{path}: {e}"))?)),
        None => None,
    };
    println!("#{:>9} {:>9} {:>11} {:>11} {:>11} {:>11} {:>11} {:>8} {:>8}", "step", "time", "KE/N", "KErot/N", "Udip/N", "Uwca/N", "Etot/N", "Mz", "|M|");
    let every = a.every.max(1);
    let t0 = Instant::now();
    for s in 0..=a.steps {
        if s % every == 0 {
            let e = sys.energies();
            let n = a.n as f64;
            let m = sys.magnetization();
            println!(
                "{:>10} {:>9.3} {:>11.5} {:>11.5} {:>11.5} {:>11.5} {:>11.5} {:>8.4} {:>8.4}",
                s, sys.time(), e.kinetic / n, e.rotational / n, e.dipole / n, e.wca / n, e.total() / n, m.z, m.length()
            );
            if let Some(w) = out.as_mut() {
                write_frame(w, &sys).map_err(|e| e.to_string())?;
            }
        }
        if s < a.steps {
            sys.step();
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("{} steps in {:.2}s ({:.1} steps/s)", a.steps, secs, a.steps as f64 / secs);
    Ok(())
}

fn write_frame(w: &mut impl Write, s: &System) -> std::io::Result<()> {
    let bx = s.params.bx;
    let l = bx.length();
    let pbc = if bx.periodic() { "T T T" } else { "F F F" };
    writeln!(w, "{}", s.pos.len())?;
    writeln!(
        w,
        "Lattice=\"{} 0 0 0 {} 0 0 0 {}\" Origin=\"{} {} {}\" pbc=\"{pbc}\" Properties=species:S:1:pos:R:3:dipole:R:3 Time={}",
        l.x, l.y, l.z, bx.lo.x, bx.lo.y, bx.lo.z, s.time()
    )?;
    for (r, u) in s.pos.iter().zip(&s.u) {
        writeln!(w, "P {:.5} {:.5} {:.5} {:.5} {:.5} {:.5}", r.x, r.y, r.z, u.x, u.y, u.z)?;
    }
    Ok(())
}

fn fmm_check(a: CheckArgs) -> Result<(), String> {
    set_threads(a.threads)?;
    println!("{:>8} {:>10} {:>10} {:>8} {:>10} {:>10} {:>10}", "N", "direct_ms", "fmm_ms", "speedup", "force_err", "torque_err", "energy_err");
    for &n in &a.n {
        let side = side_for_fraction(n, a.phi);
        let mut rng = Rng::new(n as u64);
        let pos: Vec<DVec3> = (0..n).map(|_| side * DVec3::new(rng.uniform(), rng.uniform(), rng.uniform())).collect();
        let m: Vec<DVec3> = (0..n).map(|_| 3f64.sqrt() * rng.unit_vector()).collect();
        let t = Instant::now();
        let d = dipole_direct(&pos, &m);
        let td = t.elapsed().as_secs_f64() * 1e3;
        let mut fmm = Fmm::new(FmmParams { order: a.order, theta: a.theta, leaf_size: a.leaf });
        fmm.evaluate(&pos, &m); // warm-up (allocations)
        let t = Instant::now();
        let f = fmm.evaluate(&pos, &m);
        let tf = t.elapsed().as_secs_f64() * 1e3;
        let rel = |x: &[DVec3], y: &[DVec3]| {
            let num: f64 = x.iter().zip(y).map(|(a, b)| (*a - *b).length_squared()).sum();
            let den: f64 = y.iter().map(|b| b.length_squared()).sum();
            (num / den).sqrt()
        };
        println!(
            "{:>8} {:>10.1} {:>10.1} {:>8.1} {:>10.2e} {:>10.2e} {:>10.2e}",
            n, td, tf, td / tf, rel(&f.force, &d.force), rel(&f.torque, &d.torque), ((f.energy - d.energy) / d.energy).abs()
        );
    }
    Ok(())
}
