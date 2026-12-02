# Ferrofluid simulation

[![CI](https://github.com/tsarmando/particles/actions/workflows/ci.yml/badge.svg)](https://github.com/tsarmando/particles/actions/workflows/ci.yml)

![Web viewer: 800 dipolar particles forming chains along an applied field](web/screenshot.png)

**Live demo: https://tsarmando.github.io/particles/** (runs in your browser; tick *GPU* for WebGPU in Chrome/Edge)

Molecular dynamics of a ferrofluid: single-domain magnetic nanoparticles in a
non-magnetic solvent, modeled as soft spheres carrying point dipoles.

* `cpp/` is the original C++ program, fixed and modernized (Eigen, CMake).
* `crates/` is a Rust rewrite with a fast multipole method (FMM), periodic Ewald (PME),
  multithreading, and a GPU path (wgpu: Vulkan/Metal/DX12, and WebGPU in the browser).
* `docs/ARCHITECTURE.md` has diagrams of all of the above (structure, time step, FMM, threading, web).
* `web/` is an interactive browser viewer: the Rust core compiled to WebAssembly and drawn with WebGL2.

## Model (reduced units)

| quantity    | unit |
|-------------|------|
| length      | particle diameter σ |
| energy      | kT |
| mass        | particle mass |
| dipole      | √λ, where λ = μ₀m²/(4πσ³kT) is the dipolar coupling constant |

* Dipole-dipole interaction: U = (mᵢ·mⱼ − 3(mᵢ·r̂)(mⱼ·r̂))/r³ (with μ₀/4π = 1).
* WCA repulsion (Lennard-Jones cut at its minimum, ε = kT) so the particles can't overlap.
* Optional uniform applied field H, with Zeeman energy −m·H.
* Langevin dynamics with the BAOAB splitting, for both translation and rotation.
  Rotation is rigid-body: the angular velocity is kept ⊥ u and u is rotated by a quaternion.
  With γ = 0 it reduces to velocity Verlet and conserves energy.

Typical magnetite particles of 10–15 nm have λ ≈ 1–5. Above λ ≈ 3 the particles
form chains, and an applied field aligns the chains with it.

## Tests

* C++ (`cpp/tests`, GoogleTest, fetched by CMake; `-DFERRO_TESTS=OFF` to skip): pair forces
  and torques vs numerical derivatives, known dipole configurations, WCA, box wrap/minimum
  image, octree queries vs brute force on an anisotropic off-center box (regression tests for
  the original z and y bugs: reintroducing the z bug fails 6 tests), periodic neighbor search,
  NVE energy conservation, equipartition, unit orientations.
* Rust (`cargo test --release`, 51 tests; 3 more `--ignored` tuning scans): the same physics
  checks, plus RNG statistics, the cell list, multipole shift exactness, FMM vs direct (uniform
  and clustered, error falling with order, translation invariance, degenerate inputs), Ewald/PME
  (below), parameter validation, determinism by seed and across thread counts, Newton's third
  law and momentum conservation for every solver, cross-solver agreement, walls, and the Zeeman
  term.

## Bugs fixed in the original C++

1. **Wrong z test in the octree range query** (`tree.cpp`): it checked `v.z < maxr.z`
   where it should check `minr.z`, so almost every neighbor along z was rejected and the particles
   never interacted. This is the "fixed on one axis" bug.
2. **y bounds swapped in `main`**: the box corners were built as `(x0,y1,z0)`/`(x1,y0,z1)`,
   which gave the tree a negative half-width along y. The full box length was also used
   where the half-width belonged.
3. The neighbor box was `[r − 1e-8, r + rc]` (one-sided). It ignored periodic images and
   included the particle itself (r = 0 → NaN once the z bug was fixed).
4. Accelerations were never reset between steps, and the leapfrog applied stale forces.
5. The torque used `-1/3`, which is integer division and therefore 0. Orientation was
   *replaced* by `u × τ · 1e21` instead of being rotated.
6. There was no short-range repulsion, so attracting dipoles collapsed onto each other.
7. `seperation()` mutated positions through `VAdd`/`Vscalar` (unused, removed).
8. The Makefile named `treeForces.cpp`, but the file is `treeforces.cpp`.

```sh
cd cpp && cmake -S . -B build && cmake --build build -j
# Same positional arguments as before: N dt xlo xhi ylo yhi zlo zhi cutoff steps
./build/forces 500 0.002 0 10 0 10 0 10 4 5000 --lambda 4 --out traj.xyz
./build/forces 500 0.002 0 8 0 8 0 8 3.5 0 --check   # octree vs brute force
(cd build && ctest)                                 # GoogleTest suite (20 tests)
```

## Rust

```sh
cargo test --release                       # physics + solver tests
cargo run --release --bin ferro -- run -n 2000 --phi 0.1 --lambda 4 --field 0 0 2 \
    --steps 20000 --out traj.xyz           # periodic box, cutoff solver
cargo run --release --bin ferro -- run -n 5000 --boundary walls --solver fmm --lambda 4
cargo run --release --bin ferro -- run -n 8000 --solver pme --lambda 4   # periodic Ewald
cargo run --release --bin ferro -- fmm-check -n 4000 16000 64000
```

Trajectories are written as extended XYZ with a `dipole` column, which
[OVITO](https://www.ovito.org/) and ASE read directly.

Dipole solvers:

| solver   | boundary         | cost  | notes |
|----------|------------------|-------|-------|
| `cutoff` | periodic or walls | O(N)  | smoothly switched off over [rc−1, rc]; cell list |
| `direct` | walls            | O(N²) | exact reference |
| `fmm`    | walls            | O(N)  | Cartesian Taylor FMM with a dual-tree walk |
| `pme`    | periodic         | O(N log N) | full Ewald sum: erfc-screened pairs within rc + smooth particle-mesh Ewald |

### Fast multipole method

`crates/ferro-core/src/fmm.rs` and `multi.rs` implement the FMM:

* Multipole moments of the dipole sources and local (Taylor) expansions of the scalar
  potential φ, both up to order p. B = −∇φ; force = −(∇∇φ)·m; torque = m × B.
* The derivatives of 1/r come from the standard Cartesian recurrence.
* The octree is adaptive. A symmetric dual-tree traversal (Dehnen 2002) does one M2L per
  well-separated cell pair, in both directions, when (r_A + r_B) < θ·|c_A − c_B|. Otherwise it
  splits the larger cell. Leaf pairs are summed directly.

Accuracy and speed against the direct sum (one core, φ = 0.1, defaults p = 5, θ = 0.7):

| N      | direct  | FMM    | speedup | force err | torque err |
|--------|---------|--------|---------|-----------|------------|
| 4 000  | 206 ms  | 41 ms  | 5×      | 1.5e-6    | 9.4e-6     |
| 16 000 | 3.3 s   | 183 ms | 18×     | 1.3e-7    | 1.2e-5     |
| 64 000 | 53 s    | 855 ms | 62×     | 2.1e-7    | 1.6e-5     |

Raise `--order` or lower `--theta` for more accuracy: p = 12, θ = 0.4 reaches about 1e-10.

The FMM uses open (non-periodic) boundaries; use `pme` for a periodic box.

### Ewald summation (PME)

Dipole interactions fall off as 1/r³, so in a periodic box the sum over images
converges only conditionally. A cutoff (even a smooth one) changes the physics, for
example the response to a field and the chain statistics. The `pme` solver computes
the full periodic sum (tinfoil boundary conditions) by Ewald splitting:

* **real space:** the bare interaction screened by erfc(αr), summed within rc
  (`pair::dipole_ewald_real`, in the cell-list loop);
* **reciprocal space:** smooth particle-mesh Ewald (`pme.rs`). Each dipole is spread onto
  a mesh as m·∇W, with W a product of order-p cardinal B-splines. A real-to-complex
  3D FFT, a multiply by the influence function, and an inverse FFT give the mesh potential.
  Fields come from ∇W, and forces from the B-spline Hessian;
* **self term:** −(2α³/3√π) Σ|m|².

`--tol` sets α from rc (truncation factor of the screened *force* tensor at rc). It also sets
the mesh so the B-spline interpolation error, which scales as (α·h)^p, stays below tol.

How it's validated:

* α-invariance of the converged Ewald sum;
* agreement with a brute-force spherical lattice sum minus the surface term;
* PME vs an exact k-space sum on fluid-like configurations;
* force = −∇U;
* independence of rc in full simulations;
* NVE energy conservation.

At the defaults (rc = 4, tol 1e-4, p = 8) the force error relative to the total dipolar
force is about 1e-5, and NVE drift is the same as with the cutoff solver (set by the
time step). Speed on 20 threads: N = 1000 at 270 steps/s, N = 8000 at 35 steps/s, N = 27000 at
11 steps/s. That's about 2.5–4× the cost of the cutoff solver.

### Multithreading

The Rust core uses all cores by default (rayon, `parallel` feature). Set the
count with `--threads N`, or build single-threaded with `--no-default-features`.
Each thread writes only its own particles or tree nodes in a fixed order, so
results are bitwise identical for any thread count. Speedup on a 10-core
i9-9820X with 20 threads vs the old serial code: cutoff 5.4×, FMM 5.8×,
direct 7.6×. Per-core numbers are in `docs/ARCHITECTURE.md` §8.

### GPU (`ferro-gpu`)

`--gpu` runs the whole time step on the GPU with wgpu: BAOAB integration with a
counter-based RNG, a cell list built with atomics, and forces from the 27 neighbor
cells (cutoff solver) or tiled all-pairs (direct solver). State stays on the device and
is copied back only for reports, trajectory frames or drawing. FMM and PME stay on the
CPU: WebGPU has no FFT library, and the FMM tree walk is a poor fit for GPUs.

```sh
cargo run --release --bin ferro -- run -n 262144 --phi 0.1 --lambda 4 --gpu
WGPU_ADAPTER_NAME=llvmpipe cargo test --release -p ferro-gpu   # Mesa software Vulkan
```

It runs in f32, because WebGPU has no f64. Tests compare it with the f64 CPU code:
* forces and torques agree to 2–6×10⁻⁶ for every neighbor layout;
* NVE drift is −5×10⁻⁵ per particle over 4000 steps;
* the thermostat gives exact equipartition;
* equilibrium dipolar energy and magnetization match the CPU within statistical error.

Cell slots are filled by atomics, so GPU runs are reproducible statistically but not
bitwise. Speed, RTX 3090 Ti vs 20 CPU threads:

| workload | CPU | GPU | speedup |
|---|---|---|---|
| cutoff, N = 8 000 | 133 steps/s | 2 700 | 20× |
| cutoff, N = 64 000 | 15 | 622 | 42× |
| cutoff, N = 262 144 | 3.1 | 75 | 24× |
| cutoff, N = 1 000 000 | 0.5 | 11.7 | 23× |
| direct, N = 16 000 | 2.4 | 250 | 104× |
| direct, N = 65 536 | 0.1 | 28 | 280× |

Past ~100k particles GPU throughput falls faster than 1/N. Particles are never re-sorted by
position, so neighbor reads become scattered. Periodic spatial sorting is the next
optimization.

## Web viewer

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version <same as wasm-bindgen in Cargo.lock>
./web/build.sh
python3 -m http.server -d web 8000         # open http://localhost:8000
```

The viewer is deployed to GitHub Pages by CI after every green push to `master`.
Solvers in the browser: cutoff, Ewald/PME (periodic), FMM and direct (walls). The CPU path in
the browser is single-threaded. Tick **GPU** to run the cutoff or direct solver through WebGPU
(Chrome/Edge; checked at 20 000 particles and ~2000 steps/s on an RTX 3090 Ti). Live controls: λ, temperature, friction, field strength/axis, steps per frame. Reset is needed
to change N, the volume fraction, or the boundary. The solver can switch live.
Color shows alignment with the field axis; white and dark caps mark the north and south poles.
