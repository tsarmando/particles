# Architecture

Diagrams for everything in this repository: the fixed C++ program, the Rust
core with its solvers (cutoff, direct, FMM, Ewald/PME), multithreading, the
GPU path, the CLI, the WebAssembly viewer, and the tests. They are Mermaid diagrams, which GitHub renders
inline.

Contents

1. [Repository overview](#1-repository-overview)
2. [C++ program](#2-c-program)
3. [Rust crates and modules](#3-rust-crates-and-modules)
4. [Core types](#4-core-types)
5. [One time step](#5-one-time-step)
6. [Force evaluation](#6-force-evaluation)
7. [Fast multipole method](#7-fast-multipole-method)
8. [Ewald summation (PME)](#8-ewald-summation-pme)
9. [Multithreading](#9-multithreading)
10. [GPU (wgpu / WebGPU)](#10-gpu-wgpu--webgpu)
11. [Web viewer](#11-web-viewer)
12. [Tests](#12-tests)

---

## 1. Repository overview

```mermaid
flowchart LR
    subgraph cpp["cpp/ (C++17, Eigen)"]
        cmain["forces<br/>(CLI)"] --> clib["ferro<br/>(static lib)"]
        ctests["ferro_tests<br/>(GoogleTest)"] --> clib
    end
    subgraph rust["crates/ (Rust workspace)"]
        core["ferro-core<br/>(library)"]
        gpu["ferro-gpu<br/>(wgpu + WGSL)"] --> core
        cli["ferro-cli<br/>(binary: ferro)"] --> core
        cli --> gpu
        web["ferro-web<br/>(cdylib, wasm-bindgen)"] --> core
        web --> gpu
    end
    subgraph www["web/"]
        html["index.html + main.js"] --> pkg["pkg/<br/>(generated wasm + JS glue)"]
        html --> render["render.js<br/>(WebGL2)"]
    end
    web -. "build.sh:<br/>cargo build --target wasm32<br/>+ wasm-bindgen" .-> pkg
    cli -- "extended XYZ" --> ovito[("OVITO / ASE")]
    cmain -- "extended XYZ" --> ovito
```

The C++ and Rust programs implement the same model (reduced units, WCA
soft spheres with point dipoles, BAOAB Langevin dynamics). Rust adds the
direct, FMM and Ewald/PME solvers, an applied field, multithreading and the
web build.

---

## 2. C++ program

### Files and dependencies

```mermaid
flowchart TB
    main["main.cpp<br/>parse args, report, writeFrame, --check"] --> sim
    sim["sim.hpp / sim.cpp<br/>Params, Energies, init, computeForces,<br/>bruteForces, step, kineticEnergy"] --> octree
    sim --> forces
    octree["octree.hpp / octree.cpp<br/>Octree, periodicNeighbors"] --> particle
    forces["forces.hpp / forces.cpp<br/>dipolePair, wcaPair"] --> particle
    particle["particle.hpp<br/>Vec3 = Eigen::Vector3d, Particle, Box"]
    tests["tests/test_*.cpp"] --> sim
    tests --> octree
    tests --> forces
```

### Types

```mermaid
classDiagram
    class Particle {
        Vec3 r  position
        Vec3 v  velocity
        Vec3 u  unit dipole
        Vec3 w  angular velocity
        Vec3 f  force
        Vec3 t  torque
        double diam
    }
    class Box {
        Vec3 lo
        Vec3 hi
        length() Vec3
        center() Vec3
        wrap(p) Vec3
        minImage(a, b) Vec3
    }
    class Octree {
        -Vec3 center_
        -Vec3 half_
        -int depth_
        -vector~int~ items_
        -unique_ptr~Octree~ child_[8]
        insert(idx, particles)
        query(minr, maxr, particles, out)
        -octant(p) int
        -split(particles)
    }
    class Params {
        int n, steps, every
        double dt, rc, lambda, kT, gamma
        Box box
    }
    class PairResult {
        Vec3 fi
        Vec3 ti
        Vec3 tj
        double energy
    }
    Params *-- Box
    Octree ..> Particle : indexes
    PairResult <.. forces_cpp : returns
    class forces_cpp {
        <<functions>>
        dipolePair(r, mi, mj) PairResult
        wcaPair(r, sigma) PairResult
    }
```

### Neighbor search (where the original bugs were)

```mermaid
flowchart TB
    A["periodicNeighbors(i, rc)"] --> B["search cube = r_i ± rc"]
    B --> C{"cube crosses a box face<br/>on axis k?"}
    C -- "yes" --> D["also query the cube shifted by ∓L_k<br/>(up to 2×2×2 images)"]
    C -- "no" --> E["query the cube once"]
    D --> F["Octree::query: prune cells outside the cube,<br/>test each point on all three axes:<br/>minr ≤ p ≤ maxr"]
    E --> F
    F --> G["keep j ≠ i with |minImage(r_i, r_j)| < rc"]
    style F fill:#fff3cd,stroke:#c9a227
```

The original tested `p.z < maxr.z` where it should test `minr.z` (highlighted
step), and built the box with y bounds swapped, giving the tree a negative
y half-width.

---

## 3. Rust crates and modules

```mermaid
flowchart TB
    subgraph cli["ferro-cli"]
        climain["main.rs<br/>run | fmm-check, --threads, --gpu"]
    end
    subgraph gpuc["ferro-gpu"]
        gpulib["lib.rs<br/>GpuSim, buffers, pipelines,<br/>step encoding, readback"]
        wgsl["sim.wgsl<br/>compute kernels"]
        gpulib --> wgsl
    end
    subgraph webc["ferro-web"]
        weblib["lib.rs<br/>#[wasm_bindgen] Sim"]
    end
    subgraph core["ferro-core"]
        lib["lib.rs (re-exports)"]
        system["system.rs<br/>Params, Solver, System, Energies"]
        fmm["fmm.rs<br/>Fmm, dipole_direct"]
        pme["pme.rs<br/>Pme (SPME), exact Ewald k-sum,<br/>alpha and mesh selection"]
        multi["multi.rs<br/>Multi: multi-index tables,<br/>1/r Taylor recurrence"]
        geom["geom.rs<br/>SimBox, CellList"]
        pair["pair.rs<br/>dipole, switched, wca, wca_wall"]
        rng["rng.rs<br/>xoshiro256**, normals"]
        par["par.rs<br/>map_range, for_each_chunk_mut"]
    end
    climain --> lib
    climain --> gpulib
    weblib --> lib
    weblib --> gpulib
    gpulib --> lib
    gpulib -.-> wgpu[("wgpu<br/>Vulkan / Metal / DX12 / WebGPU")]
    lib --> system
    system --> fmm
    system --> pme
    system --> geom
    system --> pair
    system --> rng
    system --> par
    fmm --> multi
    fmm --> pair
    fmm --> par
    pme --> par
    pme -.-> fft[("rustfft + realfft")]
    pair -.-> libm[("libm erfc")]
    par -. "feature = parallel" .-> rayon[("rayon")]
    pair --> glam[("glam DVec3")]
```

`ferro-web` depends on `ferro-core` with `default-features = false`, so the
WebAssembly build has no rayon and uses the single-threaded code paths.
rustfft, realfft and libm are pure Rust, so PME works in the browser too.

---

## 4. Core types

```mermaid
classDiagram
    class System {
        +Params params
        +Vec~DVec3~ pos
        +Vec~DVec3~ vel
        +Vec~DVec3~ u
        +Vec~DVec3~ omega
        +Vec~DVec3~ force
        +Vec~DVec3~ torque
        +u64 steps
        -Energies energy
        -Rng rng
        -Option~Fmm~ fmm
        -Option~Pme~ pme
        +new(Params) Result
        +step()
        +run(n)
        +compute_forces()
        +update_params(Params) Result
        +energies() Energies
        +magnetization() DVec3
    }
    class Params {
        +usize n
        +SimBox bx
        +f64 lambda
        +f64 kt
        +f64 gamma
        +f64 dt
        +DVec3 field
        +Solver solver
        +u64 seed
        +validate() Result
    }
    class Solver {
        <<enum>>
        Cutoff(rc)
        Direct
        Fmm(FmmParams)
        Pme(PmeParams)
    }
    class SimBox {
        +DVec3 lo
        +DVec3 hi
        +Boundary boundary
        +delta(a, b) DVec3
        +wrap(p) DVec3
    }
    class Boundary {
        <<enum>>
        Periodic
        Walls
    }
    class Energies {
        +f64 kinetic
        +f64 rotational
        +f64 dipole
        +f64 wca
        +f64 field
        +total() f64
    }
    class CellList {
        -nc [usize; 3]
        -start Vec~usize~
        -order Vec~usize~
        +new(pos, box, rcut) Option
        +for_each_pair(f)
        +for_each_neighbor(i, f)
    }
    class Fmm {
        +FmmParams params
        +FmmStats stats
        +evaluate(pos, m) DipoleResult
    }
    class Pme {
        +PmeParams params
        +f64 alpha
        +mesh [usize; 3]
        +reciprocal(pos, m) DipoleResult
    }
    System *-- Params
    System *-- Energies
    System o-- Fmm : cached
    System o-- Pme : cached per params and box
    System ..> CellList : builds each step
    Params *-- SimBox
    Params *-- Solver
    SimBox *-- Boundary
```

---

## 5. One time step

`System::step` uses the BAOAB splitting for translation and rotation.
With γ = 0 the O step is skipped and it is velocity Verlet.

```mermaid
sequenceDiagram
    participant S as System::step
    participant P as each particle
    participant F as compute_forces
    S->>P: B: v += ½dt·F/m,  ω += ½dt·τ/I,  ω ⊥ u
    S->>P: A: r += ½dt·v,  u ← rotate(u, ω, ½dt)
    S->>P: O: v ← c·v + √((1-c²)kT/m)·ξ,  same for ω   (c = e^(-γ dt))
    S->>P: A: r += ½dt·v,  u ← rotate(u, ω, ½dt), renormalize
    S->>P: wrap (periodic) or reflect (walls)
    S->>F: forces and torques at the new positions
    F-->>S: force[], torque[], energies
    S->>P: B: v += ½dt·F/m,  ω += ½dt·τ/I,  ω ⊥ u
```

The noise (O step) uses one RNG stream in particle order, so it stays
serial and the trajectory is reproducible from the seed.

---

## 6. Force evaluation

```mermaid
flowchart TB
    start(["compute_forces"]) --> zero["zero force, torque, energies"]
    zero --> kern["pick the short-range dipole kernel:<br/>Cutoff → switched bare dipole<br/>Pme → erfc-screened real-space Ewald<br/>Direct, Fmm → none"]
    kern --> sr{"PARALLEL build?"}
    sr -- "yes" --> srp["CellList::new(rcut)<br/>map_range over particles i:<br/>for_each_neighbor j ≠ i<br/>WCA + dipole kernel<br/>keep only i's force/torque, ½ energy"]
    sr -- "no" --> srs["for_each_pair (half stencil):<br/>each pair once,<br/>F_j = −F_i (Newton's third law)"]
    srp --> walls
    srs --> walls
    walls{"Walls?"} -- "yes" --> wall["WCA wall repulsion,<br/>six faces, per particle"]
    walls -- "no" --> lr
    wall --> lr
    lr{"solver"} -- "Cutoff" --> zee
    lr -- "Direct" --> dir["dipole_direct<br/>O(N²)"]
    lr -- "Fmm" --> fm["Fmm::evaluate<br/>O(N), see §7"]
    lr -- "Pme" --> pm["Pme::reciprocal + self energy<br/>O(N log N), see §8"]
    dir --> add["add dipole forces, torques, energy"]
    fm --> add
    pm --> add
    add --> zee
    zee{"field H ≠ 0?"} -- "yes" --> zz["τ += μu × H,  U −= μu·H"]
    zee -- "no" --> done(["done"])
    zz --> done
```

The short-range cutoff is max(2^(1/6), rc) for the cutoff and PME solvers,
and the WCA range otherwise. For the cutoff solver the dipole term is
multiplied by a C² switch S(r), going from 1 at rc − 1 to 0 at rc, so that
energy is conserved. For PME the erfc screening makes the real-space term
negligible at rc by construction.

---

## 7. Fast multipole method

### Pipeline

```mermaid
flowchart TB
    in(["evaluate(pos, m)"]) --> build
    build["1. build_tree (serial)<br/>breadth-first octree, leaf ≤ 16 particles<br/>sort particles into leaf order (perm)<br/>levels = contiguous node ranges"]
    build --> up["2. upward (parallel per level, deepest first)<br/>leaf: P2M  Q += Σ m_k h^(β−e_k)/(β−e_k)!<br/>inner: M2M from children (binomial shift)"]
    up --> walk["3. walk (serial)<br/>dual-tree traversal from (root, root)<br/>→ M2L list and P2P list per target"]
    walk --> m2l["4. m2l (parallel per node)<br/>L_t += Σ_sources (−1)^|β| (α+β)! a_(α+β)(c_t − c_s) Q_s"]
    m2l --> l2l["5. l2l (parallel per level, root first)<br/>child L += shifted parent L"]
    l2l --> eval["6. evaluate_particles (parallel per particle)<br/>L2P: ∇φ and ∇∇φ from the leaf expansion<br/>F = −(∇∇φ)m,  τ = −m × ∇φ,  U += ½ m·∇φ<br/>+ near field: direct sum over P2P leaves"]
    eval --> out(["forces, torques, energy<br/>(back to input order)"])
```

### Dual-tree walk

```mermaid
flowchart TB
    s(["interact(A, B)"]) --> same{"A == B?"}
    same -- "yes, leaf" --> self["P2P list: (A, A)"]
    same -- "yes, inner" --> kids["interact(c_i, c_j)<br/>for all child pairs i ≤ j"]
    same -- "no" --> mac{"r_A + r_B < θ·|c_A − c_B|<br/>and not a tiny leaf pair?"}
    mac -- "yes (far)" --> far["M2L list: (A ← B) and (B ← A)"]
    mac -- "no" --> leaves{"both leaves?"}
    leaves -- "yes" --> near["P2P list: (A, B) and (B, A)"]
    leaves -- "no" --> split{"A not a leaf and<br/>(B leaf or r_A ≥ r_B)?"}
    split -- "yes" --> sa["interact(child of A, B)<br/>for each child"]
    split -- "no" --> sb["interact(A, child of B)<br/>for each child"]
```

A "tiny leaf pair" means n_A·n_B ≤ 2·(number of expansion terms), where
summing directly is cheaper than an M2L. The lists are stored grouped by
target (`Csr`), so steps 4 and 6 can give each node or particle to its own
task.

### Data layout

```mermaid
classDiagram
    class Fmm {
        +FmmParams params
        -Multi multi
        -Vec~Node~ nodes
        -Vec~Range~ levels
        -Vec~usize~ perm
        -Vec~DVec3~ pos  sorted
        -Vec~DVec3~ mom  sorted
        -Vec~u32~ leaf_of
        -Vec~f64~ q  nodes × nterms
        -Vec~f64~ l  nodes × nterms
        -Csr m2l_list
        -Csr p2p_list
        +FmmStats stats
    }
    class Node {
        center, half, rmax
        start, end  particle range
        first_child, n_children
        parent
    }
    class Multi {
        p  order
        idx  multi-indices, degree-sorted
        down1  index of g − e_k
        shift  (lo, hi, hi − lo) pairs
        m2l  (α, β, α+β, coefficient, sign)
        scaled_monomials(h)
        taylor_inv_r(x)
    }
    class Csr {
        start Vec~usize~
        src Vec~u32~
        of(target) slice
    }
    class FmmParams {
        order = 5
        theta = 0.7
        leaf_size = 16
    }
    Fmm *-- Node
    Fmm *-- Multi
    Fmm *-- Csr
    Fmm *-- FmmParams
```

Expansion conventions (from `multi.rs`), with G = 1/|x|:

* multipole, stored scaled: Q_β = Σ_j Σ_k m_jk h^(β−e_k)/(β−e_k)!, with h = r_j − c
* local, stored as derivatives: L_α = ∂^α φ(c)
* `taylor_inv_r`: a_γ = ∂^γ G / γ!, from n r² a_γ + (2n−1) Σ x_i a_(γ−e_i) + (n−1) Σ a_(γ−2e_i) = 0

---

## 8. Ewald summation (PME)

### The split

```mermaid
flowchart LR
    full["periodic dipole sum<br/>Σ_images Σ_pairs U_dip<br/>(conditionally convergent)"]
    full --> real["real space<br/>pairs within rc, screened by erfc(αr)<br/>pair::dipole_ewald_real<br/>(cell-list loop, §6)"]
    full --> rec["reciprocal space<br/>(2π/V) Σ_k≠0 e^(−k²/4α²)/k² |S(k)|²<br/>S(k) = Σ_j (m_j·k) e^(ik·r_j)<br/>Pme::reciprocal"]
    full --> self["self term<br/>−(2α³/3√π) Σ |m_j|²<br/>pme::self_energy"]
    full -.-> surf["surface term = 0<br/>(tinfoil boundary)"]
```

The split parameter α trades work between the two sums: a larger α makes
the real-space part shorter-ranged and the reciprocal part need more k
vectors. The total doesn't depend on α, and a test checks this.

### Choosing α and the mesh

```mermaid
flowchart TB
    in(["PmeParams: rc, tol, order p"]) --> x["x = screening_x(tol):<br/>solve S(x) = tol, where S is the<br/>truncation factor of the screened force<br/>tensor at the cutoff (erfc + Gaussian × poly(x))"]
    x --> a["α = x / rc"]
    a --> t["truncation: k-sum to π m / α = x<br/>→ K ≥ 2αxL/π"]
    a --> i["interpolation: B-spline force error ~ (α h)^p<br/>→ α h = tol^(1/p), K ≥ αL / tol^(1/p)"]
    t --> k["K = max(both), rounded up to an<br/>even 2^a 3^b 5^c (fast FFT sizes)"]
    i --> k
```

Using erfc(αrc) = tol alone underestimates the force error by about
(α·rc)⁴. Interpolation, not truncation, decides the mesh size in practice:
the scan tests (`--ignored`) measured both.

### Reciprocal pipeline

```mermaid
flowchart TB
    in(["reciprocal(pos, m)"]) --> spl["1. splines (parallel per particle)<br/>u = K (r − lo) / L per axis;<br/>B-spline values, 1st and 2nd derivatives<br/>at p grid points per axis"]
    spl --> spread["2. spread (parallel per mesh plane)<br/>Q(g) = Σ_j m_j · ∇_r W(u_j − g)<br/>W = M_p(x) M_p(y) M_p(z)"]
    spread --> fwd["3. forward 3D FFT, real → half spectrum<br/>(k0 × k1 × (k2/2 + 1))"]
    fwd --> mul["4. multiply by influence function G(m)<br/>G = e^(−π²m²/α²) / (π V m²) · |b(m)|²"]
    mul --> inv["5. inverse 3D FFT → mesh potential Φ"]
    inv --> en["U_rec = ½ Σ_g Q(g) Φ(g)"]
    inv --> gather["6. gather (parallel per particle)<br/>E_i = −Σ_g ∇W Φ,  τ_i = m_i × E_i<br/>F_i = −Σ_g (∇∇W) m_i Φ"]
```

### Deterministic parallel spreading

```mermaid
flowchart LR
    subgraph buckets["bucket particles by base x index"]
        b0["bucket a"]
        b1["bucket a+1"]
        bp["… bucket a+p−1"]
    end
    subgraph task["task for mesh plane a"]
        sum["for jx in 0..p:<br/>  for j in bucket[(a + jx) mod K0]:<br/>    add particle j's (y, z) stencil<br/>    with x weight index jx"]
    end
    b0 --> sum
    b1 --> sum
    bp --> sum
    sum --> plane["Q[a, :, :]<br/>(written by this task only)"]
```

A particle touches p planes. Rather than many particles racing to add into
the same cells, each plane gathers its contributions from the p buckets that
reach it, in bucket order. So the mesh is bitwise identical for any thread
count.

### 3D FFT layout

```mermaid
flowchart LR
    q["Q: real<br/>k0 × k1 × k2"] -- "axis 2: real→complex per row<br/>(one task per plane, in place)" --> h1["k0 × k1 × kh<br/>kh = k2/2 + 1"]
    h1 -- "axis 1: per plane, transpose<br/>to (c, b), batch FFT, transpose back" --> h2["k0 × k1 × kh"]
    h2 -- "axis 0: per slab b, gather (c, a),<br/>batch FFT; scatter back per plane" --> h3["spectrum<br/>k0 × k1 × kh"]
```

The inverse runs the same steps in reverse (complex axes 0 and 1, then
complex→real along axis 2). Each transpose reads and writes the big array
along contiguous rows and keeps the strided side in a small per-task buffer.
Together with real-to-complex transforms and 2-3-5-smooth sizes, that made
the FFT about 9× faster than the first version.

### Data

```mermaid
classDiagram
    class Pme {
        +PmeParams params
        +f64 alpha
        +[usize; 3] mesh
        -SimBox bx
        -[FftPair; 2] ffts  axes 0, 1
        -RealToComplex r2c  axis 2
        -ComplexToReal c2r  axis 2
        -Vec~f64~ green  half spectrum
        +new(params, box)
        +with_alpha(params, box, alpha)
        +with_mesh(params, box, alpha, mesh)
        +reciprocal(pos, m) DipoleResult
        +matches(params, box) bool
    }
    class PmeParams {
        rc = 4.0
        tol = 1e-4
        order = 8
    }
    class Spline {
        idx [usize; 8]
        v [f64; 8]
        d1 [f64; 8]
        d2 [f64; 8]
    }
    class pme_rs {
        <<functions>>
        alpha_for(rc, tol) f64
        screening_x(tol) f64
        self_energy(m, alpha) f64
        ewald_reciprocal_exact(pos, m, box, alpha, nmax)
        bspline(w, p)
        bmod2(K, p)
    }
    Pme *-- PmeParams
    Pme ..> Spline : per particle, per axis
```

---

## 9. Multithreading

```mermaid
flowchart LR
    subgraph serial["serial (O(N) or less, cheap)"]
        integ["BAOAB update<br/>(RNG in particle order)"]
        cl["CellList build<br/>(counting sort)"]
        tree["octree build"]
        tw["dual-tree walk"]
        reduce["energy sums<br/>(fixed order)"]
        bucket["PME bucketing<br/>by base x index"]
    end
    subgraph parallel["parallel (one task per item)"]
        nb["short-range forces<br/>per particle"]
        dd["direct sum<br/>per particle"]
        p2m["P2M / M2M<br/>per node, per level"]
        m2lp["M2L<br/>per target node"]
        l2lp["L2L<br/>per node, per level"]
        evp["L2P + near field<br/>per particle"]
        pspl["PME splines, gather<br/>per particle"]
        psp["PME spread<br/>per mesh plane"]
        pfft["PME FFTs<br/>per plane / slab"]
    end
    integ --> cl --> nb --> reduce
    integ --> tree --> p2m --> tw --> m2lp --> l2lp --> evp --> reduce
    integ --> dd --> reduce
    integ --> pspl --> bucket --> psp --> pfft --> reduce
```

What keeps it correct and reproducible:

* **No shared writes.** Each task writes only its own particle or node
  (`par::map_range`, `par::for_each_chunk_mut`). Level-by-level passes use
  `split_at_mut`, so a level is written while the level it reads from is
  borrowed immutably.
* **Fixed summation order.** Inside a task the order doesn't depend on
  scheduling, and the cross-task energy reduction runs in particle order.
  So results are **bitwise identical for any thread count** (tested with 1,
  3 and 8 threads).
* **The cost:** the threaded build computes each pair from both sides
  (twice the arithmetic, no Newton's third law). The serial build (`--no-default-features`, and
  the WebAssembly build) keeps the pairwise versions instead.

```mermaid
flowchart LR
    subgraph feat["Cargo feature: parallel (default)"]
        on["on: rayon par_iter /<br/>par_chunks_mut"]
        off["off: plain iterators<br/>(wasm, --no-default-features)"]
    end
    code["par::map_range(n, f)<br/>par::for_each_chunk_mut(data, k, f)<br/>par::PARALLEL"] --> on
    code --> off
```

Measured on a 10-core i9-9820X (20 hardware threads), in steps per second:

| workload | old serial | new, 1 thread | 4 threads | 10 threads | 20 threads |
|---|---|---|---|---|---|
| cutoff, N = 8000, rc = 4 | 25.8 | 13.1 | 46.5 | 105 | 138 |
| FMM, N = 16 000 | 5.7 | 3.5 | 10.6 | 23.7 | 32.8 |
| direct, N = 4000 | 4.9 | 2.7 | 10.2 | 25.6 | 37.3 |

---

## 10. GPU (wgpu / WebGPU)

### Where the data lives

```mermaid
flowchart LR
    subgraph host["host (CPU)"]
        sys["System::new(params)<br/>(lattice start, validation)"]
        rd["read(): f64 energy sums,<br/>trajectory frames, stats"]
    end
    subgraph dev["device (GPU), stays resident"]
        bufs["pos, dir (vec4 f32)<br/>vel_omega, ft (2 × vec4 per particle)<br/>cell_count, cell_slots<br/>state: step counter, overflow flag"]
        kern["compute kernels<br/>(sim.wgsl)"]
        kern <--> bufs
    end
    sys -- "upload once<br/>(from_system)" --> bufs
    bufs -- "copy to staging + map<br/>(only when asked)" --> rd
    host -- "step(n): one command buffer<br/>per 256 steps" --> kern
```

### One time step = 5 dispatches

```mermaid
flowchart LR
    i1["integrate_first<br/>B A O A, wrap or reflect<br/>(per particle)"] --> cc["clear_cells<br/>(per cell)"]
    cc --> bn["bin<br/>atomicAdd slot in cell<br/>(per particle)"]
    bn --> fc["forces_cells<br/>27 neighbor cells<br/>(per particle)"]
    fc --> i2["integrate_second<br/>B, step counter + 1<br/>(per particle)"]
    i1 -. "direct solver or<br/>box < 3 cells wide" .-> fa["forces_allpairs<br/>64-particle tiles in<br/>workgroup memory"]
    fa -.-> i2
```

WebGPU makes each dispatch's storage writes visible to the next one in the
same pass, so the steps chain without host round trips.

### Cell list without a prefix sum

```mermaid
flowchart TB
    p["particle i"] --> c["cell c = floor((r − lo) / L · ncell)"]
    c --> a["slot = atomicAdd(cell_count[c], 1)"]
    a --> ok{"slot < slots per cell?"}
    ok -- "yes" --> w["cell_slots[c · S + slot] = i"]
    ok -- "no" --> f["atomicMax(state[1], 1)<br/>overflow → reported by read()"]
```

Slots per cell S = ceil(1.6 × cell volume) + 8. WCA spheres can't pack
denser than about 1.42 per unit volume, so S only runs out for unphysically
compressed systems, and then it's reported rather than silently wrong.

### Random numbers

```mermaid
flowchart LR
    k["key = pcg(seed ⊕ pcg(step ⊕ pcg(i)))"] --> u["uniform_k = (pcg(key ⊕ pcg(k)) >> 8 + ½) / 2²⁴"]
    u --> g["Box–Muller → 3 normals for v,<br/>3 for ω"]
```

The RNG is counter-based, keyed on (seed, step, particle), so there's no RNG
state per particle and the stream is the same however work is scheduled.

### Bindings

```mermaid
classDiagram
    class Group0 {
        0 uniform Params
        1 storage pos: vec4 per particle
        2 storage dir: vec4 per particle
        3 storage vel_omega: 2 vec4 per particle
        4 storage ft: force+U_dip, torque+U_wca
        5 storage cell_count: atomic u32 per cell
        6 storage cell_slots: u32 × S per cell
        7 storage state: step, overflow
    }
    class Params {
        lo, len, field: vec4
        ncell: vec4u, w = slots S
        n, flags, seed
        rc, rcut, mu, dt
        c, sv, sw, switch_w
        inv_mass, inv_inertia
    }
    Group0 *-- Params
```

WebGPU allows 8 storage buffers per stage by default, hence velocity and
angular velocity share one buffer, as do force and torque. The energy shares
ride in the w components.

### Browser frame loop (GPU mode)

```mermaid
sequenceDiagram
    participant JS as main.js
    participant W as GpuSim (wasm)
    participant D as GPU (WebGPU)
    loop every animation frame
        JS->>W: step(steps per frame)
        W->>D: submit command buffer (5 dispatches × steps)
        JS->>W: await read_positions()
        W->>D: copy pos, dir → staging, mapAsync
        D-->>W: mapped
        W-->>JS: Float32Array (3N positions + 3N directions)
        JS->>JS: renderer.update + draw (WebGL2)
        Note over JS: slider changes made during the await<br/>are queued and applied afterwards
    end
```

---

## 11. Web viewer

```mermaid
sequenceDiagram
    participant U as User
    participant JS as main.js
    participant W as Sim (wasm)
    participant C as ferro-core System
    participant G as Renderer (WebGL2)
    JS->>W: init() loads ferro_web_bg.wasm
    U->>JS: Reset (N, φ, boundary, solver: cutoff | pme | fmm | direct, seed)
    JS->>W: new Sim(...)
    W->>C: System::new(Params)
    JS->>G: setBox(side)
    loop every animation frame
        JS->>W: step(steps per frame)
        W->>C: run(n)
        JS->>W: positions(), orientations()
        W-->>JS: Float32Array ×2
        JS->>G: update(buffers) and draw()
        G->>G: one instanced draw: sphere impostors<br/>color = u·field axis, pole caps
    end
    U->>JS: move λ / kT / γ / field slider
    JS->>W: set_lambda(v) etc.
    W->>C: update_params (forces recomputed)
```

```mermaid
flowchart LR
    subgraph gpu["WebGL2 pipeline per frame"]
        q["4-vertex quad"] --> vs
        ip["instance buffers:<br/>a_pos, a_dir"] --> vs
        vs["vertex shader:<br/>billboard in view space"] --> fs
        fs["fragment shader:<br/>discard outside circle,<br/>sphere normal, gl_FragDepth,<br/>color by alignment,<br/>white north / dark south cap"]
        bx["box edges (24 vertices)"] --> ls["line shader"]
    end
```

---

## 12. Tests

```mermaid
flowchart TB
    subgraph cppt["C++: 20 GoogleTest tests"]
        ct1["test_forces: −∇U, torque = −∂U/∂θ,<br/>known configurations, WCA"]
        ct2["test_geometry: wrap, minimum image,<br/>octree vs brute force on every axis,<br/>regression tests for the z and y bugs, periodic neighbors"]
        ct3["test_sim: lattice start, octree = brute force,<br/>net force 0, smooth cutoff, NVE energy,<br/>equipartition"]
    end
    subgraph rt["Rust: 51 tests (50 in the serial build), 3 ignored tuning scans"]
        r1["pair / rng / geom / multi:<br/>gradients, statistics, cell list,<br/>multipole shift exactness"]
        r2["fmm: vs direct (uniform, clustered),<br/>error drops with order, translation invariance,<br/>degenerate inputs"]
        r3["system: NVE for each solver, equipartition,<br/>field alignment, pairwise-reference forces,<br/>identical results for 1/3/8 threads"]
        r4["tests/system.rs: validation, determinism,<br/>Newton's third law, momentum, walls,<br/>solver agreement, Zeeman"]
        r5["pme: B-spline identities, real-space kernel,<br/>α-invariance, spherical lattice sum − surface term,<br/>PME vs exact k-sum on fluid-like configs,<br/>F = −∇U, error vs order, rc-invariance in System"]
    end
    subgraph gt["GPU: 7 tests (skipped without an adapter)"]
        g1["forces, torques, energies vs f64 CPU<br/>for every neighbor layout"]
        g2["NVE drift, equipartition,<br/>same statistics as the CPU"]
        g3["layout choice, live parameter changes,<br/>unsupported solvers rejected"]
    end
```

Run them with `cd cpp/build && ctest`, `cargo test --release`, and
`cargo test --release --no-default-features -p ferro-core` (the serial
build). Prefix `WGPU_ADAPTER_NAME=llvmpipe` to run the GPU tests on Mesa's
software Vulkan.
