# Architecture

Diagrams for everything in this repository: the fixed C++ program, the Rust
core with its solvers and FMM, multithreading, the CLI, the WebAssembly
viewer, and the tests. They are Mermaid diagrams, which GitHub renders
inline.

Contents

1. [Repository overview](#1-repository-overview)
2. [C++ program](#2-c-program)
3. [Rust crates and modules](#3-rust-crates-and-modules)
4. [Core types](#4-core-types)
5. [One time step](#5-one-time-step)
6. [Force evaluation](#6-force-evaluation)
7. [Fast multipole method](#7-fast-multipole-method)
8. [Multithreading](#8-multithreading)
9. [Web viewer](#9-web-viewer)
10. [Tests](#10-tests)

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
        cli["ferro-cli<br/>(binary: ferro)"] --> core
        web["ferro-web<br/>(cdylib, wasm-bindgen)"] --> core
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
direct and FMM solvers, an applied field, multithreading and the web build.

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
        climain["main.rs<br/>run | fmm-check, --threads"]
    end
    subgraph webc["ferro-web"]
        weblib["lib.rs<br/>#[wasm_bindgen] Sim"]
    end
    subgraph core["ferro-core"]
        lib["lib.rs (re-exports)"]
        system["system.rs<br/>Params, Solver, System, Energies"]
        fmm["fmm.rs<br/>Fmm, dipole_direct"]
        multi["multi.rs<br/>Multi: multi-index tables,<br/>1/r Taylor recurrence"]
        geom["geom.rs<br/>SimBox, CellList"]
        pair["pair.rs<br/>dipole, switched, wca, wca_wall"]
        rng["rng.rs<br/>xoshiro256**, normals"]
        par["par.rs<br/>map_range, for_each_chunk_mut"]
    end
    climain --> lib
    weblib --> lib
    lib --> system
    system --> fmm
    system --> geom
    system --> pair
    system --> rng
    system --> par
    fmm --> multi
    fmm --> pair
    fmm --> par
    par -. "feature = parallel" .-> rayon[("rayon")]
    pair --> glam[("glam DVec3")]
```

`ferro-web` depends on `ferro-core` with `default-features = false`, so the
WebAssembly build has no rayon and uses the single-threaded code paths.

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
    System *-- Params
    System *-- Energies
    System o-- Fmm : cached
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
    zero --> sr{"PARALLEL build?"}
    sr -- "yes" --> srp["CellList::new(rcut)<br/>map_range over particles i:<br/>for_each_neighbor j ≠ i<br/>WCA + switched dipole (cutoff solver)<br/>keep only i's force/torque, ½ energy"]
    sr -- "no" --> srs["for_each_pair (half stencil):<br/>each pair once,<br/>F_j = −F_i (Newton's third law)"]
    srp --> walls
    srs --> walls
    walls{"Walls?"} -- "yes" --> wall["WCA wall repulsion,<br/>six faces, per particle"]
    walls -- "no" --> lr
    wall --> lr
    lr{"solver"} -- "Cutoff" --> zee
    lr -- "Direct" --> dir["dipole_direct<br/>O(N²)"]
    lr -- "Fmm" --> fm["Fmm::evaluate<br/>O(N), see §7"]
    dir --> add["add dipole forces, torques, energy"]
    fm --> add
    add --> zee
    zee{"field H ≠ 0?"} -- "yes" --> zz["τ += μu × H,  U −= μu·H"]
    zee -- "no" --> done(["done"])
    zz --> done
```

The short-range cutoff is max(2^(1/6), rc) for the cutoff solver, and the
WCA range otherwise. The dipole term inside it is multiplied by a C²
switch S(r), going from 1 at rc − 1 to 0 at rc, so that energy is
conserved.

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

## 8. Multithreading

```mermaid
flowchart LR
    subgraph serial["serial (O(N) or less, cheap)"]
        integ["BAOAB update<br/>(RNG in particle order)"]
        cl["CellList build<br/>(counting sort)"]
        tree["octree build"]
        tw["dual-tree walk"]
        reduce["energy sums<br/>(fixed order)"]
    end
    subgraph parallel["parallel (one task per item)"]
        nb["short-range forces<br/>per particle"]
        dd["direct sum<br/>per particle"]
        p2m["P2M / M2M<br/>per node, per level"]
        m2lp["M2L<br/>per target node"]
        l2lp["L2L<br/>per node, per level"]
        evp["L2P + near field<br/>per particle"]
    end
    integ --> cl --> nb --> reduce
    integ --> tree --> p2m --> tw --> m2lp --> l2lp --> evp --> reduce
    integ --> dd --> reduce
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

## 9. Web viewer

```mermaid
sequenceDiagram
    participant U as User
    participant JS as main.js
    participant W as Sim (wasm)
    participant C as ferro-core System
    participant G as Renderer (WebGL2)
    JS->>W: init() loads ferro_web_bg.wasm
    U->>JS: Reset (N, φ, boundary, solver, seed)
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

## 10. Tests

```mermaid
flowchart TB
    subgraph cppt["C++: 20 GoogleTest tests"]
        ct1["test_forces: −∇U, torque = −∂U/∂θ,<br/>known configurations, WCA"]
        ct2["test_geometry: wrap, minimum image,<br/>octree vs brute force on every axis,<br/>regression tests for the z and y bugs, periodic neighbors"]
        ct3["test_sim: lattice start, octree = brute force,<br/>net force 0, smooth cutoff, NVE energy,<br/>equipartition"]
    end
    subgraph rt["Rust: 43 tests (42 in the serial build)"]
        r1["pair / rng / geom / multi:<br/>gradients, statistics, cell list,<br/>multipole shift exactness"]
        r2["fmm: vs direct (uniform, clustered),<br/>error drops with order, translation invariance,<br/>degenerate inputs"]
        r3["system: NVE for each solver, equipartition,<br/>field alignment, pairwise-reference forces,<br/>identical results for 1/3/8 threads"]
        r4["tests/system.rs: validation, determinism,<br/>Newton's third law, momentum, walls,<br/>solver agreement, Zeeman"]
    end
```

Run them with `cd cpp/build && ctest`, `cargo test --release`, and
`cargo test --release --no-default-features -p ferro-core` (the serial
build).
