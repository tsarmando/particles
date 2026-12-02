// Ferrofluid MD on the GPU: the same model and BAOAB integrator as
// ferro-core, in f32. One invocation per particle (or per cell for
// clear_cells). Entry points, in the order a time step runs them:
//
//   integrate_first   B A O A  (kick, drift/rotate, thermostat, drift/rotate)
//   clear_cells       zero the per-cell counters
//   bin               put each particle into its cell (atomic slot)
//   forces_cells      forces/torques from the 27 neighbor cells
//     or forces_allpairs  (direct solver, or boxes too small for cells)
//   integrate_second  B        (final half kick), advances the step counter

struct Params {
    lo: vec4<f32>,       // box lower corner (xyz)
    len: vec4<f32>,      // box side lengths (xyz)
    field: vec4<f32>,    // applied field H (xyz)
    ncell: vec4<u32>,    // cells per axis (xyz), w = slots per cell
    n: u32,
    flags: u32,          // FLAG_* below
    seed: u32,
    _pad0: u32,
    rc: f32,             // dipole cutoff (cutoff solver)
    rcut: f32,           // neighbor search radius = max(rc, WCA range)
    mu: f32,             // dipole moment magnitude, sqrt(lambda)
    dt: f32,
    c: f32,              // exp(-gamma dt)
    sv: f32,             // sqrt((1 - c^2) kT / m)
    sw: f32,             // sqrt((1 - c^2) kT / I)
    switch_w: f32,       // width of the smooth dipole switch-off
    inv_mass: f32,
    inv_inertia: f32,
    _pad1: u32,
    _pad2: u32,
};

const FLAG_PERIODIC: u32 = 1u;
const FLAG_THERMO: u32 = 2u;
const FLAG_SWITCHED: u32 = 4u;  // cutoff solver: switched dipole within rc
const FLAG_DIPOLES: u32 = 8u;   // mu > 0
const WCA_CUT2: f32 = 1.2599210498948732;  // (2^(1/6))^2

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dir: array<vec4<f32>>;
// vel_omega[2i] = velocity, vel_omega[2i + 1] = angular velocity
@group(0) @binding(3) var<storage, read_write> vel_omega: array<vec4<f32>>;
// ft[2i] = (force, dipole energy share), ft[2i + 1] = (torque, WCA energy share)
@group(0) @binding(4) var<storage, read_write> ft: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> cell_count: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> cell_slots: array<u32>;
// state[0] = step counter (for the RNG), state[1] = cell overflow flag
@group(0) @binding(7) var<storage, read_write> state: array<atomic<u32>, 4>;

fn periodic() -> bool { return (P.flags & FLAG_PERIODIC) != 0u; }

// Displacement a - b, minimum image if periodic.
fn delta(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let d = a - b;
    if (periodic()) {
        return d - P.len.xyz * round(d / P.len.xyz);
    }
    return d;
}

fn cell_of(p: vec3<f32>) -> vec3<u32> {
    let nc = vec3<f32>(P.ncell.xyz);
    let c = floor((p - P.lo.xyz) / P.len.xyz * nc);
    return vec3<u32>(clamp(c, vec3<f32>(0.0), nc - 1.0));
}

fn cell_index(c: vec3<u32>) -> u32 {
    return (c.z * P.ncell.y + c.y) * P.ncell.x + c.x;
}

// ---------------------------------------------------------------- pairs

struct Acc {
    f: vec3<f32>,
    t: vec3<f32>,
    e_dip: f32,
    e_wca: f32,
};

// Add the interaction of particle i (at pi, unit dipole ui) with j.
fn add_pair(acc: ptr<function, Acc>, r: vec3<f32>, ui: vec3<f32>, uj: vec3<f32>) {
    let d2 = dot(r, r);
    if (d2 == 0.0) { return; }
    // WCA repulsion, sigma = epsilon = 1. Energies are split half per particle.
    if (d2 < WCA_CUT2) {
        let s2 = 1.0 / d2;
        let s6 = s2 * s2 * s2;
        (*acc).f += 24.0 * (2.0 * s6 * s6 - s6) / d2 * r;
        (*acc).e_wca += 0.5 * (4.0 * (s6 * s6 - s6) + 1.0);
    }
    if ((P.flags & FLAG_DIPOLES) == 0u) { return; }
    let switched = (P.flags & FLAG_SWITCHED) != 0u;
    if (switched && d2 >= P.rc * P.rc) { return; }
    // Point dipoles: U = (mi.mj - 3 (mi.r^)(mj.r^)) / r^3.
    let d = sqrt(d2);
    let rh = r / d;
    let mi = P.mu * ui;
    let mj = P.mu * uj;
    let ai = dot(mi, rh);
    let aj = dot(mj, rh);
    let mm = dot(mi, mj);
    let inv3 = 1.0 / (d2 * d);
    var e = (mm - 3.0 * ai * aj) * inv3;
    var f = 3.0 * inv3 / d * (ai * mj + aj * mi + (mm - 5.0 * ai * aj) * rh);
    var t = cross(mi, (3.0 * aj * rh - mj) * inv3);
    if (switched) {
        // Smooth C2 switch from 1 at rc - w to 0 at rc (same as pair::switched).
        let rs = max(P.rc - P.switch_w, 0.0);
        if (d > rs) {
            let w = P.rc - rs;
            let x = (d - rs) / w;
            let s = 1.0 - x * x * x * (10.0 - 15.0 * x + 6.0 * x * x);
            let ds = -30.0 * x * x * (1.0 - x) * (1.0 - x) / w;
            f = s * f - e * ds * rh;
            t = s * t;
            e = s * e;
        }
    }
    (*acc).f += f;
    (*acc).t += t;
    (*acc).e_dip += 0.5 * e;
}

// Walls (WCA against each face, sigma = 0.5) and the applied field.
fn add_external(acc: ptr<function, Acc>, p: vec3<f32>, u: vec3<f32>) {
    if (!periodic()) {
        let hi = P.lo.xyz + P.len.xyz;
        for (var k = 0u; k < 3u; k++) {
            for (var side = 0u; side < 2u; side++) {
                var h = p[k] - P.lo[k];
                var sgn = 1.0;
                if (side == 1u) { h = hi[k] - p[k]; sgn = -1.0; }
                let sigma = 0.5;
                if (h < 1.122462048309373 * sigma) {
                    let hc = max(h, 0.05 * sigma);
                    let s6 = pow(sigma / hc, 6.0);
                    (*acc).f[k] += sgn * 24.0 * (2.0 * s6 * s6 - s6) / hc;
                    (*acc).e_wca += 4.0 * (s6 * s6 - s6) + 1.0;
                }
            }
        }
    }
    if ((P.flags & FLAG_DIPOLES) != 0u) {
        (*acc).t += cross(P.mu * u, P.field.xyz);
    }
}

fn store(i: u32, acc: Acc) {
    ft[2u * i] = vec4<f32>(acc.f, acc.e_dip);
    ft[2u * i + 1u] = vec4<f32>(acc.t, acc.e_wca);
}

// ---------------------------------------------------------------- cell list

@compute @workgroup_size(64)
fn clear_cells(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < P.ncell.x * P.ncell.y * P.ncell.z) {
        atomicStore(&cell_count[g.x], 0u);
    }
}

@compute @workgroup_size(64)
fn bin(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.n) { return; }
    let c = cell_index(cell_of(pos[i].xyz));
    let slot = atomicAdd(&cell_count[c], 1u);
    if (slot < P.ncell.w) {
        cell_slots[c * P.ncell.w + slot] = i;
    } else {
        atomicMax(&state[1], 1u);  // overflow: reported to the host
    }
}

@compute @workgroup_size(64)
fn forces_cells(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.n) { return; }
    let pi = pos[i].xyz;
    let ui = dir[i].xyz;
    var acc = Acc(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0);
    let ci = vec3<i32>(cell_of(pi));
    let nc = vec3<i32>(P.ncell.xyz);
    let rcut2 = P.rcut * P.rcut;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                var c = ci + vec3<i32>(dx, dy, dz);
                if (periodic()) {
                    c = (c + nc) % nc;
                } else if (any(c < vec3<i32>(0)) || any(c >= nc)) {
                    continue;
                }
                let cell = cell_index(vec3<u32>(c));
                let count = min(atomicLoad(&cell_count[cell]), P.ncell.w);
                for (var s = 0u; s < count; s++) {
                    let j = cell_slots[cell * P.ncell.w + s];
                    if (j == i) { continue; }
                    let r = delta(pi, pos[j].xyz);
                    if (dot(r, r) < rcut2) {
                        add_pair(&acc, r, ui, dir[j].xyz);
                    }
                }
            }
        }
    }
    add_external(&acc, pi, ui);
    store(i, acc);
}

const TILE: u32 = 64u;
var<workgroup> tile_pos: array<vec4<f32>, 64>;
var<workgroup> tile_dir: array<vec4<f32>, 64>;

// All pairs, tiled through workgroup memory (classic GPU N-body). Every
// invocation takes part in the barriers, so out-of-range ones stay alive.
@compute @workgroup_size(64)
fn forces_allpairs(@builtin(global_invocation_id) g: vec3<u32>,
                   @builtin(local_invocation_index) li: u32) {
    let i = g.x;
    let in_range = i < P.n;
    var pi = vec3<f32>(0.0);
    var ui = vec3<f32>(0.0);
    if (in_range) {
        pi = pos[i].xyz;
        ui = dir[i].xyz;
    }
    var acc = Acc(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0);
    let use_cut = (P.flags & FLAG_SWITCHED) != 0u;
    let rcut2 = P.rcut * P.rcut;
    for (var start = 0u; start < P.n; start += TILE) {
        let j = start + li;
        if (j < P.n) {
            tile_pos[li] = pos[j];
            tile_dir[li] = dir[j];
        }
        workgroupBarrier();
        let count = min(TILE, P.n - start);
        if (in_range) {
            for (var k = 0u; k < count; k++) {
                if (start + k == i) { continue; }
                let r = delta(pi, tile_pos[k].xyz);
                if (use_cut && dot(r, r) >= rcut2) { continue; }
                add_pair(&acc, r, ui, tile_dir[k].xyz);
            }
        }
        workgroupBarrier();
    }
    if (in_range) {
        add_external(&acc, pi, ui);
        store(i, acc);
    }
}

// ---------------------------------------------------------------- integrator

// PCG hash (Jarzynski & Olano 2020): counter-based, so particle i at step s
// gets its own independent stream with no stored RNG state.
fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn uniform01(key: u32, k: u32) -> f32 {
    // 24 random bits, centered so the result is in (0, 1).
    return (f32(pcg(key ^ pcg(k)) >> 8u) + 0.5) / 16777216.0;
}

fn gauss3(key: u32, k0: u32) -> vec3<f32> {
    // Box-Muller: two pairs give four normals, three used.
    let r1 = sqrt(-2.0 * log(uniform01(key, k0)));
    let a1 = 6.283185307179586 * uniform01(key, k0 + 1u);
    let r2 = sqrt(-2.0 * log(uniform01(key, k0 + 2u)));
    let a2 = 6.283185307179586 * uniform01(key, k0 + 3u);
    return vec3<f32>(r1 * cos(a1), r1 * sin(a1), r2 * cos(a2));
}

// Rotate u about axis w by angle |w| t (Rodrigues).
fn rotate(u: vec3<f32>, w: vec3<f32>, t: f32) -> vec3<f32> {
    let wn = length(w);
    let th = wn * t;
    if (th < 1e-12) { return u; }
    let k = w / wn;
    let ct = cos(th);
    return u * ct + cross(k, u) * sin(th) + k * dot(k, u) * (1.0 - ct);
}

@compute @workgroup_size(64)
fn integrate_first(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.n) { return; }
    let h = P.dt;
    var r = pos[i].xyz;
    var u = dir[i].xyz;
    var v = vel_omega[2u * i].xyz + 0.5 * h * P.inv_mass * ft[2u * i].xyz;              // B
    var w = vel_omega[2u * i + 1u].xyz + 0.5 * h * P.inv_inertia * ft[2u * i + 1u].xyz;
    w -= dot(w, u) * u;
    r += 0.5 * h * v;                                                                    // A
    u = rotate(u, w, 0.5 * h);
    if ((P.flags & FLAG_THERMO) != 0u) {                                                 // O
        let key = pcg(P.seed ^ pcg(atomicLoad(&state[0]) ^ pcg(i)));
        v = P.c * v + P.sv * gauss3(key, 0u);
        w = P.c * w + P.sw * gauss3(key, 4u);
    }
    w -= dot(w, u) * u;
    r += 0.5 * h * v;                                                                    // A
    u = normalize(rotate(u, w, 0.5 * h));
    // Keep particles in the box: wrap (periodic) or reflect (walls).
    let lo = P.lo.xyz;
    let hi = lo + P.len.xyz;
    if (periodic()) {
        r = r - P.len.xyz * floor((r - lo) / P.len.xyz);
        r = select(r, lo, r >= hi);  // round-off guard
    } else {
        for (var k = 0u; k < 3u; k++) {
            if (r[k] < lo[k]) { r[k] = 2.0 * lo[k] - r[k]; v[k] = abs(v[k]); }
            else if (r[k] > hi[k]) { r[k] = 2.0 * hi[k] - r[k]; v[k] = -abs(v[k]); }
        }
        r = clamp(r, lo, hi);
    }
    pos[i] = vec4<f32>(r, 0.0);
    dir[i] = vec4<f32>(u, 0.0);
    vel_omega[2u * i] = vec4<f32>(v, 0.0);
    vel_omega[2u * i + 1u] = vec4<f32>(w, 0.0);
}

@compute @workgroup_size(64)
fn integrate_second(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= P.n) { return; }
    let h = P.dt;
    let u = dir[i].xyz;
    let v = vel_omega[2u * i].xyz + 0.5 * h * P.inv_mass * ft[2u * i].xyz;
    var w = vel_omega[2u * i + 1u].xyz + 0.5 * h * P.inv_inertia * ft[2u * i + 1u].xyz;
    w -= dot(w, u) * u;
    vel_omega[2u * i] = vec4<f32>(v, 0.0);
    vel_omega[2u * i + 1u] = vec4<f32>(w, 0.0);
    if (i == 0u) {
        atomicAdd(&state[0], 1u);  // next step's RNG streams
    }
}
