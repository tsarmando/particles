//! GPU backend (wgpu: Vulkan / Metal / DX12 natively, WebGPU in the browser).
//!
//! The whole time step runs on the GPU: BAOAB integration with a
//! counter-based RNG, a cell list built with atomics, and forces from the 27
//! neighbor cells (cutoff solver) or tiled all-pairs (direct solver). State
//! stays on the device; `read` copies it back only when asked (for drawing,
//! statistics or output).
//!
//! Supported: `Solver::Cutoff` (periodic or walls) and `Solver::Direct`
//! (walls). Arithmetic is f32 (WebGPU has no f64); results agree with the f64
//! CPU code to ~1e-6 relative, and long runs agree statistically. The GPU
//! path is not bitwise reproducible run to run: cell slots are filled by
//! atomics, so summation order varies.
use bytemuck::{Pod, Zeroable};
use ferro_core::{DVec3, Energies, Params, Solver, System, WCA_CUT};
use ferro_core::system::{INERTIA, MASS, SWITCH_WIDTH};
use wgpu::util::DeviceExt;

const WG: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
struct GpuParams {
    lo: [f32; 4],
    len: [f32; 4],
    field: [f32; 4],
    ncell: [u32; 4],
    n: u32,
    flags: u32,
    seed: u32,
    _pad0: u32,
    rc: f32,
    rcut: f32,
    mu: f32,
    dt: f32,
    c: f32,
    sv: f32,
    sw: f32,
    switch_w: f32,
    inv_mass: f32,
    inv_inertia: f32,
    _pad1: u32,
    _pad2: u32,
}

const FLAG_PERIODIC: u32 = 1;
const FLAG_THERMO: u32 = 2;
const FLAG_SWITCHED: u32 = 4;
const FLAG_DIPOLES: u32 = 8;

/// How neighbors are found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Neighbors {
    /// Cell list built on the GPU (cutoff solver, large enough box).
    Cells { ncell: [u32; 3], slots: u32 },
    /// Tiled all-pairs (direct solver, or a periodic box under 3 cells wide).
    AllPairs,
}

/// Particle state copied back from the GPU (converted to f64).
#[derive(Clone, Debug, Default)]
pub struct GpuState {
    pub pos: Vec<DVec3>,
    pub u: Vec<DVec3>,
    pub vel: Vec<DVec3>,
    pub omega: Vec<DVec3>,
    pub force: Vec<DVec3>,
    pub torque: Vec<DVec3>,
    pub energies: Energies,
    pub steps: u64,
    /// A cell ran out of slots at some point (forces were incomplete).
    pub overflow: bool,
}

impl GpuState {
    pub fn magnetization(&self) -> DVec3 {
        self.u.iter().copied().sum::<DVec3>() / self.u.len().max(1) as f64
    }
}

pub struct GpuSim {
    pub params: Params,
    pub neighbors: Neighbors,
    pub adapter_info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    uniform: wgpu::Buffer,
    bufs: Buffers,
    bind: wgpu::BindGroup,
    pipes: Pipelines,
    steps: u64,
}

struct Buffers {
    pos: wgpu::Buffer,
    dir: wgpu::Buffer,
    vel_omega: wgpu::Buffer,
    ft: wgpu::Buffer,
    state: wgpu::Buffer,
    staging: wgpu::Buffer,
}

struct Pipelines {
    integrate_first: wgpu::ComputePipeline,
    integrate_second: wgpu::ComputePipeline,
    clear_cells: wgpu::ComputePipeline,
    bin: wgpu::ComputePipeline,
    forces_cells: wgpu::ComputePipeline,
    forces_allpairs: wgpu::ComputePipeline,
}

/// Request a high-performance adapter. On native, `WGPU_ADAPTER_NAME` (a
/// substring, e.g. "llvmpipe") and `WGPU_BACKEND` select a specific one.
pub async fn request_device() -> Result<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = wgpu::util::initialize_adapter_from_env_or_default(&instance, None)
        .await
        .map_err(|e| format!("no GPU adapter: {e}"))?;
    let info = adapter.get_info();
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("ferro"),
            // Ask for what the adapter offers (big storage buffers for large N).
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .map_err(|e| format!("request_device: {e}"))?;
    Ok((device, queue, info))
}

fn vec4s(v: &[DVec3]) -> Vec<[f32; 4]> {
    v.iter().map(|p| [p.x as f32, p.y as f32, p.z as f32, 0.0]).collect()
}

impl GpuSim {
    /// Start from a freshly initialized CPU system (same lattice start, seed).
    pub async fn new(params: Params) -> Result<Self, String> {
        Self::from_system(&System::new(params)?).await
    }

    /// Upload the state of an existing CPU system.
    pub async fn from_system(sys: &System) -> Result<Self, String> {
        let p = sys.params;
        Self::check_supported(&p)?;
        let (device, queue, adapter_info) = request_device().await?;
        let n = p.n;
        let neighbors = Self::plan_neighbors(&p);
        let ncells = match neighbors {
            Neighbors::Cells { ncell, slots } => (ncell[0] * ncell[1] * ncell[2], slots),
            Neighbors::AllPairs => (1, 1),
        };

        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let init = |label, data: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage: storage })
        };
        let vo: Vec<[f32; 4]> = sys.vel.iter().zip(&sys.omega).flat_map(|(v, w)| vec4s(&[*v, *w])).collect();
        let bufs = Buffers {
            pos: init("pos", bytemuck::cast_slice(&vec4s(&sys.pos))),
            dir: init("dir", bytemuck::cast_slice(&vec4s(&sys.u))),
            vel_omega: init("vel_omega", bytemuck::cast_slice(&vo)),
            ft: init("ft", &vec![0u8; n * 32]),
            state: init("state", &[0u8; 16]),
            staging: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: (n * 16 * 6 + 16) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };
        let cell_count = init("cell_count", &vec![0u8; ncells.0 as usize * 4]);
        let cell_slots = init("cell_slots", &vec![0u8; (ncells.0 * ncells.1) as usize * 4]);
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("sim.wgsl").into()),
        });
        let storage_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }];
        entries.extend((1..=7).map(storage_entry));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ferro"), entries: &entries });
        let bufs_in_order = [&uniform, &bufs.pos, &bufs.dir, &bufs.vel_omega, &bufs.ft, &cell_count, &cell_slots, &bufs.state];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ferro"),
            layout: &layout,
            entries: &bufs_in_order
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                .collect::<Vec<_>>(),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ferro"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipes = Pipelines {
            integrate_first: pipe("integrate_first"),
            integrate_second: pipe("integrate_second"),
            clear_cells: pipe("clear_cells"),
            bin: pipe("bin"),
            forces_cells: pipe("forces_cells"),
            forces_allpairs: pipe("forces_allpairs"),
        };

        let sim = GpuSim { params: p, neighbors, adapter_info, device, queue, uniform, bufs, bind, pipes, steps: sys.steps };
        sim.write_params();
        sim.write_step_counter(sys.steps as u32);
        sim.recompute_forces();
        Ok(sim)
    }

    fn check_supported(p: &Params) -> Result<(), String> {
        p.validate()?;
        match p.solver {
            Solver::Cutoff { .. } | Solver::Direct => Ok(()),
            Solver::Fmm(_) => Err("the GPU path supports the cutoff and direct solvers (FMM runs on the CPU)".into()),
            Solver::Pme(_) => Err("the GPU path supports the cutoff and direct solvers (PME runs on the CPU)".into()),
        }
    }

    /// Cell list geometry, or all-pairs when cells don't apply.
    fn plan_neighbors(p: &Params) -> Neighbors {
        let rcut = match p.solver {
            Solver::Cutoff { rc } => rc.max(WCA_CUT),
            _ => return Neighbors::AllPairs,
        };
        let l = p.bx.length();
        let ncell = [0, 1, 2].map(|k| ((l[k] / rcut).floor() as u32).clamp(1, 256));
        if (p.bx.periodic() && ncell.iter().any(|&c| c < 3)) || p.n < 64 {
            return Neighbors::AllPairs;
        }
        // Slots per cell: WCA spheres pack at most ~1.42 per unit volume
        // (fcc, sigma = 1); allow 1.6 plus a margin. Overflow is detected.
        let cell_vol = (0..3).map(|k| l[k] / ncell[k] as f64).product::<f64>();
        let slots = (1.6 * cell_vol).ceil() as u32 + 8;
        Neighbors::Cells { ncell, slots }
    }

    fn gpu_params(&self) -> GpuParams {
        let p = &self.params;
        let l = p.bx.length();
        let mu = p.lambda.sqrt();
        let c = (-p.gamma * p.dt).exp();
        let (rc, rcut, switched) = match p.solver {
            Solver::Cutoff { rc } => (rc, rc.max(WCA_CUT), true),
            _ => (0.0, WCA_CUT, false),
        };
        let mut flags = 0;
        if p.bx.periodic() {
            flags |= FLAG_PERIODIC;
        }
        if p.gamma > 0.0 {
            flags |= FLAG_THERMO;
        }
        if switched {
            flags |= FLAG_SWITCHED;
        }
        if mu > 0.0 {
            flags |= FLAG_DIPOLES;
        }
        let ncell = match self.neighbors {
            Neighbors::Cells { ncell, slots } => [ncell[0], ncell[1], ncell[2], slots],
            Neighbors::AllPairs => [1, 1, 1, 1],
        };
        let f = |v: DVec3| [v.x as f32, v.y as f32, v.z as f32, 0.0];
        GpuParams {
            lo: f(p.bx.lo),
            len: f(l),
            field: f(p.field),
            ncell,
            n: p.n as u32,
            flags,
            seed: (p.seed ^ (p.seed >> 32)) as u32,
            _pad0: 0,
            rc: rc as f32,
            rcut: rcut as f32,
            mu: mu as f32,
            dt: p.dt as f32,
            c: c as f32,
            sv: ((1.0 - c * c) * p.kt / MASS).sqrt() as f32,
            sw: ((1.0 - c * c) * p.kt / INERTIA).sqrt() as f32,
            switch_w: SWITCH_WIDTH as f32,
            inv_mass: (1.0 / MASS) as f32,
            inv_inertia: (1.0 / INERTIA) as f32,
            _pad1: 0,
            _pad2: 0,
        }
    }

    fn write_params(&self) {
        self.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.gpu_params()));
    }

    fn write_step_counter(&self, step: u32) {
        self.queue.write_buffer(&self.bufs.state, 0, bytemuck::cast_slice(&[step, 0u32]));
    }

    /// Change parameters that keep the particle count, box and solver kind
    /// (lambda, kT, gamma, dt, field, cutoff radius within the same cells).
    pub fn update_params(&mut self, p: Params) -> Result<(), String> {
        Self::check_supported(&p)?;
        if p.n != self.params.n || p.bx.lo != self.params.bx.lo || p.bx.hi != self.params.bx.hi || p.bx.boundary != self.params.bx.boundary {
            return Err("particle count and box can't change; create a new GpuSim".into());
        }
        if Self::plan_neighbors(&p) != self.neighbors {
            return Err("this change needs a different neighbor layout; create a new GpuSim".into());
        }
        self.params = p;
        self.write_params();
        self.recompute_forces();
        Ok(())
    }

    fn groups(&self, count: u32) -> u32 {
        count.div_ceil(WG)
    }

    fn encode_forces(&self, pass: &mut wgpu::ComputePass<'_>) {
        let n = self.params.n as u32;
        match self.neighbors {
            Neighbors::Cells { ncell, .. } => {
                pass.set_pipeline(&self.pipes.clear_cells);
                pass.dispatch_workgroups(self.groups(ncell[0] * ncell[1] * ncell[2]), 1, 1);
                pass.set_pipeline(&self.pipes.bin);
                pass.dispatch_workgroups(self.groups(n), 1, 1);
                pass.set_pipeline(&self.pipes.forces_cells);
                pass.dispatch_workgroups(self.groups(n), 1, 1);
            }
            Neighbors::AllPairs => {
                pass.set_pipeline(&self.pipes.forces_allpairs);
                pass.dispatch_workgroups(self.groups(n), 1, 1);
            }
        }
    }

    fn recompute_forces(&self) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind, &[]);
            self.encode_forces(&mut pass);
        }
        self.queue.submit([enc.finish()]);
    }

    /// Queue `n` time steps. Returns immediately; the GPU runs them in order.
    pub fn step(&mut self, n: usize) {
        let groups = self.groups(self.params.n as u32);
        // Several hundred steps per command buffer keeps submissions cheap.
        for chunk_start in (0..n).step_by(256) {
            let count = (n - chunk_start).min(256);
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &self.bind, &[]);
                for _ in 0..count {
                    pass.set_pipeline(&self.pipes.integrate_first);
                    pass.dispatch_workgroups(groups, 1, 1);
                    self.encode_forces(&mut pass);
                    pass.set_pipeline(&self.pipes.integrate_second);
                    pass.dispatch_workgroups(groups, 1, 1);
                }
            }
            self.queue.submit([enc.finish()]);
        }
        self.steps += n as u64;
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Time in reduced units.
    pub fn time(&self) -> f64 {
        self.steps as f64 * self.params.dt
    }

    /// Block until all queued work is done (native only; no-op on the web).
    pub fn wait(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Copy positions and orientations only (for drawing): 2 x N x vec4<f32>.
    pub async fn read_positions(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = self.params.n as u64;
        let bytes = self.read_raw(&[(&self.bufs.pos, n * 16), (&self.bufs.dir, n * 16)]).await?;
        let all: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
        let xyz = |s: &[[f32; 4]]| s.iter().flat_map(|v| [v[0], v[1], v[2]]).collect::<Vec<f32>>();
        Ok((xyz(&all[..n as usize]), xyz(&all[n as usize..])))
    }

    /// Copy back the full state and compute energies on the host (f64 sums).
    pub async fn read(&self) -> Result<GpuState, String> {
        let n = self.params.n;
        let nb = n as u64 * 16;
        let bytes = self
            .read_raw(&[
                (&self.bufs.pos, nb),
                (&self.bufs.dir, nb),
                (&self.bufs.vel_omega, 2 * nb),
                (&self.bufs.ft, 2 * nb),
                (&self.bufs.state, 16),
            ])
            .await?;
        let v4: &[[f32; 4]] = bytemuck::cast_slice(&bytes[..n * 16 * 6]);
        let d = |v: [f32; 4]| DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
        let state: &[u32] = bytemuck::cast_slice(&bytes[n * 16 * 6..]);
        let mut s = GpuState {
            pos: v4[..n].iter().map(|v| d(*v)).collect(),
            u: v4[n..2 * n].iter().map(|v| d(*v)).collect(),
            vel: (0..n).map(|i| d(v4[2 * n + 2 * i])).collect(),
            omega: (0..n).map(|i| d(v4[2 * n + 2 * i + 1])).collect(),
            force: (0..n).map(|i| d(v4[4 * n + 2 * i])).collect(),
            torque: (0..n).map(|i| d(v4[4 * n + 2 * i + 1])).collect(),
            steps: self.steps,
            overflow: state[1] != 0,
            ..Default::default()
        };
        let mu = self.params.lambda.sqrt();
        let e = &mut s.energies;
        for i in 0..n {
            e.kinetic += 0.5 * MASS * s.vel[i].length_squared();
            e.rotational += 0.5 * INERTIA * s.omega[i].length_squared();
            e.dipole += v4[4 * n + 2 * i][3] as f64;
            e.wca += v4[4 * n + 2 * i + 1][3] as f64;
            if mu > 0.0 {
                e.field -= mu * s.u[i].dot(self.params.field);
            }
        }
        Ok(s)
    }

    /// Copy the given buffer prefixes into the staging buffer and map it.
    async fn read_raw(&self, parts: &[(&wgpu::Buffer, u64)]) -> Result<Vec<u8>, String> {
        let mut enc = self.device.create_command_encoder(&Default::default());
        let mut off = 0;
        for (buf, size) in parts {
            enc.copy_buffer_to_buffer(buf, 0, &self.bufs.staging, off, *size);
            off += size;
        }
        self.queue.submit([enc.finish()]);
        let slice = self.bufs.staging.slice(..off);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        // Native: drive the device until the copy is done. Web: no-op; the
        // browser resolves the mapping from its event loop.
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.await.map_err(|_| "map cancelled".to_string())?.map_err(|e| format!("map failed: {e}"))?;
        let data = slice.get_mapped_range().map_err(|e| format!("{e:?}"))?.to_vec();
        self.bufs.staging.unmap();
        Ok(data)
    }
}

/// Blocking helpers for native code (CLI, tests).
#[cfg(not(target_arch = "wasm32"))]
pub mod blocking {
    use super::*;
    pub fn new(params: Params) -> Result<GpuSim, String> {
        pollster::block_on(GpuSim::new(params))
    }
    pub fn from_system(sys: &System) -> Result<GpuSim, String> {
        pollster::block_on(GpuSim::from_system(sys))
    }
    pub fn read(sim: &GpuSim) -> Result<GpuState, String> {
        pollster::block_on(sim.read())
    }
}
