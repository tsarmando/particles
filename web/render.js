// WebGL2 renderer: dipoles drawn as instanced sphere impostors.
// Color = alignment of the dipole with the field axis (blue -1 .. grey 0 .. red +1);
// the north pole of each dipole is a white cap, the south pole a dark cap.

const SPHERE_VS = `#version 300 es
in vec2 a_corner;
in vec3 a_pos;
in vec3 a_dir;
uniform mat4 u_view, u_proj;
uniform float u_radius;
uniform vec3 u_axis;
out vec2 v_uv;
out vec3 v_center;
out vec3 v_dir;
out float v_align;
void main() {
  vec4 c = u_view * vec4(a_pos, 1.0);
  v_center = c.xyz;
  v_uv = a_corner;
  v_dir = mat3(u_view) * a_dir;
  v_align = dot(a_dir, u_axis);
  gl_Position = u_proj * (c + vec4(a_corner * u_radius, 0.0, 0.0));
}`;

const SPHERE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec3 v_center;
in vec3 v_dir;
in float v_align;
uniform mat4 u_proj;
uniform float u_radius;
out vec4 o;
void main() {
  float r2 = dot(v_uv, v_uv);
  if (r2 > 1.0) discard;
  vec3 n = vec3(v_uv, sqrt(1.0 - r2));
  vec4 clip = u_proj * vec4(v_center + n * u_radius, 1.0);
  gl_FragDepth = 0.5 * clip.z / clip.w + 0.5;
  vec3 neg = vec3(0.20, 0.40, 0.85), pos = vec3(0.88, 0.28, 0.22), mid = vec3(0.80, 0.80, 0.78);
  float a = clamp(v_align, -1.0, 1.0);
  vec3 base = a > 0.0 ? mix(mid, pos, a) : mix(mid, neg, -a);
  float cap = dot(n, normalize(v_dir));
  base = mix(base, vec3(0.97), smoothstep(0.78, 0.84, cap));
  base = mix(base, vec3(0.08), 1.0 - smoothstep(-0.84, -0.78, cap));
  vec3 L = normalize(vec3(0.4, 0.6, 0.7));
  float diff = max(dot(n, L), 0.0);
  float spec = pow(max(dot(n, normalize(L + vec3(0, 0, 1))), 0.0), 40.0);
  o = vec4(base * (0.30 + 0.70 * diff) + 0.25 * spec, 1.0);
}`;

const LINE_VS = `#version 300 es
in vec3 a_pos;
uniform mat4 u_view, u_proj;
void main() { gl_Position = u_proj * u_view * vec4(a_pos, 1.0); }`;

const LINE_FS = `#version 300 es
precision mediump float;
uniform vec4 u_color;
out vec4 o;
void main() { o = u_color; }`;

function compile(gl, vs, fs) {
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(prog, s);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  return prog;
}

// --- minimal column-major mat4 helpers ---
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}
function lookAt(eye, target, up) {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const norm = (a) => { const l = Math.hypot(...a); return a.map((x) => x / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const z = norm(sub(eye, target)), x = norm(cross(up, z)), y = cross(z, x);
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
}

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = (this.gl = canvas.getContext('webgl2', { antialias: true }));
    if (!gl) throw new Error('WebGL2 is not available in this browser');
    this.sphere = compile(gl, SPHERE_VS, SPHERE_FS);
    this.line = compile(gl, LINE_VS, LINE_FS);
    this.yaw = 0.6; this.pitch = 0.35; this.dist = 3.0; // dist in units of box side
    this.axis = [0, 0, 1];
    this.count = 0;

    // Sphere VAO: shared quad + per-instance position and dipole buffers.
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = (n) => gl.getAttribLocation(this.sphere, n);
    gl.enableVertexAttribArray(loc('a_corner'));
    gl.vertexAttribPointer(loc('a_corner'), 2, gl.FLOAT, false, 0, 0);
    this.posBuf = gl.createBuffer();
    this.dirBuf = gl.createBuffer();
    for (const [name, buf] of [['a_pos', this.posBuf], ['a_dir', this.dirBuf]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(loc(name));
      gl.vertexAttribPointer(loc(name), 3, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(loc(name), 1);
    }

    this.lineVao = gl.createVertexArray();
    gl.bindVertexArray(this.lineVao);
    this.lineBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
    const ll = gl.getAttribLocation(this.line, 'a_pos');
    gl.enableVertexAttribArray(ll);
    gl.vertexAttribPointer(ll, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.installControls();
  }

  setBox(side) {
    this.side = side;
    const h = side / 2, c = [];
    for (let a = 0; a < 3; a++) for (const s1 of [-h, h]) for (const s2 of [-h, h]) {
      const p = [0, 0, 0], q = [0, 0, 0];
      const b = (a + 1) % 3, d = (a + 2) % 3;
      p[a] = -h; q[a] = h; p[b] = q[b] = s1; p[d] = q[d] = s2;
      c.push(...p, ...q);
    }
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(c), gl.STATIC_DRAW);
  }

  // Draw a field arrow along `axis` (or nothing if strength is 0) using the line program.
  setField(axis, strength) {
    this.axis = axis;
    this.fieldStrength = strength;
  }

  update(positions, orientations) {
    const gl = this.gl;
    this.count = positions.length / 3;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dirBuf);
    gl.bufferData(gl.ARRAY_BUFFER, orientations, gl.DYNAMIC_DRAW);
  }

  draw() {
    const gl = this.gl, cv = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.07, 0.08, 0.10, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const d = this.dist * this.side;
    const eye = [d * Math.cos(this.pitch) * Math.sin(this.yaw), d * Math.sin(this.pitch), d * Math.cos(this.pitch) * Math.cos(this.yaw)];
    // y is "up" on screen; the simulation's z axis is mapped to screen-up via the view below.
    const view = lookAt(eye, [0, 0, 0], [0, 1, 0]);
    const zup = new Float32Array([1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1]); // sim z -> world y
    const v = mul(view, zup);
    const proj = perspective(0.8, w / h, d * 0.05, d * 4);

    gl.useProgram(this.sphere);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.sphere, 'u_view'), false, v);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.sphere, 'u_proj'), false, proj);
    gl.uniform1f(gl.getUniformLocation(this.sphere, 'u_radius'), 0.5);
    gl.uniform3fv(gl.getUniformLocation(this.sphere, 'u_axis'), this.axis);
    gl.bindVertexArray(this.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);

    gl.useProgram(this.line);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.line, 'u_view'), false, v);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.line, 'u_proj'), false, proj);
    gl.uniform4fv(gl.getUniformLocation(this.line, 'u_color'), [0.55, 0.6, 0.7, 1]);
    gl.bindVertexArray(this.lineVao);
    gl.drawArrays(gl.LINES, 0, 24);
    gl.bindVertexArray(null);
  }

  installControls() {
    const cv = this.canvas;
    let drag = null;
    cv.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
    cv.addEventListener('pointerup', () => { drag = null; });
    cv.addEventListener('pointermove', (e) => {
      if (!drag) return;
      this.yaw -= (e.clientX - drag[0]) * 0.008;
      this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + (e.clientY - drag[1]) * 0.008));
      drag = [e.clientX, e.clientY];
    });
    cv.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.dist = Math.max(0.6, Math.min(8, this.dist * Math.exp(e.deltaY * 0.001)));
    }, { passive: false });
  }
}

function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}
