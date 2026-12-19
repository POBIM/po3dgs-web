// SPDX-License-Identifier: Apache-2.0
// Adapted from the PO3DGS desktop app, src/viewer/splat.wgsl (f4d9086); see NOTICE.
// Splats are blended far to near in gamma space in a float texture, and only the finished picture is
// cut to 8 bits.

const VIEW = /* wgsl */ `
struct View {
  // World to camera: right, down and forward, each with minus its product with the eye.
  right: vec4f,
  down: vec4f,
  forward: vec4f,
  top: vec4f,
  bottom: vec4f,
  size: vec2f,
  focal: f32,
  // Pixels of the picture per CSS pixel.
  ratio: f32,
  splat_scale: f32,
  point_size: f32,
  // Depth at which points have exactly that size.
  focus: f32,
  // Length of the drawn cameras, and how solid they are.
  camera_depth: f32,
  camera_alpha: f32,
  // Seconds, on the clock of the cameras' arrival.
  now: f32,
  selected: f32,
  // 1: splats as they were trained, to compare them with a photo.
  trained: f32,
}
@group(0) @binding(0) var<uniform> view: View;

const OUTSIDE = vec4f(0.0, 0.0, 2.0, 1.0);

fn to_camera(p: vec3f) -> vec3f {
  let w = vec4f(p, 1.0);
  return vec3f(dot(view.right, w), dot(view.down, w), dot(view.forward, w));
}
fn to_clip(pixel: vec2f, depth: f32) -> vec4f {
  return vec4f(pixel.x / view.size.x * 2.0 - 1.0, 1.0 - pixel.y / view.size.y * 2.0, depth, 1.0);
}
fn corner_of(vertex: u32) -> vec2f {
  return vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
}
`;

const FULL_SCREEN = /* wgsl */ `
@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}
`;

export const BACKDROP = /* wgsl */ `${VIEW}${FULL_SCREEN}
@fragment fn fragment(@builtin(position) at: vec4f) -> @location(0) vec4f {
  return vec4f(mix(view.top.rgb, view.bottom.rgb, smoothstep(0.0, 1.0, at.y / view.size.y)), 1.0);
}`;

/** The finished picture onto the canvas, which may have more pixels while the view moves. */
export const RESOLVE = /* wgsl */ `${FULL_SCREEN}
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;
@group(0) @binding(2) var<uniform> size: vec4f;
@fragment fn fragment(@builtin(position) at: vec4f) -> @location(0) vec4f {
  return vec4f(max(textureSampleLevel(picture, linear, at.xy / size.xy, 0.0).rgb, vec3f(0.0)), 1.0);
}`;

export const SPLATS = /* wgsl */ `${VIEW}
// Per splat: position and scale x; then scale y and z, colour with opacity, rotation.
@group(1) @binding(0) var<storage, read> splats: array<vec4u>;
@group(1) @binding(1) var<storage, read> order: array<u32>;

struct Splat {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) color: vec4f,
  @location(1) at: vec2f,
}
// The Gaussian is cut where it has fallen to e^-4 and shifted to reach zero there: no hard edges.
const SUPPORT = 2.0;
const EDGE = 0.01831563888873418;
// In training it is cut further out, and no splat hides all that is behind it.
const TRAINED_SUPPORT = 2.12132034356;
const TRAINED_ALPHA = 0.99;

@vertex fn vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Splat {
  var out: Splat;
  out.position = OUTSIDE;
  let index = order[instance] * 2u;
  let a = splats[index];
  let b = splats[index + 1u];
  let color = unpack4x8unorm(b.z);
  let p = to_camera(bitcast<vec3f>(a.xyz));
  if (p.z < 0.02 || color.a < 1.0 / 255.0) { return out; }

  // The columns of the rotation, each as long as the splat is wide that way.
  let q = normalize(unpack4x8unorm(b.w) * 2.0 - 1.0);
  let w = q.x;
  let x = q.y;
  let y = q.z;
  let z = q.w;
  var axes = array<vec3f, 3>(
    vec3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)) * bitcast<f32>(a.w),
    vec3f(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)) * bitcast<f32>(b.x),
    vec3f(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)) * bitcast<f32>(b.y),
  );
  // Clamped as 3DGS does, so that splats near the edge of the view do not smear across it.
  let limit = 1.3 * 0.5 * view.size / view.focal;
  let slope = clamp(p.xy / p.z, -limit, limit);
  let zoom = view.focal / p.z;
  // Low-pass filter: every splat covers at least about one pixel.
  var cov = vec3f(0.3, 0.0, 0.3);
  for (var k = 0; k < 3; k++) {
    let v = vec3f(dot(view.right.xyz, axes[k]), dot(view.down.xyz, axes[k]), dot(view.forward.xyz, axes[k]));
    let g = zoom * (v.xy - slope * v.z);
    cov += vec3f(g.x * g.x, g.x * g.y, g.y * g.y);
  }

  let mid = 0.5 * (cov.x + cov.z);
  let radius = length(vec2f(0.5 * (cov.x - cov.z), cov.y));
  let angle = 0.5 * atan2(2.0 * cov.y, cov.x - cov.z);
  let along = vec2f(cos(angle), sin(angle));
  let major = min(sqrt(2.0 * (mid + radius)), 2048.0) * view.splat_scale * along;
  let minor = min(sqrt(2.0 * max(mid - radius, 0.1)), 2048.0) * view.splat_scale * vec2f(along.y, -along.x);

  let center = zoom * p.xy + 0.5 * view.size;
  let support = select(SUPPORT, TRAINED_SUPPORT, view.trained > 0.0);
  let reach = support * length(major);
  if (any(center < vec2f(-reach)) || any(center > view.size + reach)) { return out; }
  // Centred off screen and wider than half the view: the projection above is only extrapolated
  // there, and such splats would swell into a haze over the whole picture.
  let off_screen = any(center < vec2f(0.0)) || any(center > view.size);
  if (off_screen && any(sqrt(8.0 * cov.xz) > 0.5 * view.size)) { return out; }

  let corner = corner_of(vertex) * support;
  out.position = to_clip(center + corner.x * major + corner.y * minor, 0.5);
  out.color = color;
  out.at = corner;
  return out;
}

@fragment fn fragment(in: Splat) -> @location(0) vec4f {
  let bell = exp(-dot(in.at, in.at));
  let alpha = select(in.color.a * (bell - EDGE) / (1.0 - EDGE), min(in.color.a, TRAINED_ALPHA) * bell, view.trained > 0.0);
  if (alpha <= 0.0) { discard; }
  return vec4f(in.color.rgb * alpha, alpha);
}`;

/**
 * The picture of the camera looked through: its photo over the left part, straightened as for
 * training (crates/pomap-core/src/undistort.rs), and a dark frame around it.
 */
export const PHOTO = /* wgsl */ `${FULL_SCREEN}
struct Frame {
  // In pixels of the canvas.
  corner: vec2f,
  size: vec2f,
  // Half the picture's width and height at a distance of 1.
  slope: vec2f,
  // Share of the picture that shows the photo, the photo's distortion, and how dark the frame is.
  split: f32,
  k: f32,
  shade: f32,
}
@group(0) @binding(0) var photo: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;
@group(0) @binding(2) var<uniform> frame: Frame;

@fragment fn fragment(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let here = (at.xy - frame.corner) / frame.size;
  if (any(here < vec2f(0.0)) || any(here > vec2f(1.0))) { return vec4f(vec3f(12.0 / 255.0), 1.0) * frame.shade; }
  if (here.x >= frame.split) { discard; }
  // A large photo has many pixels for one of the canvas: take the mean of some.
  let taps = clamp(ceil(f32(textureDimensions(photo).x) / frame.size.x), 1.0, 4.0);
  var sum = vec3f(0.0);
  for (var y = 0.5; y < taps; y += 1.0) {
    for (var x = 0.5; x < taps; x += 1.0) {
      let off = here + (vec2f(x, y) / taps - 0.5) / frame.size - 0.5;
      let ray = 2.0 * off * frame.slope;
      let bend = frame.k * dot(ray, ray);
      let source = 0.5 + off * (1.0 + bend);
      // Nothing was photographed there: it stays black.
      let seen = 1.0 + 3.0 * bend > 0.0 && all(source >= vec2f(0.0)) && all(source <= vec2f(1.0));
      sum += select(vec3f(0.0), textureSampleLevel(photo, linear, source, 0.0).rgb, seen);
    }
  }
  return vec4f(sum / (taps * taps), 1.0);
}`;

/** Round points that cover each other, a little larger where they are near. */
export const POINTS = /* wgsl */ `${VIEW}
// Position, and the colour in the last word.
@group(1) @binding(0) var<storage, read> points: array<vec4u>;

struct Point {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) color: vec4f,
  @location(1) at: vec2f,
}

@vertex fn vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Point {
  var out: Point;
  out.position = OUTSIDE;
  let point = points[instance];
  let p = to_camera(bitcast<vec3f>(point.xyz));
  if (p.z < 0.02) { return out; }
  let radius = max(0.5 * view.point_size * clamp(view.focus / p.z, 0.6, 3.0), 0.6);
  let corner = corner_of(vertex);
  out.position = to_clip(view.focal * p.xy / p.z + 0.5 * view.size + corner * radius, 0.02 / p.z);
  out.color = unpack4x8unorm(point.w);
  out.at = corner;
  return out;
}

@fragment fn fragment(in: Point) -> @location(0) vec4f {
  if (dot(in.at, in.at) > 1.0) { discard; }
  return vec4f(in.color.rgb, 1.0);
}`;

/** A line with round ends, some pixels wide and smooth at its edges. */
const LINE = /* wgsl */ `
struct Line {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) color: vec4f,
  // Along and across the line, in pixels.
  @location(1) at: vec2f,
  // Its length, half its width, and how much of it is drawn and left out in turn.
  @location(2) @interpolate(flat) shape: vec4f,
}

fn line_vertex(vertex: u32, a: vec2f, b: vec2f, width: f32, dash: vec2f, color: vec4f) -> Line {
  var out: Line;
  let length = distance(a, b);
  let along = select(vec2f(1.0, 0.0), (b - a) / max(length, 1e-6), length > 1e-3);
  let margin = 0.5 * width + 1.0;
  let corner = corner_of(vertex);
  out.at = vec2f(select(-margin, length + margin, corner.x > 0.0), corner.y * margin);
  out.position = to_clip(a + along * out.at.x + vec2f(-along.y, along.x) * out.at.y, 0.5);
  out.color = color;
  out.shape = vec4f(length, 0.5 * width, dash);
  return out;
}

@fragment fn fragment(in: Line) -> @location(0) vec4f {
  let gap = in.shape.z + in.shape.w;
  if (gap > 0.0 && in.at.x - gap * floor(in.at.x / gap) > in.shape.z) { discard; }
  let outside = distance(in.at, vec2f(clamp(in.at.x, 0.0, in.shape.x), 0.0)) - in.shape.y;
  let alpha = in.color.a * clamp(0.5 - outside, 0.0, 1.0);
  if (alpha <= 0.0) { discard; }
  return vec4f(in.color.rgb * alpha, alpha);
}
`;

/** Lines given in CSS pixels: the horizon and the mark of the turning point. */
export const LINES = /* wgsl */ `${VIEW}${LINE}
struct Input {
  @location(0) ends: vec4f,
  // Width, and the lengths of a dash and of the gap after it.
  @location(1) style: vec3f,
  @location(2) color: vec4f,
}
@vertex fn vertex(@builtin(vertex_index) vertex: u32, in: Input) -> Line {
  let ends = in.ends * view.ratio;
  return line_vertex(vertex, ends.xy, ends.zw, in.style.x * view.ratio, in.style.yz * view.ratio, in.color);
}`;

/** Per camera: four edges of its picture, four lines from its centre, and the top edge again. */
export const LINES_PER_CAMERA = 9;
export const CAMERAS = /* wgsl */ `${VIEW}${LINE}
struct Input {
  @location(0) center: vec3f,
  @location(1) rotation: vec4f,
  @location(2) slope: vec2f,
  @location(3) arrived: f32,
}
const ACCENT = vec3f(0.949, 0.416, 0.129);
const SELECTED = vec3f(1.0, 0.945, 0.463);
const GLOW_SECONDS = 2.5;
const NEAR = 0.01;

fn turned(q: vec4f, v: vec3f) -> vec3f {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

@vertex fn vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32, in: Input) -> Line {
  var out: Line;
  out.position = OUTSIDE;
  let line = index / 6u;
  // Clockwise from the top left of the picture; y points down.
  var corners = array<vec2f, 4>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let depth = view.camera_depth;
  var a = to_camera(in.center + turned(in.rotation, vec3f(corners[line & 3u] * in.slope, 1.0) * depth));
  var b = to_camera(in.center + turned(in.rotation, vec3f(corners[(line + 1u) & 3u] * in.slope, 1.0) * depth));
  if (line >= 4u && line < 8u) { b = to_camera(in.center); }
  if (a.z < NEAR && b.z < NEAR) { return out; }
  // The part before the eye only.
  if (a.z < NEAR) { a = mix(b, a, (b.z - NEAR) / (b.z - a.z)); }
  if (b.z < NEAR) { b = mix(a, b, (a.z - NEAR) / (a.z - b.z)); }

  let is_selected = f32(instance) == view.selected;
  let glow = 1.0 - clamp((view.now - in.arrived) / GLOW_SECONDS, 0.0, 1.0);
  var width = select(1.0 + 1.5 * glow, 2.2, is_selected);
  // A heavier top edge shows which way is up.
  if (line == 8u) { width += 0.8; }
  let color = select(mix(ACCENT, vec3f(1.0), glow), SELECTED, is_selected);
  let alpha = select(mix(view.camera_alpha, 1.0, glow), 1.0, is_selected);
  var strip = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
  let middle = 0.5 * view.size;
  return line_vertex(strip[index % 6u], view.focal * a.xy / a.z + middle, view.focal * b.xy / b.z + middle,
    width * view.ratio, vec2f(0.0), vec4f(color, alpha));
}`;
