import type { MapSnapshot, PipelineStep, RefinePoint, SfmStats, TrainingPoint } from "@po3dgs/web-sdk";
import type { jobLog } from "../../lib/job-log";
import type { StudioState } from "../../lib/session";
import type { Translate } from "../../lib/use-studio";

type JobLog = typeof jobLog;

export interface TimingBar {
  id: string;
  label: string;
  ms: number;
  tone: "accent" | "teal";
}

export interface ProjectedCamera {
  x: number;
  y: number;
  /** Optional unit look direction projected onto the ground plane. */
  dx?: number;
  dy?: number;
}

export interface ProjectedPoint {
  x: number;
  y: number;
  r: number;
  g: number;
  b: number;
}

export interface CameraMapProjection {
  cameras: ProjectedCamera[];
  points: ProjectedPoint[];
  totalPointCount: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

export interface PhotoContributionRow {
  index: number;
  name: string;
  placed: boolean | null;
  featuresKept: number | null;
  featuresTotal: number | null;
  validPairs: number;
  inliers: number;
  /** Normalized 0..1 contribution relative to the highest-contributing photo. */
  share: number;
}

export interface PreparedReport {
  hasData: boolean;
  title: string;
  subtitle: string;
  registeredCameras: number | null;
  totalPhotos: number | null;
  registrationPct: number | null;
  pointsCount: number | null;
  splatsCount: number | null;
  latestPsnr: number | null;
  totalTimeMs: number | null;
  timingBars: TimingBar[];
  cameraMap: CameraMapProjection | null;
  training: readonly TrainingPoint[];
  refines: readonly RefinePoint[];
  photoRows: PhotoContributionRow[];
  hasFeatures: boolean;
  hasPairs: boolean;
  warnings: readonly string[];
  missingPhotos: readonly string[];
}

const STEP_LABELS: Record<PipelineStep, string> = {
  frames: "report.step_frames",
  masks: "report.step_masks",
  features: "report.step_features",
  matching: "report.step_matching",
  cameras: "report.step_cameras",
  radius: "report.step_radius",
  refine: "report.step_refine",
  completion: "report.step_completion",
  export: "report.step_export",
  depth: "report.step_depth",
};

const MAX_DRAWN_POINTS = 12_000;

/** Build an orthonormal basis (u, v) on the horizontal plane perpendicular to `up`. */
function groundBasis(up: [number, number, number] | null): {
  u: [number, number, number];
  v: [number, number, number];
} {
  if (!up) {
    // COLMAP convention: -Y is up, so X-Z is the ground plane.
    return { u: [1, 0, 0], v: [0, 0, 1] };
  }
  const len = Math.hypot(up[0], up[1], up[2]);
  if (!Number.isFinite(len) || len < 1e-6) {
    return { u: [1, 0, 0], v: [0, 0, 1] };
  }
  const ux = up[0] / len;
  const uy = up[1] / len;
  const uz = up[2] / len;

  // Choose a reference vector not parallel to up.
  const ref: [number, number, number] = Math.abs(ux) < 0.85 ? [1, 0, 0] : [0, 0, 1];
  // v = normalize(up x ref)
  let vx = uy * ref[2] - uz * ref[1];
  let vy = uz * ref[0] - ux * ref[2];
  let vz = ux * ref[1] - uy * ref[0];
  const vLen = Math.hypot(vx, vy, vz);
  vx /= vLen;
  vy /= vLen;
  vz /= vLen;

  // u = v x up (right-handed on the ground plane)
  const rx = vy * uz - vz * uy;
  const ry = vz * ux - vx * uz;
  const rz = vx * uy - vy * ux;
  return { u: [rx, ry, rz], v: [vx, vy, vz] };
}

/** Rotate local camera forward (+Z in COLMAP camera frame) by camera-to-world quaternion (x, y, z, w). */
function cameraForwardWorld(qx: number, qy: number, qz: number, qw: number): [number, number, number] {
  const fx = 2 * (qx * qz + qw * qy);
  const fy = 2 * (qy * qz - qw * qx);
  const fz = 1 - 2 * (qx * qx + qy * qy);
  return [fx, fy, fz];
}

function buildCameraMapProjection({ up, poses, points: pts, colors: cols }: MapSnapshot): CameraMapProjection | null {
  const { u, v } = groundBasis(up);
  const project = (x: number, y: number, z: number): [number, number] => [
    x * u[0] + y * u[1] + z * u[2],
    x * v[0] + y * v[1] + z * v[2],
  ];

  const cameras: ProjectedCamera[] = [];
  const points: ProjectedPoint[] = [];

  for (let i = 0; i + 6 < poses.length; i += 7) {
    const [cx, cy, cz] = poses.subarray(i, i + 3);
    if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(cz)) continue;
    const [px, py] = project(cx, cy, cz);
    const [fx, fy, fz] = cameraForwardWorld(poses[i + 3], poses[i + 4], poses[i + 5], poses[i + 6]);
    const [dfx, dfy] = project(fx, fy, fz);
    const dLen = Math.hypot(dfx, dfy);
    cameras.push(dLen > 1e-4 ? { x: px, y: py, dx: dfx / dLen, dy: dfy / dLen } : { x: px, y: py });
  }
  const totalPointCount = Math.floor(pts.length / 3);
  const stride = Math.max(1, Math.ceil(totalPointCount / MAX_DRAWN_POINTS));
  for (let i = 0; i < totalPointCount; i += stride) {
    const pi = i * 3;
    const [x, y, z] = pts.subarray(pi, pi + 3);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    const [px, py] = project(x, y, z);
    points.push({ x: px, y: py, r: cols[pi], g: cols[pi + 1], b: cols[pi + 2] });
  }

  if (cameras.length === 0 && points.length === 0) return null;

  // Compute robust bounds anchored on cameras (plus inner points so outliers never squash cameras).
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  const include = (x: number, y: number) => {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  };

  for (const c of cameras) include(c.x, c.y);

  if (cameras.length === 0) {
    for (const p of points) include(p.x, p.y);
  } else if (points.length > 0) {
    // Show where most points lie. A few far ones must not make the rest small.
    const xs = points.map((p) => p.x).sort((a, b) => a - b);
    const ys = points.map((p) => p.y).sort((a, b) => a - b);
    const low = Math.floor(points.length * 0.04);
    const high = points.length - 1 - low;
    include(xs[low], ys[low]);
    include(xs[high], ys[high]);
  }

  if (!Number.isFinite(minX)) return null;
  if (maxX - minX < 1e-4) {
    minX -= 1;
    maxX += 1;
  }
  if (maxY - minY < 1e-4) {
    minY -= 1;
    maxY += 1;
  }

  return { cameras, points, totalPointCount, minX, maxX, minY, maxY };
}

const projections = new WeakMap<MapSnapshot, CameraMapProjection | null>();

/** The same map gives the same object, so it is projected and drawn once while training goes on. */
function projectionOf(map: MapSnapshot): CameraMapProjection | null {
  let projection = projections.get(map);
  if (projection === undefined) {
    projection = buildCameraMapProjection(map);
    projections.set(map, projection);
  }
  return projection;
}

function buildPhotoContribution(log: JobLog, sfm: SfmStats | null): {
  rows: PhotoContributionRow[];
  hasFeatures: boolean;
  hasPairs: boolean;
} {
  const photoCount = log.photos.length;
  const hasFeatures = log.features.size > 0;
  const hasPairs = log.pairs.length > 0;
  if (photoCount === 0 || (!hasFeatures && !hasPairs)) {
    return { rows: [], hasFeatures, hasPairs };
  }

  const placedSet = log.map ? new Set<number>(Array.from(log.map.photos)) : null;
  const missingNames = sfm ? new Set<string>(sfm.missing) : null;

  const validPairs = new Int32Array(photoCount);
  const inliers = new Int32Array(photoCount);

  for (const pair of log.pairs) {
    if (!pair.valid) continue;
    if (pair.a >= 0 && pair.a < photoCount) {
      validPairs[pair.a]++;
      inliers[pair.a] += Math.max(0, pair.inliers);
    }
    if (pair.b >= 0 && pair.b < photoCount) {
      validPairs[pair.b]++;
      inliers[pair.b] += Math.max(0, pair.inliers);
    }
  }

  const rawScores = new Float64Array(photoCount);
  let maxScore = 0;

  for (let i = 0; i < photoCount; i++) {
    const feat = log.features.get(i);
    const score = hasPairs ? inliers[i] : feat ? feat.kept || feat.count : placedSet?.has(i) ? 1 : 0;
    rawScores[i] = score;
    if (score > maxScore) maxScore = score;
  }

  const rows: PhotoContributionRow[] = [];
  for (let i = 0; i < photoCount; i++) {
    const name = log.photos[i]?.name ?? `photo-${i + 1}`;
    const feat = log.features.get(i);
    const placed = placedSet ? placedSet.has(i) : missingNames ? !missingNames.has(name) : null;
    rows.push({
      index: i,
      name,
      placed,
      featuresKept: feat ? feat.kept : null,
      featuresTotal: feat ? feat.count : null,
      validPairs: validPairs[i],
      inliers: inliers[i],
      share: maxScore > 0 ? rawScores[i] / maxScore : 0,
    });
  }

  // Sort by contribution descending, keeping unplaced photos visible at the bottom.
  rows.sort((a, b) => {
    if (b.inliers !== a.inliers) return b.inliers - a.inliers;
    if (b.validPairs !== a.validPairs) return b.validPairs - a.validPairs;
    const bf = b.featuresKept ?? b.featuresTotal ?? 0;
    const af = a.featuresKept ?? a.featuresTotal ?? 0;
    if (bf !== af) return bf - af;
    return a.index - b.index;
  });

  return { rows, hasFeatures, hasPairs };
}

/** What the report needs of the studio's state. */
export type ReportJob = Pick<StudioState, "scene" | "source" | "sfm" | "model">;

export function prepareReport(
  job: ReportJob,
  log: JobLog,
  views: number,
  t: Translate
): PreparedReport {
  const { sfm, model, source } = job;
  const { training, refines } = log;

  // Timing bars
  const timingBars: TimingBar[] = [];
  const now = performance.now();
  for (const s of log.steps) {
    const ms = Math.max(0, (s.ended ?? now) - s.started);
    if (ms <= 0 && s.done === 0) continue;
    timingBars.push({ id: s.step, label: t(STEP_LABELS[s.step] as Parameters<Translate>[0]), ms, tone: "accent" });
  }
  if (timingBars.length === 0 && sfm && sfm.elapsed_ms > 0) {
    timingBars.push({ id: "sfm", label: t("report.step_sfm"), ms: sfm.elapsed_ms, tone: "accent" });
  }

  const { trainMs } = log;
  if (trainMs !== null && trainMs > 0) {
    timingBars.push({ id: "training", label: t("report.step_training"), ms: trainMs, tone: "teal" });
  }

  // Camera map projection
  const cameraMap = log.map && projectionOf(log.map);

  // KPIs — never invent values that do not exist.
  const totalPhotos =
    sfm?.total_images ?? (log.photos.length > 0 ? log.photos.length : null);
  const registeredCameras =
    sfm?.registered_images ??
    (log.map ? log.map.photos.length : cameraMap ? cameraMap.cameras.length : null);
  const registrationPct =
    registeredCameras !== null && totalPhotos !== null && totalPhotos > 0
      ? (registeredCameras / totalPhotos) * 100
      : null;

  const pointsCount =
    sfm?.num_points ??
    (log.map && log.map.points.length >= 3 ? Math.floor(log.map.points.length / 3) : null);

  const lastTrain = training.at(-1) ?? null;
  const splatsCount =
    model?.splats ??
    log.splats?.count ??
    (lastTrain && lastTrain.splats > 0 ? lastTrain.splats : null);

  const latestPsnr = model?.psnr ?? log.psnr;

  const totalTimeMs =
    timingBars.length > 0 ? timingBars.reduce((acc, b) => acc + b.ms, 0) : null;

  const { rows: photoRows, hasFeatures, hasPairs } = buildPhotoContribution(log, sfm);

  // Header title & subtitle (only real metadata parts)
  const title = job.scene || t("report.title");
  const subtitleParts: string[] = [];
  if (source) {
    const key =
      source === "video"
        ? "report.source_video"
        : source === "colmap"
          ? "report.source_colmap"
          : "report.source_photos";
    subtitleParts.push(t(key));
  }
  if (sfm && Number.isFinite(sfm.mean_reproj_error_px) && sfm.mean_reproj_error_px > 0) {
    subtitleParts.push(`RMSE ${sfm.mean_reproj_error_px.toFixed(2)} px`);
  }

  const hasData =
    model !== null ||
    sfm !== null ||
    log.steps.length > 0 ||
    log.training.length > 0 ||
    log.map !== null ||
    log.splats !== null ||
    log.photos.length > 0 ||
    views > 0;

  return {
    hasData,
    title,
    subtitle: subtitleParts.join(" · "),
    registeredCameras,
    totalPhotos,
    registrationPct,
    pointsCount,
    splatsCount,
    latestPsnr,
    totalTimeMs,
    timingBars,
    cameraMap,
    training,
    refines,
    photoRows,
    hasFeatures,
    hasPairs,
    warnings: sfm?.warnings ?? [],
    missingPhotos: sfm?.missing ?? [],
  };
}
