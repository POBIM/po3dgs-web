import type { MapSnapshot, PipelineStep, RefinePoint, SfmStats, TrainingPoint } from "@po3dgs/web-sdk";
import type { jobLog } from "../../lib/job-log";
import type { Lang } from "../../lib/i18n";
import type { StudioState } from "../../lib/session";
import type { Translate } from "../../lib/use-studio";
import { formatDateTime } from "./format";
import type { ReportStoreSnapshot } from "./report-views";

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
  features: "report.step_features",
  matching: "report.step_matching",
  cameras: "report.step_cameras",
  radius: "report.step_radius",
  refine: "report.step_refine",
  completion: "report.step_completion",
  export: "report.step_export",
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

export function buildCameraMapProjection(
  map: MapSnapshot | null,
  fallbackCameras: readonly number[] | null,
  fallbackUp: [number, number, number] | null
): CameraMapProjection | null {
  const up = map?.up ?? fallbackUp ?? null;
  const { u, v } = groundBasis(up);
  const project = (x: number, y: number, z: number): [number, number] => [
    x * u[0] + y * u[1] + z * u[2],
    x * v[0] + y * v[1] + z * v[2],
  ];

  const cameras: ProjectedCamera[] = [];
  const points: ProjectedPoint[] = [];
  let totalPointCount = 0;

  if (map && map.poses.length >= 7) {
    const poses = map.poses;
    for (let i = 0; i + 6 < poses.length; i += 7) {
      const cx = poses[i];
      const cy = poses[i + 1];
      const cz = poses[i + 2];
      if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(cz)) continue;
      const [px, py] = project(cx, cy, cz);
      const [fx, fy, fz] = cameraForwardWorld(poses[i + 3], poses[i + 4], poses[i + 5], poses[i + 6]);
      const [dfx, dfy] = project(fx, fy, fz);
      const dLen = Math.hypot(dfx, dfy);
      cameras.push(dLen > 1e-4 ? { x: px, y: py, dx: dfx / dLen, dy: dfy / dLen } : { x: px, y: py });
    }
    totalPointCount = Math.floor(map.points.length / 3);
    if (totalPointCount > 0) {
      const stride = Math.max(1, Math.ceil(totalPointCount / MAX_DRAWN_POINTS));
      const pts = map.points;
      const cols = map.colors;
      for (let i = 0; i < totalPointCount; i += stride) {
        const pi = i * 3;
        const x = pts[pi];
        const y = pts[pi + 1];
        const z = pts[pi + 2];
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
        const [px, py] = project(x, y, z);
        const r = pi + 2 < cols.length ? cols[pi] : 120;
        const g = pi + 2 < cols.length ? cols[pi + 1] : 112;
        const b = pi + 2 < cols.length ? cols[pi + 2] : 104;
        points.push({ x: px, y: py, r, g, b });
      }
    }
  } else if (fallbackCameras && fallbackCameras.length >= 3) {
    for (let i = 0; i + 2 < fallbackCameras.length; i += 3) {
      const cx = fallbackCameras[i];
      const cy = fallbackCameras[i + 1];
      const cz = fallbackCameras[i + 2];
      if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(cz)) continue;
      const [px, py] = project(cx, cy, cz);
      cameras.push({ x: px, y: py });
    }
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
    // Include points within 3x the camera bounding extent so the scene footprint is visible without extreme outliers.
    const camSpan = Math.max(maxX - minX, maxY - minY, 1);
    const camMidX = (minX + maxX) / 2;
    const camMidY = (minY + maxY) / 2;
    const limit = camSpan * 1.6;
    for (const p of points) {
      if (Math.abs(p.x - camMidX) <= limit && Math.abs(p.y - camMidY) <= limit) {
        include(p.x, p.y);
      }
    }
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
    projection = buildCameraMapProjection(map, null, null);
    projections.set(map, projection);
  }
  return projection;
}

function buildPhotoContribution(log: JobLog, sfmStats: SfmStats | null): {
  rows: PhotoContributionRow[];
  hasFeatures: boolean;
  hasPairs: boolean;
} {
  const photoCount = log.photos.length;
  const hasFeatures = log.features.size > 0;
  const hasPairs = log.pairs.length > 0;
  if (photoCount === 0 || (!hasFeatures && !hasPairs && !log.map)) {
    return { rows: [], hasFeatures, hasPairs };
  }

  const placedSet = log.map ? new Set<number>(Array.from(log.map.photos)) : null;
  const missingNames = sfmStats ? new Set<string>(sfmStats.missing) : null;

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

export function prepareReport(
  studioState: StudioState,
  log: JobLog,
  store: ReportStoreSnapshot,
  t: Translate,
  lang: Lang
): PreparedReport {
  const hasLiveData =
    studioState.model !== null ||
    studioState.sfm !== null ||
    log.steps.length > 0 ||
    log.training.length > 0 ||
    log.map !== null ||
    log.splats !== null ||
    log.photos.length > 0 ||
    studioState.loss.length > 0;

  const saved = !hasLiveData ? store.savedReport : null;
  const sfmStats = studioState.sfm?.stats ?? null;

  // Training series: prefer jobLog.training (has PSNR + splats), else savedReport.training, else studioState.loss.
  const training: readonly TrainingPoint[] =
    log.training.length > 0
      ? log.training
      : saved && saved.report.training.length > 0
        ? saved.report.training
        : studioState.loss.map((p) => ({
            step: p.step,
            loss: p.loss,
            psnr: null,
            splats: studioState.model?.splats ?? 0,
          }));

  const refines: readonly RefinePoint[] =
    log.refines.length > 0 ? log.refines : saved ? saved.report.refines : [];

  // Timing bars
  const timingBars: TimingBar[] = [];
  if (log.steps.length > 0) {
    const now = performance.now();
    for (const s of log.steps) {
      const ms = Math.max(0, (s.ended ?? now) - s.started);
      if (ms <= 0 && s.done === 0) continue;
      const key = STEP_LABELS[s.step] as Parameters<Translate>[0];
      timingBars.push({ id: s.step, label: t(key), ms, tone: "accent" });
    }
  } else if (saved) {
    for (const [step, ms] of Object.entries(saved.report.steps)) {
      if (typeof ms !== "number" || !Number.isFinite(ms) || ms <= 0) continue;
      const key = STEP_LABELS[step as PipelineStep] as Parameters<Translate>[0] | undefined;
      timingBars.push({ id: step, label: key ? t(key) : step, ms, tone: "accent" });
    }
  } else if (sfmStats && sfmStats.elapsed_ms > 0) {
    timingBars.push({ id: "sfm", label: t("report.step_sfm"), ms: sfmStats.elapsed_ms, tone: "accent" });
  }

  const trainMs = log.trainMs ?? saved?.report.trainMs ?? null;
  if (trainMs !== null && trainMs > 0) {
    timingBars.push({ id: "training", label: t("report.step_training"), ms: trainMs, tone: "teal" });
  }

  // Camera map projection
  const cameraMap = log.map
    ? projectionOf(log.map)
    : buildCameraMapProjection(null, saved ? saved.report.cameras : null, saved ? saved.report.up : null);

  // KPIs — never invent values that do not exist.
  const totalPhotos =
    sfmStats?.total_images ?? (log.photos.length > 0 ? log.photos.length : null);
  const registeredCameras =
    sfmStats?.registered_images ??
    (log.map ? log.map.photos.length : cameraMap ? cameraMap.cameras.length : null);
  const registrationPct =
    registeredCameras !== null && totalPhotos !== null && totalPhotos > 0
      ? (registeredCameras / totalPhotos) * 100
      : null;

  const pointsCount =
    sfmStats?.num_points ??
    (log.map && log.map.points.length >= 3 ? Math.floor(log.map.points.length / 3) : null);

  const lastTrain = training.at(-1) ?? null;
  const splatsCount =
    studioState.model?.splats ??
    log.splats?.count ??
    (lastTrain && lastTrain.splats > 0 ? lastTrain.splats : null);

  let latestPsnr: number | null = studioState.model?.psnr ?? null;
  if (latestPsnr === null) {
    for (let i = training.length - 1; i >= 0; i--) {
      const p = training[i].psnr;
      if (p !== null && Number.isFinite(p)) {
        latestPsnr = p;
        break;
      }
    }
  }

  const totalTimeMs =
    timingBars.length > 0 ? timingBars.reduce((acc, b) => acc + b.ms, 0) : null;

  const { rows: photoRows, hasFeatures, hasPairs } = buildPhotoContribution(log, sfmStats);

  // Header title & subtitle (only real metadata parts)
  const title = studioState.scene || saved?.name || t("report.title");
  const subtitleParts: string[] = [];
  const sourceKind = studioState.staged?.kind ?? saved?.source ?? null;
  if (studioState.staged?.label && studioState.staged.label !== title) {
    subtitleParts.push(studioState.staged.label);
  }
  if (sourceKind) {
    const key =
      sourceKind === "video"
        ? "report.source_video"
        : sourceKind === "colmap"
          ? "report.source_colmap"
          : "report.source_photos";
    subtitleParts.push(t(key));
  }
  if (sfmStats && Number.isFinite(sfmStats.mean_reproj_error_px) && sfmStats.mean_reproj_error_px > 0) {
    subtitleParts.push(`RMSE ${sfmStats.mean_reproj_error_px.toFixed(2)} px`);
  }
  if (saved?.created) {
    const dt = formatDateTime(saved.created, lang);
    if (dt) subtitleParts.push(dt);
  }

  const hasData =
    hasLiveData ||
    saved !== null ||
    store.views.length > 0;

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
    warnings: sfmStats?.warnings ?? [],
    missingPhotos: sfmStats?.missing ?? [],
  };
}
