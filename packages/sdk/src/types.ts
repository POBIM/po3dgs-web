export interface AdapterSummary {
  name: string;
  backend: string;
  device_type: string;
  driver: string;
  max_buffer_size: number;
  max_storage_buffer_binding_size: number;
  max_storage_buffers_per_shader_stage: number;
  /** Subgroup kernels are available; without them training is slower. */
  subgroups: boolean;
}

/** Training settings of the PO3DGS desktop app, with the same defaults and the same plan. */
export interface TrainConfig {
  /** Training steps (20,000). Raised when the photos need more to finish growing. */
  iterations?: number;
  /** Splats in the finished model (6,000,000), lowered to what the GPU can hold. */
  max_splats?: number;
  /** Grow 1.55x past `max_splats`, then distill back to it (true). */
  compact_sharp?: boolean;
  /** Finish with a short polish once splat growth saturates (true). */
  saturation_stop?: boolean;
  /** Learn the exposure of every photo (true). */
  exposure_compensation?: boolean;
  /** Fisheye photos: "gut" is the sharper 3D ray response, "ewa" is about a third faster. */
  renderer?: "gut" | "ewa";
  /**
   * "coarse" trains the first half of the steps with photos of half the size. "fast" starts at a
   * quarter of the size, and works back from half of the pixels only ("off").
   */
  schedule?: "off" | "coarse" | "fast";
  /** Passes over the photos before growth starts: 1.5, 2, 3 or 4 (2). */
  warmup_epochs?: number;
  /** Steps between refinements; 0 picks them from the number of photos. */
  refine_every?: number;
  /** With `refine_every` over 200, lengthen the run to keep its number of refinements (true). */
  scale_steps_with_refine?: boolean;
  /** Single trainer options, applied last. Unknown names are an error. */
  advanced?: AdvancedTrainOptions;
}

/** Options of the desktop's `posplats train`. */
export interface AdvancedTrainOptions {
  total_steps?: number;
  max_splats?: number;
  target_splats?: number;
  seed?: number;
  max_init_seeds?: number;
  sphere_init?: boolean;
  /** Keep every Nth photo out of training, to score the model with `evaluate()`. */
  holdout_every?: number;
  /** Coarse-to-fine levels as `FACTOR:FRACTION` pairs, e.g. "4:0.2,2:0.5". */
  resolution_schedule?: string;
  resolution_growth_factor?: number;
  patch_pixels?: number;
  hard_view_fraction?: number;
  post_growth_keep?: number;
  selective_adam?: boolean;
  morton_reorder?: boolean;
  grid_balance?: boolean;
  bwd_pixel_stride?: 1 | 2;
  /** Camera pose refinement learning rate (0.0001); 0 keeps the poses. */
  pose_lr?: number;
  growth_start_iter?: number;
  min_scale_factor?: number;
  metric_every?: number;
  /** Steps between loss readbacks, each of which waits for the GPU (10). */
  loss_every?: number;
  gpu_cache_mib?: number;
  /** World down direction. */
  down?: [number, number, number];
  /** Single fields of the training policy, e.g. `{ exposure_version: 4 }`. */
  policy?: Record<string, unknown>;
}

/** What a run will do. `notes` says where it differs from the settings, and why. */
export interface TrainPlan {
  options: Required<Omit<AdvancedTrainOptions, "down">> & { down: [number, number, number] | null };
  notes: string[];
}

export type TrainPhase = "warmup" | "growth" | "settle" | "polish" | "done";

/** What one refinement did to the splats. */
export interface RefineStats {
  num_added: number;
  num_split_high_grad: number;
  num_pruned: number;
  num_pruned_non_finite: number;
  num_pruned_weak_views: number;
  num_pruned_low_weight: number;
  num_pruned_hidden: number;
  num_buried: number;
  num_pruned_near: number;
  num_capped: number;
  num_shrunk_bloat: number;
  num_merged: number;
  total_splats: number;
  before: number;
  split_budget: number;
}

/** Shape and opacity of the splats: how sharp, solid and needle-like they are. */
export interface CloudStats {
  step: number;
  splats: number;
  scale_p50: number;
  scale_p90: number;
  scale_p99: number;
  solid_pct: number;
  opac_p50: number;
  needle_pct: number;
}

export interface GridBalanceSummary {
  observed_views: number;
  solved_pct: number;
  stagnant_pct: number;
  center_err: number;
  edge_err: number;
  progress: number;
}

/** Growth stopped paying off: the run now ends at `end`, after a polish. */
export interface SaturationEvent {
  step: number;
  end: number;
  target: number;
  polish_steps: number;
  net_growth: number;
  budget_fill: number;
  splats: number;
  window: number;
}

export interface StepStats {
  step: number;
  /** Last step of this run; earlier than planned once growth has saturated. */
  total: number;
  phase: TrainPhase;
  num_splats: number;
  view_index: number;
  /** The photo was trained at `1/shrink` of its size; steps get slower when that reaches 1. */
  shrink: number;
  /** The newest loss read back (see `loss_every`), usually that of the step before; NaN before the first one. */
  loss: number;
  /** The newest PSNR of a training photo, in dB. */
  psnr: number | null;
  step_ms: number;
  refine: RefineStats | null;
  cloud: CloudStats | null;
  grid: GridBalanceSummary | null;
  saturation: SaturationEvent | null;
}

export interface ViewScores {
  views: number;
  psnr: number;
  psnr_aligned: number;
  ssim_aligned: number;
  [metric: string]: unknown;
}

/** Scores of the photos kept out of training, next to as many trained ones. */
export interface Evaluation {
  held_out: ViewScores;
  training: ViewScores;
}

export interface CameraPoseExport {
  name: string;
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  /** Radial distortion of the photo as taken; 0 or absent once straightened. */
  k?: number;
  center: [number, number, number];
  qwxyz: [number, number, number, number];
  txyz: [number, number, number];
}

export interface SfmStats {
  total_images: number;
  registered_images: number;
  num_points: number;
  verified_pairs: number;
  mean_reproj_error_px: number;
  elapsed_ms: number;
  /** Points among them that a network added on plain surfaces. */
  depth_points?: number;
  /** Photos that found no place. */
  missing: string[];
  /** What the user should know, e.g. that a weaker method was used. */
  warnings: string[];
}

/** An image file; a blob is only a reference, whose bytes the browser need not hold in the page. */
export type ImageFile = Blob | Uint8Array;

export interface SfmReconstruction {
  camerasBin: Uint8Array;
  imagesBin: Uint8Array;
  points3dBin: Uint8Array;
  stats: SfmStats;
  cameras: CameraPoseExport[];
  imageNames: string[];
  imageBlobs: ImageFile[];
  /** Masks of the photos that have a rim without a picture, by photo name. */
  maskNames?: string[];
  maskBlobs?: ImageFile[];
}
