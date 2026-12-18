export interface AdapterSummary {
  name: string;
  backend: string;
  device_type: string;
  driver: string;
  max_buffer_size: number;
  max_storage_buffer_binding_size: number;
}

export interface TrainConfig {
  total_steps?: number;
  max_splats?: number;
  sh_degree?: number;
  lr_mean?: number;
  lr_mean_end?: number;
  lr_rotation?: number;
  lr_scale?: number;
  lr_sh?: number;
  lr_opacity?: number;
  ssim_weight?: number;
  refine_every?: number;
  seed?: number;
}

export interface StepStats {
  step: number;
  loss: number;
  num_splats: number;
  view_index: number;
  step_ms: number;
}

export interface SfmConfig {
  max_image_dim?: number;
  max_features?: number;
  match_ratio?: number;
  focal_factor?: number;
  reproj_thresh_px?: number;
  min_triangulation_angle_deg?: number;
  ransac_trials?: number;
  global_ba_iters?: number;
  seed?: number;
}

export interface CameraPoseExport {
  name: string;
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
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
}

export interface SfmReconstruction {
  camerasBin: Uint8Array;
  imagesBin: Uint8Array;
  points3dBin: Uint8Array;
  stats: SfmStats;
  cameras: CameraPoseExport[];
  imageNames: string[];
  imageBlobs: Uint8Array[];
}

export interface ExternalKeypoint {
  x: number;
  y: number;
  scale: number;
  orientation: number;
  response: number;
  rgb: [number, number, number];
}

export interface ExternalFeaturesPayload {
  views: Array<{
    name: string;
    width: number;
    height: number;
    focal_px?: number;
    keypoints: ExternalKeypoint[];
  }>;
  matches: Array<{
    view_a: number;
    view_b: number;
    matches: Array<{ idx_a: number; idx_b: number; score: number }>;
  }>;
}
