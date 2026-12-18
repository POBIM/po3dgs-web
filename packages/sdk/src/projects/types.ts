// SPDX-License-Identifier: MIT
import type { PipelineStep } from "../pipeline";
import type { CameraPoseExport, SfmReconstruction, SfmStats } from "../types";

export type ProjectState = "cameras" | "trained";

/** What the projects page lists. Small, so that listing does not read any model. */
export interface ProjectMeta {
  id: string;
  name: string;
  /** Milliseconds since 1970. */
  created: number;
  updated: number;
  source: "photos" | "video" | "colmap";
  state: ProjectState;
  photos: number;
  sfm: SfmStats | null;
  splats: number | null;
  steps: number | null;
  psnr: number | null;
  /** Bytes in browser storage. */
  bytes: number;
}

export interface TrainingPoint {
  step: number;
  loss: number | null;
  psnr: number | null;
  splats: number;
}

export interface RefinePoint {
  step: number;
  added: number;
  pruned: number;
  total: number;
}

/** The numbers behind the report page, kept with the project. */
export interface ProjectReport {
  /** Milliseconds per step of the camera placement. */
  steps: Partial<Record<PipelineStep, number>>;
  trainMs: number | null;
  training: TrainingPoint[];
  refines: RefinePoint[];
  /** Camera centres and the up direction, for the map seen from above. */
  cameras: number[];
  up: [number, number, number] | null;
}

/** The placed cameras of a project. The photos are read from storage when something uses them. */
export interface ProjectCameras {
  stats: SfmStats;
  cameras: CameraPoseExport[];
  photos: File[];
  camerasBin: Uint8Array;
  imagesBin: Uint8Array;
  points3dBin: Uint8Array;
}

/** Projects in the browser's own storage (OPFS). Nothing leaves the computer. */
export interface ProjectStore {
  list(): Promise<ProjectMeta[]>;
  /** Saves cameras, points and photos, and returns the new project. */
  create(project: Pick<ProjectMeta, "name" | "source">, sfm: SfmReconstruction): Promise<ProjectMeta>;
  /** Saves the trained model as it is; a later call replaces it. */
  saveModel(id: string, ply: Uint8Array, numbers: Pick<ProjectMeta, "splats" | "steps" | "psnr">): Promise<void>;
  saveReport(id: string, report: ProjectReport): Promise<void>;
  /** A small JPEG for the list. */
  saveThumbnail(id: string, image: Blob): Promise<void>;
  thumbnail(id: string): Promise<Blob | null>;
  openSfm(id: string): Promise<SfmReconstruction | null>;
  /** Like `openSfm`, without loading the photos. */
  openCameras(id: string): Promise<ProjectCameras | null>;
  /** The trained `.ply`. It is read from storage when something uses it, and gone once the model is saved again. */
  openModel(id: string): Promise<File | null>;
  openReport(id: string): Promise<ProjectReport | null>;
  rename(id: string, name: string): Promise<void>;
  remove(id: string): Promise<void>;
  /** Bytes used and available for this site. */
  usage(): Promise<{ used: number; quota: number }>;
}
