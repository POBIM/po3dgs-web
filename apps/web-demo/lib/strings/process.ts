import type { Strings } from "./types";

/**
 * Strings for the processing page (Thai, English), matching PO3DGS desktop wording.
 * Keys avoid collisions with existing keys in `lib/i18n.ts`.
 */
export const processStrings = {
  // Stage short labels for the header state chip
  "proc.stage.cameras": ["จัดกล้อง", "Cameras"],
  "proc.stage.training": ["เทรน", "Train"],

  // Header telemetry & actions
  "proc.stat.cameras": ["กล้อง", "Cameras"],
  "proc.stat.frames_n": ["{0} ภาพ", "{0} images"],
  "proc.stat.points": ["จุด 3 มิติ", "3D points"],
  "proc.stat.splats": ["Splat", "Splats"],
  "proc.stat.eta_short": ["เหลือ", "ETA"],
  "proc.stat.eta_least": ["เหลืออย่างน้อย", "At least"],
  "proc.action.log_show": ["แสดงบันทึก", "Show log"],
  "proc.action.log_hide": ["ซ่อนบันทึก", "Hide log"],

  // Toolbar tabs & toggles
  "proc.tab.3d": ["3D", "3D"],
  "proc.tab.3d.hint": ["มุมมอง 3 มิติแบบสด", "Live 3D view"],
  "proc.tab.frames": ["เฟรม", "Frames"],
  "proc.tab.pairs": ["จับคู่", "Pairs"],
  "proc.tab.pairs.hint": ["จับคู่ภาพ", "Matched pairs"],
  "proc.tab.charts": ["กราฟ", "Charts"],
  "proc.follow": ["ติดตามอัตโนมัติ", "Follow automatically"],
  "proc.follow.hint": [
    "สลับมุมมองตามขั้นตอนที่กำลังทำ: ถอด feature → เฟรม, จับคู่ → จับคู่, วางกล้อง/เทรน → 3D",
    "Switches view to match what the job is doing: features → Frames, matching → Pairs, cameras/training → 3D",
  ],

  // 8-step PIPELINE_STEPS strip
  "proc.step.frames": ["ดึงเฟรม", "Frames"],
  "proc.step.masks": ["ตัดคนและฟ้า", "People and sky"],
  "proc.step.features": ["ถอด feature", "Features"],
  "proc.step.matching": ["จับคู่ภาพ", "Match pairs"],
  "proc.step.cameras": ["วางกล้อง", "Place cameras"],
  "proc.step.radius": ["จับคู่รัศมี", "Radius pairs"],
  "proc.step.refine": ["ปรับกล้องละเอียด", "Refine cameras"],
  "proc.step.completion": ["เติมจุด 3 มิติ", "Complete points"],
  "proc.step.export": ["ส่งออก", "Export"],
  "proc.step.depth": ["เติมพื้นผิว", "Fill surfaces"],

  // What goes on where the strip does not tell
  "proc.now.reading": ["กำลังอ่านไฟล์…", "Reading the file…"],
  "proc.now.frames": ["กำลังดึงภาพจากวิดีโอ {0}/{1}", "Taking photos from the video {0}/{1}"],
  "proc.now.masks": ["กำลังโหลดโมเดลหาคนและฟ้า {0}/{1} MB", "Loading the model that finds people and sky {0}/{1} MB"],
  "proc.now.matcher": ["กำลังโหลดโมเดลจับคู่ภาพ {0}/{1} MB", "Loading the model that matches photos {0}/{1} MB"],
  "proc.now.depth": ["กำลังโหลดโมเดลเติมจุด {0}/{1} MB", "Loading the model that adds points {0}/{1} MB"],
  "proc.now.preparing": ["กำลังเตรียมรูปภาพ…", "Preparing the photos…"],
  "proc.now.photos": ["กำลังส่งรูปเข้าตัวเทรน {0}/{1}", "Loading photos for training {0}/{1}"],
  "proc.now.training": ["กำลังเตรียมเทรน…", "Preparing the training…"],

  // Pair pass names
  "proc.pass.coarse": ["หยาบ 2K", "coarse 2K"],
  "proc.pass.radius": ["รัศมี 2K", "radius 2K"],
  "proc.pass.completion": ["เติมจุด", "completion"],

  // Frames view
  "proc.frames.waiting": ["กำลังรอรูปภาพ…", "Waiting for photos…"],
  "proc.frames.taking": [
    "เก็บหนึ่งภาพจากแต่ละช่วงของวิดีโอ ครบแล้วจะหาจุดเด่นในภาพและวางกล้องต่อ",
    "One photo is kept of each moment of the video. Once all are there, the cameras are placed.",
  ],
  "proc.frames.newest": ["ภาพล่าสุดที่ดึงได้", "Newest photo"],
  "proc.frames.count": ["{0} ภาพ · ถอด feature แล้ว {1}", "{0} images · {1} with features"],
  "proc.frames.stamped": ["ถอด feature แล้ว", "Features extracted"],
  "proc.frames.points": ["{0} จุด", "{0} points"],
  "proc.frames.points_kept": ["{0} จุด (ใช้ {1})", "{0} points ({1} kept)"],
  "proc.frames.not_yet": ["ยังไม่ถอด", "not yet"],
  "proc.frames.size": ["ขนาดภาพ", "Image"],
  "proc.frames.features": ["Feature", "Features"],
  "proc.frames.left_out": ["ไม่นำมาใช้", "Left out"],
  "proc.frames.left_out_objects": ["คน รถ หรือสัตว์ {0}%", "{0}% people, vehicles or animals"],
  "proc.frames.left_out_sky": ["ท้องฟ้า {0}%", "{0}% sky"],
  "proc.frames.left_out_none": ["ไม่พบ ใช้ทั้งภาพ", "nothing found, whole photo used"],
  "proc.frames.pairs": ["คู่ที่จับแล้ว", "Pairs"],
  "proc.frames.pairs_n": ["{0} คู่ (ผ่านเรขาคณิต {1})", "{0} ({1} pass geometry)"],
  "proc.frames.camera": ["กล้อง", "Camera"],
  "proc.frames.placed": ["วางแล้ว", "placed"],
  "proc.frames.not_placed": ["ยังไม่วาง", "not placed"],
  "proc.frames.follow": ["ติดตามล่าสุด", "Follow newest"],

  // Pairs view
  "proc.pairs.waiting": ["กำลังรอการจับคู่ภาพ…", "Waiting for image matching…"],
  "proc.pairs.count": ["{0} คู่ · ผ่านเรขาคณิต {1}", "{0} pairs · {1} pass geometry"],
  "proc.pairs.inliers": ["จุดที่ผ่าน / จับได้", "Inliers / matches"],
  "proc.pairs.geometry": ["เรขาคณิต", "Geometry"],
  "proc.pairs.valid": ["ผ่าน (ใช้วางกล้องได้)", "valid (places cameras)"],
  "proc.pairs.weak": ["อ่อน", "weak"],
  "proc.pairs.pass": ["รอบ", "Pass"],
  "proc.pairs.lines": ["เส้นจุดที่แสดง", "Lines shown"],
  "proc.pairs.lines_n": ["{0} เส้น (ตัวอย่างจากจุดที่ผ่าน)", "{0} (sampled from inliers)"],
  "proc.pairs.no_sample": ["ไม่มี (เก็บตัวอย่างบางคู่)", "none (not sampled)"],
  "proc.pairs.follow": ["ติดตามล่าสุด", "Follow newest"],

  // Live 3D overlays
  "proc.live.waiting": [
    "กล้องและจุด 3 มิติจะค่อยๆ ปรากฏที่นี่ระหว่างจัดตำแหน่งกล้อง",
    "Cameras and 3D points appear here as they are placed",
  ],
  "proc.live.cameras": ["กล้อง {0} ตัว · จุด {1}", "{0} cameras · {1} points"],
  "proc.live.splats": ["โมเดลสด รอบที่ {0} · {1} splats", "Live model at step {0} · {1} splats"],
  "proc.live.splats_only": ["โมเดลสด · {0} splats", "Live model · {0} splats"],

  // Training quality strip (P50–P90, Solid, Needle, Grid)
  "proc.qual.solid": ["แน่น", "Solid"],
  "proc.qual.needle": ["เข็ม", "Needle"],
  "proc.qual.grid": ["ตาราง", "Grid"],
  "proc.qual.sharp": ["คมแน่น", "Crisp"],
  "proc.qual.refining": ["เก็บละเอียด", "Refining"],
  "proc.qual.hazy": ["ฟุ้ง/โปร่ง", "Hazy"],
  "proc.qual.needles": ["เข็มสูง", "Needles"],
  "proc.qual.tip.title": ["วิเคราะห์ความแน่นและขนาด Splat (P50–P90)", "Splat scale & compactness (P50–P90)"],
  "proc.qual.tip.p50": ["ขนาดกลาง (Scale P50)", "Median scale (P50)"],
  "proc.qual.tip.p90": ["ขนาดใหญ่ (Scale P90)", "Large tail (P90)"],
  "proc.qual.tip.p99": ["ปลายหางใหญ่สุด (P99)", "Extreme tail (P99)"],
  "proc.qual.tip.solid": ["ความแน่นผิว (Opacity ≥ 0.8)", "Surface solidity (α ≥ 0.8)"],
  "proc.qual.tip.opac50": ["ความทึบกลาง (Opacity P50)", "Median opacity (P50)"],
  "proc.qual.tip.needle": ["สัดส่วนเส้นเข็ม (> 5×)", "Needle ratio (> 5×)"],
  "proc.qual.tip.grid_solved": ["ช่อง 16×16 ที่คมแล้ว", "16×16 grid solved"],
  "proc.qual.tip.grid_stagnant": ["ช่องตัน/ใบไม้ไหว", "Stagnant cells"],
  "proc.qual.tip.grid_err": ["Error กลาง / ขอบภาพ", "Center / edge err"],
  "proc.qual.tip.guide": [
    "แนวโน้มดี: P50/P90 ลดลง (↓) · แน่น ≥ 80% · เข็ม < 6%",
    "Healthy trend: P50/P90 shrinking (↓) · Solid ≥ 80% · Needles < 6%",
  ],

  // Training charts
  "proc.chart.step": ["รอบการเทรน", "Training step"],
  "proc.chart.psnr": ["ความคมเทียบภาพจริง (PSNR dB)", "Match to photos (PSNR dB)"],
  "proc.chart.splats": ["จำนวน splat (เต็มสเกล {0} ล้าน)", "Splats (full scale {0} M)"],
  "proc.chart.splats_k": ["จำนวน splat (เต็มสเกล {0})", "Splats (full scale {0})"],
  "proc.chart.saturated": ["อิ่มตัว", "Saturated"],
  "proc.chart.waiting": ["รอข้อมูลการเทรน…", "Waiting for training metrics…"],
  "proc.refine.title": ["การปรับ splat แบบสด", "Live splat refinement"],
  "proc.refine.last": [
    "รอบ {0}: แตกเพิ่ม +{1} · ตัดทิ้ง −{2} · รวม {3}",
    "Step {0}: +{1} split · −{2} pruned · {3} total",
  ],
  "proc.refine.added": ["แตกเพิ่ม (พัน)", "Added (k)"],
  "proc.refine.pruned": ["ตัดทิ้ง (พัน)", "Pruned (k)"],
  "proc.refine.axis": ["พัน splat", "thousand splats"],
  "proc.refine.waiting": ["รอการปรับ splat รอบแรก…", "Waiting for first refinement…"],

  // Log side panel
  "proc.log.title": ["ความคืบหน้าและบันทึก", "Progress & log"],
  "proc.log.steps": ["ขั้นตอน", "Steps"],
  "proc.log.empty": ["ยังไม่มีข้อความบันทึก", "No messages yet"],
  "proc.log.waiting": ["รอคิว", "Waiting"],
} as const satisfies Strings;
