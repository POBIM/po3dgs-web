export type Lang = "th" | "en";

type Entry = readonly [th: string, en: string];

/**
 * Thai (default) and English UI strings, aligned with PO3DGS desktop `src/i18n.rs`.
 * Positional placeholders `{0}`, `{1}`, ... are replaced by `tf()`.
 */
const STRINGS = {
  // Brand & Topbar
  "app.title": ["ProBIM Splat", "ProBIM Splat"],
  "app.subtitle": ["PO3DGS Web · WebGPU", "PO3DGS Web · WebGPU"],
  "theme.system": ["ธีม: ตามระบบ", "Theme: system"],
  "theme.light": ["ธีม: สว่าง", "Theme: light"],
  "theme.dark": ["ธีม: มืด", "Theme: dark"],
  "theme.choice.system": ["ตามระบบ", "System"],
  "theme.choice.light": ["สว่าง", "Light"],
  "theme.choice.dark": ["มืด", "Dark"],
  "lang.toggle": ["English", "ภาษาไทย"],
  "gpu.initializing": ["WebGPU: กำลังเริ่มต้น…", "WebGPU: Initializing…"],
  "gpu.unavailable": ["ไม่รองรับ WebGPU", "WebGPU unavailable"],
  "gpu.smoke": ["ทดสอบ GPU", "Smoke Test"],
  "gpu.smoke.running": ["กำลังทดสอบ…", "Testing…"],

  // Rail
  "rail.import": ["นำเข้า", "Import"],
  "rail.import.sub": ["รูปภาพ / วิดีโอ / COLMAP", "Photos / video / COLMAP"],
  "rail.settings": ["ตั้งค่า", "Settings"],
  "rail.settings.sub": ["เลือกคุณภาพ", "Choose quality"],
  "rail.process": ["ประมวลผล", "Processing"],
  "rail.process.sub": ["สร้างโมเดล 3 มิติ", "Build the 3D model"],
  "rail.result": ["ผลลัพธ์", "Result"],
  "rail.result.sub": ["ดู / บันทึก", "View / save"],
  "rail.history": ["ประวัติเซสชัน", "History"],
  "rail.history.sub": ["แคช OPFS / กู้คืน", "OPFS cache / restore"],
  "rail.local_note": [
    "ทำงานในเบราว์เซอร์ล้วนด้วย WebGPU + WASM ข้อมูลไม่ออกไปไหน",
    "Runs locally in your browser via WebGPU + WASM; nothing is uploaded",
  ],
  "rail.log_toggle": ["บันทึก", "Log"],

  // Common
  "common.next": ["ถัดไป →", "Next →"],
  "common.back": ["← ย้อนกลับ", "← Back"],
  "common.clear": ["ล้าง", "Clear"],
  "common.cancel": ["ยกเลิก", "Cancel"],
  "common.close": ["ปิด", "Close"],
  "common.refresh": ["รีเฟรช", "Refresh"],
  "unit.steps": ["รอบ", "steps"],

  // Import page
  "import.eyebrow": ["ขั้นที่ 1", "Step 1"],
  "import.title": ["เริ่มจากวิดีโอหรือชุดรูป", "Start from a video or photos"],
  "import.subtitle": [
    "ถ่ายวิดีโอเดินรอบพื้นที่ หรือเตรียมรูปหลายมุม แล้วลากวางที่นี่ได้เลย",
    "Walk around the space on video, or take photos from many angles, and drop them here",
  ],
  "drop.headline": [
    "ลากวิดีโอหรือชุดรูปภาพมาวางที่นี่",
    "Drop a video or photo set here",
  ],
  "drop.formats": [
    "รองรับวิดีโอ .mp4 .mov .webm · รูปภาพ .jpg .png .webp (5–40 ภาพ) · หรือโฟลเดอร์ COLMAP",
    "Supports .mp4 .mov .webm video · .jpg .png .webp photos (5–40 images) · or a COLMAP folder",
  ],
  "drop.pick_photos": ["เลือกชุดรูปภาพ…", "Upload Photos…"],
  "drop.pick_video": ["เลือกวิดีโอ…", "Upload Video…"],
  "drop.pick_colmap": ["นำเข้าโฟลเดอร์ COLMAP…", "Load COLMAP…"],
  "drop.synthetic": ["ฉากตัวอย่าง (Synthetic Demo)", "Synthetic Demo"],
  "drop.history": ["เซสชันที่แคชไว้…", "Cached sessions…"],
  "import.staged.photos": ["ชุดรูปภาพ", "Photo set"],
  "import.staged.video": ["วิดีโอ", "Video"],
  "import.staged.colmap": ["ชุดข้อมูลที่จัดกล้องแล้ว (COLMAP)", "Registered dataset (COLMAP)"],
  "import.staged.count": ["{0} ไฟล์ · {1}", "{0} files · {1}"],
  "import.staged.video_meta": ["วิดีโอ · {0}", "Video · {0}"],
  "import.staged.hint_photos": [
    "จัดตำแหน่งกล้องด้วย SfM Web Worker แล้วเริ่มเทรน 3DGS สดบน WebGPU",
    "Runs SfM in a non-blocking Web Worker, caches to OPFS, and trains 3DGS live on WebGPU",
  ],
  "import.staged.hint_video": [
    "คัดเฟรมคมชัดจากวิดีโอ แล้วจัดตำแหน่งกล้องด้วย SfM Worker และเทรน 3DGS บน WebGPU",
    "Extracts sharp frames from video, runs SfM in a Web Worker, and trains 3DGS on WebGPU",
  ],
  "import.staged.hint_colmap": [
    "ใช้ภาพและตำแหน่งกล้อง COLMAP ที่จัดไว้แล้ว เพื่อโหลดเข้าเทรนเนอร์ WebGPU ทันที",
    "Uses the pre-registered COLMAP cameras and images to start WebGPU training immediately",
  ],
  "import.configure": ["ตั้งค่าก่อน →", "Configure →"],
  "import.build_now": ["เริ่มสร้างโมเดล", "Build the model"],
  "import.opfs_ready": [
    "มีเซสชัน SfM ที่แคชไว้ในเบราว์เซอร์: {0} ({1} กล้อง · {2} จุด)",
    "Cached SfM session available: {0} ({1} cams · {2} pts)",
  ],
  "import.opfs_restore": ["กู้คืนเลย", "Restore"],
  "import.opfs_manage": ["จัดการในประวัติ", "Manage"],
  "import.drop_error": [
    "กรุณาวางไฟล์วิดีโอ (.mp4/.mov/.webm) หรือรูปภาพอย่างน้อย 2 รูป (.jpg/.png/.webp)",
    "Please drop a video (.mp4/.mov/.webm) or at least 2 photos (.jpg/.png/.webp)",
  ],

  // Settings page
  "settings.eyebrow": ["ขั้นที่ 2", "Step 2"],
  "settings.title": ["เลือกระดับคุณภาพ", "Choose a quality level"],
  "settings.subtitle": [
    "ยิ่งละเอียดยิ่งสวยแต่ใช้เวลานานขึ้น — เริ่มจาก “สมดุล” ได้เลยถ้าไม่แน่ใจ",
    "More detail looks better but takes longer — start with “Balanced” if unsure",
  ],
  "quality.lite": ["เบา (Lite)", "Lite"],
  "quality.lite.hint": [
    "เหมาะกับ GPU ในตัวหรือมือถือ เทรนไวและประหยัดหน่วยความจำ",
    "Low-VRAM / integrated GPUs (fast & safe)",
  ],
  "quality.balanced": ["สมดุล (Balanced)", "Balanced"],
  "quality.balanced.hint": [
    "คุณภาพดีในเวลาเหมาะสม สำหรับโน้ตบุ๊กและ Apple Silicon",
    "Laptops & Apple Silicon (good detail / speed)",
  ],
  "quality.high": ["ละเอียด (High)", "High"],
  "quality.high.hint": [
    "คุณภาพสูงสุด สำหรับการ์ดจอแยกที่รองรับบัฟเฟอร์ ≥ 1 GiB",
    "Discrete GPUs with ≥ 1 GiB WebGPU buffer limits",
  ],
  "quality.recommended": ["แนะนำ", "Recommended"],
  "quality.steps": ["{0} รอบการเทรน", "{0} training steps"],
  "quality.splats_cap": ["สูงสุด {0} splats", "Up to {0} splats"],
  "quality.dim_frames": ["ภาพเทรน {0}px · วิดีโอ {1} เฟรม", "Train {0}px · {1} video frames"],
  "settings.train_card": ["พารามิเตอร์การเทรนและวิดีโอ", "Training & video parameters"],
  "settings.total_steps": ["จำนวนรอบการเทรน", "Training steps"],
  "settings.max_splats": ["จำนวน splat สูงสุด", "Max splats"],
  "settings.train_dim": ["ขนาดภาพที่ใช้เทรน (px)", "Training image size (px)"],
  "settings.video_frames": ["จำนวนเฟรมจากวิดีโอ", "Video frames"],
  "settings.reset_profile": ["คืนค่าเริ่มต้นของโปรไฟล์นี้", "Reset profile defaults"],
  "settings.appearance": ["รูปแบบการแสดงผลและภาษา", "Appearance & language"],
  "settings.theme_label": ["ธีมสี", "Theme"],
  "settings.lang_label": ["ภาษา", "Language"],
  "settings.gpu_card": ["สถานะ WebGPU และการทดสอบ", "WebGPU status & diagnostics"],
  "settings.gpu_adapter": ["การ์ดจอ", "Adapter"],
  "settings.gpu_backend": ["แบ็กเอนด์", "Backend"],
  "settings.gpu_buffer": ["บัฟเฟอร์สูงสุด", "Max buffer"],
  "settings.gpu_profile": ["โปรไฟล์ที่แนะนำ", "Recommended profile"],
  "settings.no_input_note": [
    "ยังไม่ได้เลือกไฟล์ต้นฉบับ — กลับไปขั้นที่ 1 เพื่อเลือกวิดีโอ รูปภาพ หรือฉากตัวอย่าง",
    "No input selected yet — go back to Step 1 to pick photos, video, or demo",
  ],
  "settings.start": ["เริ่มสร้างโมเดล", "Build the model"],
  "settings.go_import": ["ไปที่หน้านำเข้า →", "Go to Import →"],

  // Process page
  "process.eyebrow": ["ขั้นที่ 3", "Step 3"],
  "process.title": ["กำลังสร้างโมเดล 3 มิติ", "Building the 3D model"],
  "process.idle": ["ยังไม่มีงานที่กำลังทำ", "No job is running"],
  "process.idle.hint": [
    "เลือกชุดรูปภาพ วิดีโอ โฟลเดอร์ COLMAP หรือฉากตัวอย่างจากหน้านำเข้า เพื่อเริ่มสร้างโมเดล 3DGS บน WebGPU",
    "Choose photos, a video, a COLMAP folder, or the synthetic demo from Import to begin WebGPU 3DGS training",
  ],
  "process.to_import": ["เริ่มงานใหม่", "Start a job"],
  "process.start_train": ["เริ่มเทรน", "Start Training"],
  "process.pause": ["พัก", "Pause"],
  "process.resume": ["เทรนต่อ", "Resume Training"],
  "process.step_once": ["ทีละ 1 รอบ", "Step ×1"],
  "process.cancel": ["ยกเลิก", "Cancel"],
  "process.open_result": ["ดูผลลัพธ์ →", "Open result →"],
  "process.details_short": ["บันทึก", "Log"],
  "state.running": ["กำลังทำงาน", "Running"],
  "state.sfm": ["จัดตำแหน่งกล้อง", "Placing cameras"],
  "state.ready": ["พร้อมเทรน", "Ready to train"],
  "state.training": ["กำลังเทรน", "Training"],
  "state.complete": ["เสร็จสมบูรณ์", "Complete"],
  "state.paused": ["พักไว้", "Paused"],
  "state.cancelled": ["ยกเลิกแล้ว", "Cancelled"],
  "state.failed": ["ไม่สำเร็จ", "Failed"],
  "stage.prepare": ["เตรียมรูปภาพ", "Prepare images"],
  "stage.cameras": ["จัดตำแหน่งกล้อง (SfM)", "Place cameras (SfM)"],
  "stage.training": ["เทรน Splat (WebGPU)", "Train splats (WebGPU)"],
  "stat.step": ["รอบการเทรน", "Training step"],
  "stat.loss": ["ค่า Loss", "Loss"],
  "stat.splats": ["Splat", "Splats"],
  "stat.speed": ["ความเร็ว / รอบ", "Step speed"],
  "process.sfm_running": ["กำลังรัน SfM Web Worker…", "Running SfM Web Worker…"],
  "process.sfm_summary": [
    "จัดกล้องสำเร็จ: {0}/{1} กล้อง · {2} จุด · RMSE {3} px ({4} วิ)",
    "SfM OK: {0}/{1} cams · {2} pts · RMSE {3} px ({4}s)",
  ],
  "process.export_colmap": ["ส่งออก COLMAP .bin", "Export COLMAP .bin"],
  "process.loss_chart": ["กราฟค่า Loss ระหว่างเทรน", "Training loss"],
  "process.loss_empty": [
    "เริ่มเทรนเพื่อดูกราฟค่า Loss แบบเรียลไทม์",
    "Start training to plot the live loss curve",
  ],
  "process.preview_title": ["พรีวิวสด (WebGPU)", "Live WebGPU preview"],

  // Viewer & Compare toolbar
  "viewer.mode.compare": ["เทียบภาพจริง", "Compare"],
  "viewer.mode.orbit": ["หมุนอิสระ", "Free Orbit"],
  "viewer.layout.wipe": ["ลากเทียบ", "Wipe"],
  "viewer.layout.split": ["คู่ขนาน", "Side-by-side"],
  "viewer.view_n": ["ภาพที่ {0} / {1}", "View {0} / {1}"],
  "viewer.prev_cam": ["กล้องก่อนหน้า (←)", "Previous camera (←)"],
  "viewer.next_cam": ["กล้องถัดไป (→)", "Next camera (→)"],
  "viewer.reset": ["รีเซ็ต", "Reset"],
  "viewer.iso": ["เฉียง", "Iso"],
  "viewer.front": ["หน้า", "Front"],
  "viewer.top": ["บน", "Top"],
  "viewer.side": ["ข้าง", "Side"],
  "viewer.rotate": ["หมุนอัตโนมัติ", "Auto-rotate"],
  "viewer.backdrop": ["ฉากหลัง", "Backdrop"],
  "bg.studio": ["สตูดิโอ", "Studio"],
  "bg.daylight": ["กลางวัน", "Daylight"],
  "bg.paper": ["ขาว", "White"],
  "compare.photo": ["ภาพจริง", "Photo"],
  "compare.model": ["โมเดล", "Model"],
  "compare.gt_caption": ["ภาพจริง (ต้นฉบับ)", "Ground Truth (Input Photo / Frame)"],
  "compare.render_caption": ["โมเดล WebGPU Splat", "WebGPU Rendered Splats"],
  "compare.hint": [
    "ลากเส้นแบ่งเพื่อเทียบภาพจริงกับโมเดล · ←/→ เปลี่ยนกล้อง",
    "Drag divider to compare photo and model · ←/→ switch view",
  ],
  "orbit.hint": [
    "ลากซ้ายเพื่อหมุน · ล้อเมาส์เพื่อซูม (เรนเดอร์สดด้วย WebGPU)",
    "Drag to orbit · Scroll to zoom (live WebGPU render)",
  ],
  "viewer.empty": [
    "ยังไม่มีโมเดล — นำเข้าภาพหรือวิดีโอเพื่อเริ่มสร้าง",
    "No model loaded — import photos or a video to start",
  ],

  // Result page
  "result.eyebrow": ["ขั้นที่ 4", "Step 4"],
  "result.title": ["ผลลัพธ์ 3 มิติ", "3D result"],
  "result.model": ["ข้อมูลโมเดล", "Model"],
  "result.scene": ["ฉาก", "Scene"],
  "result.views": ["มุมมอง", "Views"],
  "result.splats": ["Splat", "Splats"],
  "result.steps": ["เทรนแล้ว", "Trained"],
  "result.state": ["สถานะ", "State"],
  "result.cameras": ["กล้อง SfM", "SfM cameras"],
  "result.points": ["จุด 3 มิติ", "3D points"],
  "result.rmse": ["ความคลาดเคลื่อน", "Reproj. RMSE"],
  "result.no_model": ["ยังไม่มีโมเดล", "No model yet"],
  "result.actions": ["ทำอะไรต่อ", "Next steps"],
  "result.export_ply": ["ดาวน์โหลด .ply", "Download .ply"],
  "result.export_colmap": ["ส่งออก COLMAP .bin", "Export COLMAP .bin"],
  "result.continue": ["เทรนต่อ", "Continue training"],
  "result.new_job": ["เริ่มงานใหม่", "New job"],
  "result.controls": ["การควบคุม", "Controls"],
  "help.orbit": ["ลากซ้าย: หมุนรอบโมเดล", "Left drag: orbit model"],
  "help.zoom": ["ล้อเมาส์: ซูมเข้า–ออก", "Wheel: zoom in / out"],
  "help.compare": ["โหมดเทียบภาพ: ลากเส้นแบ่งเทียบภาพจริงกับโมเดล", "Compare mode: drag divider for photo vs model"],
  "help.keys": ["← / → : เปลี่ยนมุมมองกล้อง", "← / → : step through camera views"],

  // History page (OPFS)
  "history.eyebrow": ["แคชเบราว์เซอร์", "Browser cache"],
  "history.title": ["เซสชันที่บันทึกไว้ (OPFS)", "Cached sessions (OPFS)"],
  "history.subtitle": [
    "กู้คืนผลจัดตำแหน่งกล้อง (SfM) ที่แคชไว้ในเบราว์เซอร์ เพื่อเริ่มเทรน WebGPU ได้ทันทีโดยไม่ต้องรัน SfM ใหม่",
    "Restore SfM reconstructions cached in browser OPFS to start WebGPU training immediately without re-running SfM",
  ],
  "history.kpi.sessions": ["เซสชันในแคช", "Cached sessions"],
  "history.kpi.cameras": ["กล้องที่วางได้", "Cameras placed"],
  "history.kpi.points": ["จุด 3 มิติ", "3D points"],
  "history.kpi.rmse": ["RMSE เฉลี่ย", "Mean RMSE"],
  "history.empty": ["ยังไม่มีเซสชันในแคช OPFS", "No cached OPFS session"],
  "history.empty.hint": [
    "เมื่อรันจัดตำแหน่งกล้อง (SfM) จากรูปภาพหรือวิดีโอ ระบบจะบันทึกไว้ใน OPFS ของเบราว์เซอร์โดยอัตโนมัติ",
    "After running SfM on photos or video, the reconstruction is cached automatically in browser OPFS",
  ],
  "history.badge.ready": ["พร้อมกู้คืน", "Ready"],
  "history.restore": ["กู้คืนและเปิดเทรน", "Restore & Train"],
  "history.restoring": ["กำลังกู้คืน…", "Restoring…"],
  "history.export_colmap": ["ส่งออก COLMAP .bin", "Export COLMAP .bin"],
  "history.clear": ["ล้างแคช", "Clear cache"],
  "history.meta_line": [
    "บันทึกเมื่อ {0} · {1}/{2} กล้อง · {3} จุด · คู่ภาพ {4} · ใช้เวลา {5} วิ",
    "Saved {0} · {1}/{2} cams · {3} pts · {4} verified pairs · {5}s",
  ],

  // Log drawer
  "log.title": ["บันทึกการทำงาน (Log)", "Activity Log"],
  "log.empty": ["ยังไม่มีบันทึกการทำงาน", "No log entries yet"],

  // Toasts
  "toast.smoke_ok": ["ทดสอบ WebGPU ผ่านใน {0} ms", "WebGPU smoke test passed in {0} ms"],
  "toast.smoke_fail": ["ทดสอบ WebGPU ไม่สำเร็จ", "WebGPU smoke test failed"],
  "toast.sfm_cancelled": ["ยกเลิกงาน SfM แล้ว", "Cancelled active SfM job"],
  "toast.train_done": ["เทรนครบ {0} รอบแล้ว ({1} splats)", "Finished {0} steps ({1} splats)"],
  "toast.ply_exported": ["ดาวน์โหลด {0} แล้ว ({1} KiB)", "Downloaded {0} ({1} KiB)"],
  "toast.colmap_exported": [
    "ส่งออก cameras.bin, images.bin และ points3D.bin แล้ว",
    "Exported cameras.bin, images.bin, and points3D.bin",
  ],
  "toast.opfs_restored": ["กู้คืนเซสชัน {0} จากแคช OPFS แล้ว", "Restored {0} from OPFS cache"],
  "toast.opfs_cleared": ["ล้างแคช OPFS เรียบร้อยแล้ว", "Cleared OPFS session cache"],
  "toast.profile_switched": ["เปลี่ยนโปรไฟล์เป็น {0}", "Switched profile to {0}"],
} as const satisfies Record<string, Entry>;

export type I18nKey = keyof typeof STRINGS;

let currentLang: Lang = "th";

export function getLang(): Lang {
  return currentLang;
}

export function setLang(lang: Lang): void {
  currentLang = lang;
  document.documentElement.lang = lang;
}

export function t(key: I18nKey, lang: Lang = currentLang): string {
  const entry = STRINGS[key];
  return lang === "th" ? entry[0] : entry[1];
}

export function tf(key: I18nKey, args: Array<string | number>, lang: Lang = currentLang): string {
  let out = t(key, lang);
  for (let i = 0; i < args.length; i++) {
    out = out.replaceAll(`{${i}}`, String(args[i]));
  }
  return out;
}

/**
 * Updates all DOM elements with `data-i18n="key"` (textContent) and `data-i18n-title="key"` (title).
 */
export function applyDomTranslations(root: ParentNode = document): void {
  root.querySelectorAll<HTMLElement>("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n as I18nKey | undefined;
    if (key && key in STRINGS) {
      el.textContent = t(key);
    }
  });
  root.querySelectorAll<HTMLElement>("[data-i18n-title]").forEach((el) => {
    const key = el.dataset.i18nTitle as I18nKey | undefined;
    if (key && key in STRINGS) {
      el.title = t(key);
    }
  });
}
