import { processStrings } from "./strings/process";
import { projectsStrings } from "./strings/projects";
import { reportStrings } from "./strings/report";
import { resourcesStrings } from "./strings/resources";
import type { Strings } from "./strings/types";
import { viewerStrings } from "./strings/viewer";

export type Lang = "th" | "en";

/** UI texts in Thai and English, in the words of the PO3DGS desktop app. */
const STRINGS = {
  ...processStrings,
  ...projectsStrings,
  ...reportStrings,
  ...resourcesStrings,
  ...viewerStrings,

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
  "rail.report": ["รายงาน", "Report"],
  "rail.report.sub": ["สรุปงานและภาพ", "Summary and views"],
  "rail.projects": ["จัดการโปรเจกต์", "Projects"],
  "rail.projects.sub": ["เปิด / เทรนต่อ / ลบ", "Open / manage / delete"],
  "rail.welcome": ["เกี่ยวกับแอป", "About"],
  "rail.welcome.sub": ["ใช้ฟรี / สัญญาอนุญาต", "Free to use / licences"],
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

  // Welcome page
  "welcome.eyebrow": ["ฟรีและเปิดซอร์ส", "Free and open source"],
  "welcome.title": ["เปลี่ยนรูปหรือวิดีโอเป็นโมเดล 3 มิติ", "Turn photos or a video into a 3D model"],
  "welcome.subtitle": [
    "PO3DGS Web หาว่าแต่ละภาพถ่ายจากตรงไหน แล้วเทรนโมเดล 3D Gaussian Splatting ให้ ทุกอย่างทำในเบราว์เซอร์นี้ด้วยการ์ดจอของคุณเอง",
    "PO3DGS Web works out where each photo was taken, then trains a 3D Gaussian Splatting model. It all happens in this browser, on your own graphics card.",
  ],
  "welcome.start": ["เลือกรูปหรือวิดีโอ", "Choose photos or a video"],
  "welcome.demo": ["ลองฉากตัวอย่าง", "Try the demo scene"],
  "welcome.step.add": ["ใส่รูปหรือวิดีโอ", "Add photos or a video"],
  "welcome.step.add.text": [
    "เดินช้าๆ รอบพื้นที่ ให้ภาพซ้อนทับกันเยอะๆ",
    "Walk slowly around the place, so that the pictures overlap.",
  ],
  "welcome.step.place": ["วางตำแหน่งกล้อง", "Place the cameras"],
  "welcome.step.place.text": [
    "จับคู่จุดเดียวกันระหว่างภาพ เพื่อหาว่าแต่ละภาพถ่ายจากตรงไหน",
    "The same points found in several photos show where each one was taken.",
  ],
  "welcome.step.train": ["เทรนโมเดล", "Train the model"],
  "welcome.step.train.text": [
    "ดูโมเดลคมขึ้นเรื่อยๆ เทียบกับภาพจริง แล้วดาวน์โหลดเป็นไฟล์ .ply",
    "Watch it get sharper, compare it with your photos and download a .ply file.",
  ],
  "welcome.needs": [
    "ไฟล์ของคุณอยู่ในเครื่องนี้ ไม่มีการอัปโหลด ใช้ได้กับ Chrome และ Edge บนคอมพิวเตอร์ที่มี WebGPU ครั้งแรกจะดาวน์โหลดโมเดลจับคู่ภาพประมาณ {0} MB",
    "Your files stay on this computer; nothing is uploaded. Works in Chrome and Edge on computers with WebGPU. The first run downloads about {0} MB of matching models.",
  ],

  "license.title": ["ใช้ฟรี รวมถึงงานเชิงพาณิชย์", "Free to use, also for commercial work"],
  "license.text": [
    "PO3DGS Web เป็นโอเพนซอร์สภายใต้สัญญาอนุญาต MIT และ Apache 2.0 ไม่มีค่าใช้จ่าย ไม่ต้องสมัครสมาชิก ไม่มีลายน้ำ",
    "PO3DGS Web is open source under the MIT and Apache 2.0 licences. There is no fee, no account and no watermark.",
  ],
  "license.can.use": ["ใช้งานส่วนตัวหรือในองค์กร", "Use it at home or at work"],
  "license.can.sell": ["รับงานและขายผลงานที่ทำจากแอปนี้", "Sell the work you make with it"],
  "license.can.change": ["แก้ไขโค้ดและต่อยอด", "Change the code and build on it"],
  "license.can.share": ["แจกจ่ายต่อ หรือใส่ในผลิตภัณฑ์ของคุณ", "Share it or put it in your product"],
  "license.yours": [
    "รูปของคุณและโมเดลที่สร้างได้เป็นของคุณ เราไม่อ้างสิทธิ์ใดๆ",
    "Your photos and the models you make are yours. We claim no rights to them.",
  ],
  "license.keep": [
    "ถ้านำโค้ดไปแจกจ่ายต่อ ให้คงข้อความสัญญาอนุญาตไว้ด้วย ซอฟต์แวร์นี้ให้ใช้ตามสภาพ ไม่มีการรับประกัน",
    "If you pass the code on, keep its licence notices with it. The software comes as it is, without a warranty.",
  ],
  "license.source": ["ซอร์สโค้ดบน GitHub ↗", "Source code on GitHub ↗"],
  "license.details": ["ไฟล์ไหนใช้สัญญาอนุญาตใด ↗", "Which file has which licence ↗"],

  "parts.title": ["ข้างในมีอะไรของใครบ้าง", "What is inside, and who made it"],
  "parts.text": [
    "ส่วนเหล่านี้เป็นผลงานของผู้อื่น แต่ละส่วนใช้สัญญาอนุญาตของตัวเอง และทุกฉบับอนุญาตให้ใช้ฟรี รวมถึงเชิงพาณิชย์",
    "Others made these parts. Each keeps its own licence, and every one of those licences allows free use, also commercially.",
  ],
  "parts.name": ["ส่วน", "Part"],
  "parts.does": ["ทำหน้าที่", "What it does here"],
  "parts.license": ["สัญญาอนุญาต", "Licence"],
  "welcome.part.loma": ["โมเดล AI ที่หาและจับคู่จุดระหว่างภาพ", "AI models that find and match points between photos"],
  "welcome.part.lightglue": ["โครงสร้างที่ตัวจับคู่ของ LoMa ต่อยอดมา", "The design that LoMa's matcher builds on"],
  "welcome.part.brush": ["ส่วนเรนเดอร์และเทรน splat ที่เรานำมาดัดแปลง", "Rendering and training code for splats, which we adapted"],
  "welcome.part.burn": ["คำนวณบนการ์ดจอผ่าน WebGPU", "Computing on the graphics card through WebGPU"],
  "welcome.part.onnx": ["รันโมเดล AI ในเบราว์เซอร์", "Runs the AI models in the browser"],
  "welcome.part.twist": ["คำนวณตำแหน่งกล้องจากจุดสามจุด", "Works out a camera's position from three points"],
  "welcome.part.next": ["หน้าจอของแอป", "The app's pages"],
  "welcome.part.font": ["ฟอนต์ไทยและอังกฤษ", "The Thai and Latin font"],
  "parts.loma.title": ["เรื่องที่ควรรู้เกี่ยวกับโมเดล LoMa", "Worth knowing about the LoMa models"],
  "parts.loma.text": [
    "ผู้พัฒนาเผยแพร่ LoMa ภายใต้ MIT และมีรุ่นแยกต่างหากที่เทรนด้วยชุดข้อมูลที่อนุญาตเชิงพาณิชย์เท่านั้น รุ่นเล็ก B128 ที่ใช้ในแอปนี้ไม่ใช่รุ่นนั้น ถ้างานของคุณต้องการหลักประกันเรื่องข้อมูลที่ใช้เทรน ควรสอบถามผู้พัฒนาก่อน",
    "Its authors publish LoMa under MIT. They also offer separate versions trained only on commercially licensed datasets, and the small B128 version used here is not one of those. If your work needs a guarantee about the training data, ask the authors first.",
  ],
  "parts.summary": [
    "หน้านี้เป็นบทสรุป ให้ถือข้อความในสัญญาอนุญาตแต่ละฉบับเป็นหลัก ไฟล์ด้านล่างรวมข้อความเต็มของทุกส่วน รวมถึงไลบรารีเล็กๆ ที่ไม่ได้อยู่ในตาราง และที่อยู่ของซอร์สโค้ด",
    "This page is a summary; the licence texts are what counts. The file below has the full text for every part, including the small libraries not listed here, and where to find their source code.",
  ],
  "parts.all": ["เปิดข้อความสัญญาอนุญาตทั้งหมด ↗", "Open all licence texts ↗"],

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
  "quality.dim_frames": ["ภาพเทรน {0}px · ไม่เกิน {1} ภาพจากวิดีโอ", "Train {0}px · up to {1} video photos"],
  "settings.train_card": ["พารามิเตอร์การเทรนและวิดีโอ", "Training & video parameters"],
  "settings.total_steps": ["จำนวนรอบการเทรน", "Training steps"],
  "settings.max_splats": ["จำนวน splat สูงสุด", "Max splats"],
  "settings.train_dim": ["ขนาดภาพที่ใช้เทรน (px)", "Training image size (px)"],
  "settings.video_fps": ["ภาพต่อวินาทีจากวิดีโอ", "Photos per second of video"],
  "settings.video_frames": ["จำนวนภาพสูงสุดจากวิดีโอ", "Most photos from a video"],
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
  "process.low_coverage": [
    "หาตำแหน่งกล้องไม่ได้ {0} จาก {1} ภาพ โมเดลจะมีเฉพาะส่วนที่วางกล้องได้ ลองถ่ายให้ภาพซ้อนทับกันมากขึ้นและเดินช้าลง",
    "{0} of {1} photos found no place, so the model only covers the rest. Photos that overlap more, taken while moving slowly, work better.",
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
} as const satisfies Strings;

export type I18nKey = keyof typeof STRINGS;

/** The text of `key`, with `{0}`, `{1}`, ... replaced by `args`. */
export function translate(lang: Lang, key: I18nKey, ...args: Array<string | number>): string {
  const text: string = STRINGS[key][lang === "th" ? 0 : 1];
  return text.replace(/\{(\d+)\}/g, (_, i) => String(args[Number(i)]));
}
