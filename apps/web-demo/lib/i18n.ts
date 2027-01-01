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
  "gpu_help.title": ["เลือกการ์ดจอที่เบราว์เซอร์ใช้ (ตอนนี้ {0})", "Choose the graphics card the browser uses (now {0})"],
  "gpu_help.title_slow": ["เบราว์เซอร์กำลังใช้ {0} ไม่ใช่การ์ดจอแยก", "The browser uses {0}, not a separate graphics card"],
  "gpu_help.title_none": ["เบราว์เซอร์ยังไม่ยอมใช้การ์ดจอของเครื่องนี้", "The browser does not use this computer's graphics card"],
  "gpu_help.why": [
    "ถ้าเครื่องนี้มีการ์ดจอแยก เช่น NVIDIA หรือ AMD ให้เปิดใช้ตามนี้ครั้งเดียว แล้วจะใช้การ์ดนั้นตลอด บน Windows เบราว์เซอร์ไม่อนุญาตให้หน้าเว็บเปลี่ยนให้เอง",
    "If this computer has a separate graphics card, such as NVIDIA or AMD, turn it on once like this and it stays on. On Windows, browsers do not let a page do it for you.",
  ],
  "gpu_help.copy_step": ["คัดลอกที่อยู่นี้ไปวางในแท็บใหม่ แล้วกด Enter:", "Copy this address into a new tab and press Enter:"],
  "gpu_help.enable_step": [
    "ที่ Force High Performance GPU เลือก Enabled",
    "Set Force High Performance GPU to Enabled",
  ],
  "gpu_help.relaunch_step": [
    "กด Relaunch ที่มุมล่าง เบราว์เซอร์จะเปิดใหม่ งานที่ทำค้างอยู่ในแท็บอื่นควรบันทึกก่อน",
    "Press Relaunch at the bottom. The browser starts again, so save what is open in other tabs first",
  ],
  "gpu_help.windows_or": [
    "หรือตั้งที่ Windows: การตั้งค่า › ระบบ › จอแสดงผล › กราฟิก เลือกเบราว์เซอร์นี้ ตั้งเป็นประสิทธิภาพสูง แล้วปิดเปิดเบราว์เซอร์ใหม่",
    "Or in Windows: Settings › System › Display › Graphics, choose this browser, set it to High performance and restart the browser.",
  ],
  "gpu_help.windows": [
    "ตั้งที่ Windows: การตั้งค่า › ระบบ › จอแสดงผล › กราฟิก เลือกเบราว์เซอร์นี้ ตั้งเป็นประสิทธิภาพสูง แล้วปิดเปิดเบราว์เซอร์ใหม่",
    "In Windows: Settings › System › Display › Graphics, choose this browser, set it to High performance and restart the browser.",
  ],
  "gpu_help.copy": ["คัดลอกที่อยู่", "Copy the address"],
  "gpu_help.copied": ["คัดลอกแล้ว เปิดแท็บใหม่ วาง แล้วกด Enter", "Copied. Open a new tab, paste it and press Enter"],
  "gpu_help.not_copied": ["คัดลอกไม่ได้ เลือกข้อความที่อยู่แล้วคัดลอกเอง", "Could not copy. Select the address and copy it yourself"],
  "gpu_help.open_windows": ["เปิดการตั้งค่า Windows", "Open Windows settings"],
  "gpu_help.hide": ["ไม่ต้องแสดงอีก", "Do not show again"],
  "gpu_help.open": ["ใช้การ์ดจอแยก…", "Use a separate graphics card…"],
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
  "common.back": ["← ย้อนกลับ", "← Back"],
  "common.clear": ["ล้าง", "Clear"],
  "common.cancel": ["ยกเลิก", "Cancel"],
  "common.close": ["ปิด", "Close"],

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
  "welcome.part.eomt": ["โมเดล AI ที่หาคน รถ สัตว์ และท้องฟ้าในภาพ", "The AI model that finds people, vehicles, animals and sky in photos"],
  "welcome.part.da3": ["โมเดล AI ที่เติมจุดบนพื้นผิวเรียบ", "The AI model that adds points on plain surfaces"],
  "welcome.part.dinov2": ["โมเดลพื้นฐานที่อยู่ใน LoMa, EoMT และ Depth Anything 3", "The base model inside LoMa, EoMT and Depth Anything 3"],
  "welcome.part.brush": ["ส่วนเรนเดอร์และเทรน splat ที่เรานำมาดัดแปลง", "Rendering and training code for splats, which we adapted"],
  "welcome.part.burn": ["คำนวณบนการ์ดจอผ่าน WebGPU", "Computing on the graphics card through WebGPU"],
  "welcome.part.onnx": ["รันโมเดล AI ในเบราว์เซอร์", "Runs the AI models in the browser"],
  "welcome.part.twist": ["คำนวณตำแหน่งกล้องจากจุดสามจุด", "Works out a camera's position from three points"],
  "welcome.part.next": ["หน้าจอของแอป", "The app's pages"],
  "welcome.part.font": ["ฟอนต์ไทยและอังกฤษ", "The Thai and Latin font"],
  "parts.loma.title": ["เรื่องที่ควรรู้เกี่ยวกับโมเดล LoMa", "Worth knowing about the LoMa models"],
  "parts.loma.text": [
    "แอปนี้ใช้ LoMa-B ชุดที่ผู้พัฒนาระบุว่าเทรนด้วยชุดข้อมูลที่อนุญาตเชิงพาณิชย์เท่านั้น และเผยแพร่ภายใต้ MIT ส่วนตัวหาจุด (DaD) เป็นไฟล์เดียวกับใน LoMa รุ่นอื่น และผู้พัฒนาไม่ได้บอกว่าคำยืนยันนี้รวมถึงตัวหาจุดด้วยหรือไม่ ถ้างานของคุณต้องการหลักประกันเรื่องข้อมูลที่ใช้เทรน ควรสอบถามผู้พัฒนาก่อน",
    "This app uses the LoMa-B weights that, according to their authors, were trained only on commercially licensed datasets. They are published under MIT. The part that finds the points (DaD) is the same file as in the other versions of LoMa, and the authors do not say whether their statement covers it. If your work needs a guarantee about the training data, ask the authors first.",
  ],
  "parts.eomt.title": ["เรื่องที่ควรรู้เกี่ยวกับโมเดล EoMT", "Worth knowing about the EoMT model"],
  "parts.eomt.text": [
    "ผู้พัฒนาเผยแพร่ EoMT ภายใต้ MIT โมเดลนี้เทรนด้วยชุดภาพสาธารณะ COCO ซึ่งภาพแต่ละภาพเป็นลิขสิทธิ์ของผู้ถ่าย ถ้างานของคุณต้องการหลักประกันเรื่องข้อมูลที่ใช้เทรน ควรสอบถามผู้พัฒนาก่อน",
    "Its authors publish EoMT under MIT. It was trained on COCO, a public set of photos that belong to the people who took them. If your work needs a guarantee about the training data, ask the authors first.",
  ],
  "parts.da3.title": ["เรื่องที่ควรรู้เกี่ยวกับโมเดล Depth Anything 3", "Worth knowing about the Depth Anything 3 model"],
  "parts.da3.text": [
    "แอปนี้ใช้รุ่น Base ซึ่งผู้พัฒนาเผยแพร่ภายใต้ Apache-2.0 ส่วนรุ่นที่ใหญ่กว่าบางรุ่นห้ามใช้เชิงพาณิชย์ จึงไม่ได้นำมาใช้ โมเดลนี้เทรนด้วยชุดข้อมูลวิจัยหลายชุด ถ้างานของคุณต้องการหลักประกันเรื่องข้อมูลที่ใช้เทรน ควรสอบถามผู้พัฒนาก่อน",
    "This app uses the Base version, which its authors publish under Apache-2.0. Some of the larger versions do not allow commercial use, so they are not used here. The model was trained on many research datasets. If your work needs a guarantee about the training data, ask the authors first.",
  ],
  "parts.summary": [
    "หน้านี้เป็นบทสรุป ให้ถือข้อความในสัญญาอนุญาตแต่ละฉบับเป็นหลัก ไฟล์ด้านล่างรวมข้อความเต็มของทุกส่วน รวมถึงไลบรารีเล็กๆ ที่ไม่ได้อยู่ในตาราง และที่อยู่ของซอร์สโค้ด",
    "This page is a summary; the licence texts are what counts. The file below has the full text for every part, including the small libraries not listed here, and where to find their source code.",
  ],
  "parts.all": ["เปิดข้อความสัญญาอนุญาตทั้งหมด ↗", "Open all licence texts ↗"],

  // Import page
  "import.latest": ["งานล่าสุด", "Latest project"],
  "import.open_latest": ["เปิดงานล่าสุด: {0}", "Open the latest: {0}"],
  "import.all_projects": ["โปรเจกต์ทั้งหมด", "All projects"],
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
    "รองรับวิดีโอ .mp4 .mov .webm · รูปภาพ .jpg .png .webp (5 ภาพขึ้นไป) · กล้อง 360° รวมไฟล์ดิบ .osv (DJI Osmo 360) และ .insv (Insta360) · หรือโฟลเดอร์ COLMAP",
    "Supports .mp4 .mov .webm video · .jpg .png .webp photos (5 or more) · 360° cameras, with raw .osv (DJI Osmo 360) and .insv (Insta360) · or a COLMAP folder",
  ],
  "drop.pick_photos": ["เลือกชุดรูปภาพ…", "Upload Photos…"],
  "drop.pick_video": ["เลือกวิดีโอ…", "Upload Video…"],
  "drop.pick_colmap": ["นำเข้าโฟลเดอร์ COLMAP…", "Load COLMAP…"],
  "drop.synthetic": ["ฉากตัวอย่าง (Synthetic Demo)", "Synthetic Demo"],
  "drop.history": ["โปรเจกต์ที่บันทึกไว้…", "Saved projects…"],
  "import.staged.photos": ["ชุดรูปภาพ", "Photo set"],
  "import.staged.video": ["วิดีโอ", "Video"],
  "import.staged.colmap": ["ชุดข้อมูลที่จัดกล้องแล้ว (COLMAP)", "Registered dataset (COLMAP)"],
  "import.staged.count": ["{0} ไฟล์ · {1}", "{0} files · {1}"],
  "import.staged.video_meta": ["วิดีโอ · {0}", "Video · {0}"],
  "import.staged.hint_photos": [
    "จัดตำแหน่งกล้องเบื้องหลัง เก็บโปรเจกต์ไว้ในเบราว์เซอร์นี้ แล้วเทรนสดบนการ์ดจอของคุณ",
    "Places the cameras in the background, keeps the project in this browser, and trains live on your graphics card",
  ],
  "import.staged.hint_video": [
    "ดึงภาพจากวิดีโอ แล้วจัดตำแหน่งกล้องด้วย SfM Worker และเทรน 3DGS บน WebGPU",
    "Takes frames from the video, runs SfM in a Web Worker, and trains 3DGS on WebGPU",
  ],
  "import.staged.hint_colmap": [
    "ใช้ภาพและตำแหน่งกล้อง COLMAP ที่จัดไว้แล้ว เพื่อโหลดเข้าเทรนเนอร์ WebGPU ทันที",
    "Uses the pre-registered COLMAP cameras and images to start WebGPU training immediately",
  ],
  "capture.title": ["ชนิดของกล้อง", "Kind of camera"],
  "capture.normal": ["กล้องทั่วไป", "Regular camera"],
  "capture.normal.hint": ["มือถือ โดรน DSLR", "Phone, drone, DSLR"],
  "capture.equirect": ["กล้อง 360° (ภาพต่อแล้ว)", "360° (stitched)"],
  "capture.equirect.hint": ["ภาพ/วิดีโอ 2:1 เช่น Insta360, Theta", "2:1 photos/video, e.g. Insta360, Theta"],
  "capture.osv": ["Osmo 360 (.osv)", "Osmo 360 (.osv)"],
  "capture.insv": ["Insta360 {0} (.insv)", "Insta360 {0} (.insv)"],
  "capture.osv.hint": [
    "ใช้ภาพเลนส์ fisheye หน้า–หลังโดยตรง ไม่ต้องต่อภาพ",
    "Uses both fisheye lenses directly, no stitching",
  ],
  "input.lenses": ["2 เลนส์ × {0}px", "2 lenses × {0}px"],
  "import.staged.preview": ["ภาพตัวอย่างจากกลางวิดีโอ", "A picture from the middle of the video"],
  "import.staged.preview_loading": ["กำลังโหลดภาพตัวอย่าง…", "Loading a preview…"],
  "import.not_erp": [
    "ไฟล์นี้ไม่ใช่ภาพ 360 แบบ 2:1 — ถ้าถ่ายกล้องธรรมดาให้เลือก “กล้องทั่วไป”",
    "This is not a 2:1 360 image; choose “Regular camera” for normal footage",
  ],
  "import.configure": ["ตั้งค่าก่อน →", "Configure →"],
  "import.build_now": ["เริ่มสร้างโมเดล", "Build the model"],
  "import.drop_error": [
    "กรุณาวางไฟล์วิดีโอ (.mp4/.mov/.webm/.osv/.insv) หรือรูปภาพอย่างน้อย 2 รูป (.jpg/.png/.webp)",
    "Please drop a video (.mp4/.mov/.webm/.osv/.insv) or at least 2 photos (.jpg/.png/.webp)",
  ],

  // Settings page
  "settings.eyebrow": ["ขั้นที่ 2", "Step 2"],
  "settings.title": ["เลือกระดับคุณภาพ", "Choose a quality level"],
  "settings.subtitle": [
    "ยิ่งละเอียดยิ่งสวยแต่ใช้เวลานานขึ้น — เริ่มจาก “สมดุล” ได้เลยถ้าไม่แน่ใจ",
    "More detail looks better but takes longer — start with “Balanced” if unsure",
  ],
  "quality.mobile": ["มือถือ (Mobile)", "Mobile"],
  "quality.mobile.hint": [
    "สำหรับ iPhone, iPad และ Android ใช้หน่วยความจำน้อยที่สุด เหมาะกับซีนง่าย ๆ",
    "iPhone, iPad and Android (least memory, for simple scenes)",
  ],
  "quality.lite": ["เบา (Lite)", "Lite"],
  "quality.lite.hint": [
    "เหมาะกับ GPU ในตัว เทรนไวและประหยัดหน่วยความจำ",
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
  "settings.small_first": ["เริ่มเทรนจากภาพเล็กก่อน (เร็วขึ้น)", "Start training with small photos (faster)"],
  "settings.small_first.hint": [
    "ครึ่งแรกของการเทรนใช้ภาพที่ย่อเหลือครึ่งหนึ่ง แล้วครึ่งหลังใช้ภาพขนาดเต็ม ยิ่งภาพใหญ่ยิ่งประหยัดเวลา",
    "The first half of the training uses the photos at half their size, the second half at full size. The larger the photos, the more time it saves.",
  ],
  "settings.pick_sharp": ["คัดภาพที่คมที่สุดจากวิดีโอ", "Pick the sharpest video frames"],
  "settings.pick_sharp.hint": [
    "เทียบหลายเฟรมต่อหนึ่งภาพและตัดภาพเบลอออก เหมาะกับวิดีโอที่สั่นหรือเดินเร็ว แต่ใช้เวลาดึงภาพนานขึ้นหลายเท่า ถ้าปิดไว้จะดึงภาพตามเวลาในระยะห่างเท่าๆ กัน",
    "Compares several frames for each photo and leaves blurred ones out. Good for shaky or fast videos, but taking the photos lasts several times longer. When off, photos are taken at even times.",
  ],
  "media.fps_lowered_photos": [
    "ลดจาก {0} เป็น {1} ภาพต่อวินาที เพื่อให้วิดีโอ {2} วินาทีได้ไม่เกินจำนวนภาพสูงสุดที่ตั้งไว้ ({3} ภาพ) เพิ่มจำนวนได้ที่หน้าตั้งค่า",
    "Lowered from {0} to {1} a second, so that {2} s of video stay within the most photos set ({3}). You can raise it in the settings.",
  ],
  "media.fps_lowered_room": [
    "ลดจาก {0} เป็น {1} ภาพต่อวินาที เพราะพื้นที่ว่างในเครื่องพอสำหรับ {3} ภาพ ล้างพื้นที่หรือลดขนาดภาพเทรนเพื่อให้ได้ครบ",
    "Lowered from {0} to {1} a second, because this device has room for {3} photos. Free some storage or train with smaller photos to get all of them.",
  ],
  "settings.add_points": ["เติมจุดบนผนังและพื้นผิวเรียบด้วย AI (ทดลอง)", "Add points on walls and plain surfaces with AI (experimental)"],
  "settings.add_points.hint": [
    "หลังวางกล้องเสร็จ โมเดล Depth Anything 3 จะดูภาพทั้งหมดแล้วเติมจุด 3 มิติในบริเวณที่จับคู่จุดไม่ได้ เช่น ผนังสีเดียว ตำแหน่งกล้องไม่เปลี่ยน ใช้ได้กับรูป วิดีโอ และกล้อง 360 ครั้งแรกต้องดาวน์โหลดโมเดลประมาณ {0} MB และใช้เวลานานขึ้น",
    "Once the cameras are placed, the model Depth Anything 3 looks at the photos and adds 3D points where none could be matched, on plain walls for example. The cameras stay where they are. Works with photos, video and 360 degree cameras. The first time downloads about {0} MB, and the job takes longer.",
  ],
  "settings.reset_profile": ["คืนค่าเริ่มต้นของโปรไฟล์นี้", "Reset profile defaults"],
  "leave_out.title": ["สิ่งที่ไม่ต้องการในโมเดล", "Leave out of the model"],
  "leave_out.hint": [
    "ช่วยให้โมเดลสะอาดขึ้นเมื่อมีคนเดินผ่านหรือเห็นท้องฟ้า ครั้งแรกต้องดาวน์โหลด {0} MB",
    "Gives a cleaner model when people walk by or the sky is in view. Downloads {0} MB the first time.",
  ],
  "leave_out.people": ["คนและของที่ถือ", "People and what they carry"],
  "leave_out.vehicles": ["รถและเรือ", "Vehicles"],
  "leave_out.animals": ["สัตว์", "Animals"],
  "leave_out.sky": ["ท้องฟ้า", "Sky"],
  "leave_out.osv": [
    "ไฟล์ .osv และ .insv: ตัดขอบเลนส์ fisheye ที่มืดออกให้อัตโนมัติ และตัดท้องฟ้าออกตั้งแต่แรกเหมือนแอป desktop",
    ".osv and .insv: the dark fisheye rim is always masked, and the sky is left out from the start, as in the desktop app",
  ],
  "leave_out.not_360": [
    "ยังตัดคนหรือท้องฟ้าออกจากภาพ 360° ที่ต่อแล้วไม่ได้ ไฟล์ .osv และภาพจากกล้องทั่วไปทำได้",
    "Not possible for stitched 360° pictures yet. It works for .osv files and for regular photos.",
  ],
  "adv.360": ["การแปลงภาพ 360°", "360° projection"],
  "adv.360.hint": [
    "แต่ละภาพ 360° จะถูกแบ่งเป็น {0} ภาพย่อยสำหรับเทรน",
    "Each 360° picture is cut into {0} flat views for training",
  ],
  "adv.layout": ["รูปแบบการถ่าย", "Capture layout"],
  "adv.layout.interior": ["ในอาคาร (ครบทุกทิศ)", "Interior (all directions)"],
  "adv.layout.exterior": ["ภายนอก (ไม่ใช้ท้องฟ้า)", "Exterior (no sky)"],
  "adv.layout.triple-ring": ["สามวงแหวน", "Triple ring"],
  "adv.views": ["จำนวนภาพรอบแนวนอน", "Horizontal views"],
  "adv.view_fov": ["มุมมองต่อภาพย่อย", "View FOV"],
  "adv.aspect": ["อัตราส่วนภาพย่อย", "View aspect"],
  "leave_out.parked": [
    "รถที่จอดอยู่ก็นับเป็นรถด้วย ถ้าอยากเก็บรถไว้ในโมเดล ไม่ต้องเลือกข้อนี้",
    "Parked cars count as vehicles too. To keep a car in the model, leave that one off.",
  ],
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
  "process.finish": ["จบที่ตรงนี้", "Finish here"],
  "process.finish_hint": [
    "หยุดเทรนแล้วเก็บโมเดลที่ได้ตอนนี้ เทรนต่อภายหลังได้ตราบใดที่ยังไม่ปิดหน้านี้",
    "Stops training and keeps the model as it is. You can train on until you close the page",
  ],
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
  "stat.step": ["รอบการเทรน", "Training step"],
  "process.sfm_running": ["กำลังรัน SfM Web Worker…", "Running SfM Web Worker…"],
  "process.low_coverage": [
    "หาตำแหน่งกล้องไม่ได้ {0} จาก {1} ภาพ โมเดลจะมีเฉพาะส่วนที่วางกล้องได้ ลองถ่ายให้ภาพซ้อนทับกันมากขึ้นและเดินช้าลง",
    "{0} of {1} photos found no place, so the model only covers the rest. Photos that overlap more, taken while moving slowly, work better.",
  ],

  // Viewer & Compare toolbar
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

  // Result page
  "result.title": ["ผลลัพธ์ 3 มิติ", "3D result"],
  "result.model": ["ข้อมูลโมเดล", "Model"],
  "result.steps": ["เทรนแล้ว", "Trained"],
  "result.state": ["สถานะ", "State"],
  "result.no_model": ["ยังไม่มีโมเดล", "No model yet"],
  "result.actions": ["ทำอะไรต่อ", "Next steps"],
  "result.export_colmap": ["ส่งออก COLMAP .bin", "Export COLMAP .bin"],
  "result.continue": ["เทรนต่อ", "Continue training"],
  "result.new_job": ["เริ่มงานใหม่", "New job"],
  "result.controls": ["การควบคุม", "Controls"],


  // Log drawer
  "log.title": ["บันทึกการทำงาน (Log)", "Activity Log"],
  "log.empty": ["ยังไม่มีบันทึกการทำงาน", "No log entries yet"],

  // Toasts
  "toast.smoke_ok": ["ทดสอบ WebGPU ผ่านใน {0} ms", "WebGPU smoke test passed in {0} ms"],
  "toast.smoke_fail": ["ทดสอบ WebGPU ไม่สำเร็จ", "WebGPU smoke test failed"],
  "toast.sfm_cancelled": ["ยกเลิกงาน SfM แล้ว", "Cancelled active SfM job"],
  "toast.train_done": ["เทรนครบ {0} รอบแล้ว ({1} splats)", "Finished {0} steps ({1} splats)"],
  "toast.colmap_exported": [
    "ส่งออก cameras.bin, images.bin และ points3D.bin แล้ว",
    "Exported cameras.bin, images.bin, and points3D.bin",
  ],
  "toast.train_done_unsaved": [
    "เทรนครบ {0} รอบแล้ว ({1} splats) งานนี้ไม่ได้เก็บเป็นโปรเจกต์ ส่งออกโมเดลก่อนปิดหน้านี้",
    "Finished {0} steps ({1} splats). This job is not kept as a project, so export the model before you close the page",
  ],
  "toast.model_exported": ["ดาวน์โหลด {0} แล้ว ({1} MB)", "Downloaded {0} ({1} MB)"],
  "toast.dust_reduced": [
    "ตัด splat โปร่งใสออก {0} จุด ไฟล์ที่ส่งออกจะไม่มีจุดเหล่านี้",
    "Left out {0} transparent splats; exports leave them out too",
  ],
  "toast.job_running": [
    "มีงานกำลังทำอยู่ ให้จบหรือยกเลิกงานนั้นก่อน",
    "A job is still open. Finish or cancel it first",
  ],
  "error.open": ["เปิดไม่สำเร็จ", "Could not open it"],
  "error.save": ["บันทึกโปรเจกต์ไม่สำเร็จ", "Could not save the project"],
  "error.export": ["ส่งออกไม่สำเร็จ", "Export failed"],
  "error.clean": ["ลดฝุ่นไม่สำเร็จ", "Could not reduce the dust"],
  "error.training": ["การเทรนหยุดเพราะเกิดข้อผิดพลาด", "Training stopped with an error"],
  "error.storage_quota": [
    "พื้นที่ของเบราว์เซอร์ไม่พอ ต้องใช้ {0} MB แต่เหลือ {1} MB ลบโปรเจกต์เก่าแล้วลองใหม่",
    "The browser has no room left: {0} MB needed, {1} MB free. Delete an old project and try again",
  ],
  "error.storage_unsupported": [
    "เบราว์เซอร์นี้หรือโหมดส่วนตัวเก็บโปรเจกต์ไม่ได้",
    "This browser, or its private mode, cannot keep projects",
  ],
  "error.storage_missing": ["ไม่มีโปรเจกต์นี้แล้ว", "This project is not there any more"],
  "error.storage_damaged": ["ไฟล์ของโปรเจกต์นี้ไม่สมบูรณ์", "A file of this project is incomplete"],
  "error.camera_not-360": [
    "ไฟล์ไม่ใช่ภาพ 360 แบบ 2:1 — เลือก “กล้องทั่วไป” แทน",
    "Not a 2:1 360 file; choose “Regular camera”",
  ],
  "error.camera_mixed-sizes": ["รูป 360 ทุกภาพต้องมีขนาดเท่ากัน", "All 360 photos must have the same size"],
  "error.camera_not-osv": [
    "ไฟล์ .osv นี้ไม่มีวิดีโอจากเลนส์ทั้งสอง",
    "This .osv file does not hold the video of both lenses",
  ],
  "error.camera_insv-pair": [
    "กล้องรุ่นนี้บันทึกแยกไฟล์ละเลนส์ — เลือกพร้อมกันทั้งสองไฟล์ คือไฟล์ที่มี _00_ และ _10_ ในชื่อ",
    "This camera writes one file for each lens. Choose both together: the one with _00_ and the one with _10_ in its name",
  ],
  "error.camera_not-insv": [
    "อ่านภาพจากเลนส์ทั้งสองในไฟล์ .insv นี้ไม่ได้ — ส่งออกเป็นวิดีโอ 360 (2:1) จากแอป Insta360 แล้วใช้ไฟล์นั้นแทน",
    "The pictures of both lenses cannot be read from this .insv file. Export it as a 360 video (2:1) in the Insta360 app and use that instead",
  ],
  "error.model_unknown": ["ไฟล์นี้ไม่ใช่โมเดล PLY, SOG หรือ SPZ", "This is not a PLY, SOG or SPZ model"],
  "error.model_unsupported": ["ยังเปิดไฟล์แบบนี้ไม่ได้", "This variant of the file cannot be read yet"],
  "error.model_damaged": ["ไฟล์เสียหายหรือไม่ครบ", "The file is damaged or incomplete"],
  "error.model_empty": ["ไม่มี splat เหลือในโมเดล", "There are no splats in the model"],
  "error.model_too-large": ["หน่วยความจำไม่พอสำหรับโมเดลนี้", "There is not enough memory for this model"],
  "handheld.ended": [
    "ครั้งก่อนเบราว์เซอร์ปิดหน้านี้ตอน “{0}” ส่วนใหญ่เป็นเพราะหน่วยความจำเต็ม ลองปิดแอปอื่น ลดจำนวนภาพ หรือเลือกโปรไฟล์ “มือถือ”",
    "The browser closed this page last time at “{0}”, most likely because memory ran out. Close other apps, take fewer photos, or choose the “Mobile” profile",
  ],
  "toast.profile_switched": ["เปลี่ยนโปรไฟล์เป็น {0}", "Switched profile to {0}"],
} as const satisfies Strings;

export type I18nKey = keyof typeof STRINGS;

/** The text of `key`, with `{0}`, `{1}`, ... replaced by `args`. */
export function translate(lang: Lang, key: I18nKey, ...args: Array<string | number>): string {
  const text: string = STRINGS[key][lang === "th" ? 0 : 1];
  return text.replace(/\{(\d+)\}/g, (_, i) => String(args[Number(i)]));
}
