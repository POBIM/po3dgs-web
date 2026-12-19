import type { Strings } from "./types";

/**
 * Thai and English texts for the Result and Report pages,
 * matching the PO3DGS desktop wording (PO3DGS/src/i18n.rs).
 */
export const reportStrings = {
  // Result page (new keys that do not collide with lib/i18n.ts)
  "result.info_file": ["ไฟล์", "File"],
  "result.info_photos": ["รูปภาพ", "Photos"],
  "result.info_cameras": ["กล้องที่วางได้", "Cameras placed"],
  "result.info_splats": ["Splat", "Splats"],
  "result.info_size": ["ขนาด", "Size"],
  "result.info_quality": ["ความคม (PSNR)", "Sharpness (PSNR)"],
  "result.info_train_time": ["เวลาเทรน", "Training time"],
  "result.info_solid": ["ความแน่นผิว", "Surface solidity"],
  "result.action_open_file": ["เปิด PLY / SOG / SPZ…", "Open PLY / SOG / SPZ…"],
  "result.action_add_view": ["+ เก็บมุมนี้ลงรายงาน", "+ Add view to report"],
  "result.action_view_added": ["เก็บมุมมองลงรายงานแล้ว ({0} ภาพ)", "View added to report ({0} views)"],
  "result.action_reduce_dust": ["ลดฝุ่น (ตัด splat โปร่งใส)", "Reduce dust (transparent splats)"],
  "result.action_reduce_dust_hint": [
    "ตัด splat ที่โปร่งใสออกเพื่อให้โมเดลสะอาดและไฟล์เล็กลง",
    "Drops nearly transparent splats for a cleaner, smaller model",
  ],
  "result.action_export_ply": ["ส่งออก PLY", "Export PLY"],
  "result.action_export_sog": ["ส่งออก SOG (บีบอัด)", "Export SOG (compressed)"],
  "result.action_export_spz": ["ส่งออก SPZ (เปิดใน Blender ได้)", "Export SPZ (opens in Blender)"],
  "result.action_retrain": ["เทรนใหม่", "Train again"],
  "result.action_retrain_hint": [
    "ใช้ตำแหน่งกล้องเดิม เทรนใหม่ตั้งแต่ต้นด้วยค่าที่ตั้งไว้ โมเดลเดิมที่บันทึกไว้จะถูกแทนที่เมื่อเทรนเสร็จ",
    "Reuses the cameras and trains again from scratch. The saved model is replaced once the new one is done",
  ],
  "result.action_continue_hint": [
    "เทรนเพิ่มจากจุดที่หยุดไว้ ไม่ต้องจัดกล้องใหม่",
    "Train more from where it stopped; cameras are reused",
  ],
  "result.action_to_report": ["ดูรายงาน →", "Open report →"],
  "result.busy_working": ["กำลังดำเนินการ…", "Working…"],
  "result.picked_camera": ["กล้องที่เลือก: #{0}", "Selected camera: #{0}"],
  "result.picked_camera_name": ["ภาพ: {0}", "Photo: {0}"],
  "result.no_model_hint": [
    "ยังไม่มีโมเดล — นำเข้ารูปภาพหรือวิดีโอ หรือเปิดไฟล์โมเดลจากเครื่อง",
    "No model yet — import photos or a video, or open a model file from disk",
  ],
  "result.go_import": ["ไปที่หน้านำเข้า", "Go to Import"],
  "result.help_orbit": ["ลากซ้าย: หมุนรอบ", "Left drag: orbit"],
  "result.help_pan": ["ลากขวา / Shift+ลาก: เลื่อน", "Right drag / Shift+drag: pan"],
  "result.help_zoom": ["ล้อเมาส์: ซูมเข้า–ออก", "Wheel: zoom"],
  "result.help_fly": ["W A S D Q E: บิน", "W A S D Q E: fly"],
  "result.help_frame": ["F / ดับเบิลคลิก: จัดกลางจอ", "F / double-click: frame scene"],
  "result.help_camera": [
    "คลิกกล้อง: มองจากมุมกล้องนั้น",
    "Click a camera: look from that camera",
  ],

  // Report page
  "report.eyebrow": ["รายงาน", "Report"],
  "report.title": ["รายงานงาน", "Job report"],
  "report.empty": [
    "เปิดงานก่อนหน้าหรือทำงานให้เสร็จเพื่อดูรายงาน",
    "Open a saved project or finish a job to see its report",
  ],
  "report.pick_job": ["เลือกโปรเจกต์…", "Pick a project…"],
  "report.go_import": ["เริ่มงานใหม่", "Start a job"],
  "report.save_html": ["บันทึกรายงาน", "Save report"],
  "report.save_html_hint": [
    "บันทึกเป็นไฟล์ HTML เดี่ยวที่เปิดดูแบบออฟไลน์และพิมพ์ได้ทันที",
    "Downloads one self-contained HTML file you can open offline or print",
  ],
  "report.saved_toast": ["บันทึกรายงาน {0} แล้ว", "Saved report {0}"],
  "report.print": ["พิมพ์", "Print"],
  "report.render_views": ["เรนเดอร์ 4 มุมมาตรฐาน", "Render 4 standard views"],
  "report.rendering_views": ["กำลังเรนเดอร์ภาพ…", "Rendering views…"],
  "report.source_photos": ["ชุดรูปภาพ", "Photo set"],
  "report.source_video": ["วิดีโอ", "Video"],
  "report.source_colmap": ["ชุดข้อมูล COLMAP", "COLMAP dataset"],

  // Report KPI tiles
  "report.kpi_cameras": ["กล้องที่วางได้", "Cameras placed"],
  "report.kpi_registration": ["สัดส่วนที่วางได้", "Placed"],
  "report.kpi_points": ["จุด 3 มิติ", "3D points"],
  "report.kpi_splats": ["Splat", "Splats"],
  "report.kpi_psnr": ["ความคม (PSNR ภาพเทรน)", "Sharpness (training PSNR)"],
  "report.kpi_total_time": ["เวลารวม", "Total time"],

  // Report sections & charts
  "report.timing": ["เวลาแต่ละขั้นตอน", "Time per step"],
  "report.unit_minutes": ["นาที", "minutes"],
  "report.unit_seconds": ["วินาที", "seconds"],
  "report.step_frames": ["เลือกเฟรมจากวิดีโอ", "Pick video frames"],
  "report.step_masks": ["ตัดคนและท้องฟ้า", "Leave out people and sky"],
  "report.step_features": ["หาจุดเด่นภาพ", "Find features"],
  "report.step_matching": ["จับคู่ภาพ", "Match pairs"],
  "report.step_cameras": ["วางตำแหน่งกล้อง", "Place cameras"],
  "report.step_radius": ["จับคู่ในรัศมีใกล้เคียง", "Nearby pairs"],
  "report.step_refine": ["ปรับกล้องละเอียด", "Refine cameras"],
  "report.step_completion": ["เติมจุด 3 มิติ", "Complete points"],
  "report.step_export": ["เตรียมภาพสำหรับเทรน", "Prepare training views"],
  "report.step_sfm": ["จัดตำแหน่งกล้อง", "Place cameras"],
  "report.step_training": ["เทรน Splat", "Train splats"],

  "report.coverage": ["ตำแหน่งกล้อง (มองจากด้านบน)", "Camera map (top view)"],
  "report.coverage_positions": ["{0} ตำแหน่ง", "{0} positions"],
  "report.coverage_points": ["{0} ตำแหน่ง · {1} จุด 3 มิติ", "{0} positions · {1} 3D points"],
  "report.coverage_camera_legend": ["กล้อง", "Cameras"],
  "report.coverage_points_legend": ["จุด 3 มิติ", "3D points"],
  "report.coverage_empty": ["ยังไม่มีข้อมูลตำแหน่งกล้อง", "No camera positions yet"],

  "report.quality": ["คุณภาพระหว่างเทรน", "Quality during training"],
  "report.chart_step": ["รอบการเทรน", "Training step"],
  "report.chart_psnr": ["ความคมเทียบภาพจริง (PSNR dB)", "Match to photos (PSNR dB)"],
  "report.chart_loss": ["ค่า Loss ระหว่างเทรน", "Training loss"],
  "report.chart_splats": ["จำนวน splat (สูงสุด {0})", "Splats (peak {0})"],
  "report.chart_refines": ["ปรับ splat {0} ครั้ง", "{0} refinements"],
  "report.chart_final_psnr": ["ล่าสุด {0} dB", "Latest {0} dB"],
  "report.chart_final_loss": ["Loss ล่าสุด {0}", "Latest loss {0}"],

  // Views
  "report.views": ["ภาพจากโมเดล", "Model views"],
  "report.no_views": [
    "ยังไม่มีภาพ — เก็บมุมมองจากหน้าผลลัพธ์เพื่อนำมาแสดงในรายงาน",
    "No views yet — capture views from the Result page to include them here",
  ],
  "report.no_views_with_render": [
    "ยังไม่มีภาพ — กด “เรนเดอร์ 4 มุมมาตรฐาน” หรือเก็บมุมจากหน้าผลลัพธ์",
    "No views yet — render the 4 standard views or add views from the Result page",
  ],
  "report.to_viewer": ["ไปหน้าผลลัพธ์", "Go to Result"],
  "report.view_caption": ["มุมมองที่ {0}", "View {0}"],
  "report.view_preset_iso": ["มุมเฉียง", "Isometric"],
  "report.view_preset_front": ["ด้านหน้า", "Front"],
  "report.view_preset_top": ["ด้านบน", "Top"],
  "report.view_preset_right": ["ด้านข้าง", "Side"],
  "report.remove_view": ["ลบภาพนี้", "Remove view"],

  // Photo contribution
  "report.photos_title": ["การมีส่วนร่วมของแต่ละภาพ", "Photo contribution"],
  "report.photos_subtitle": [
    "แสดงว่าแต่ละภาพช่วยจับคู่และวางตำแหน่งกล้องได้มากน้อยแค่ไหน",
    "How much each photo contributed to matching and camera placement",
  ],
  "report.photos_col_name": ["ภาพ", "Photo"],
  "report.photos_col_status": ["สถานะ", "Status"],
  "report.photos_col_features": ["จุดเด่น", "Features"],
  "report.photos_col_pairs": ["คู่ภาพที่ผ่าน", "Valid pairs"],
  "report.photos_col_inliers": ["จุดที่จับคู่ได้", "Verified matches"],
  "report.photos_col_share": ["สัดส่วน", "Contribution"],
  "report.photos_placed": ["วางกล้องแล้ว", "Placed"],
  "report.photos_unplaced": ["วางไม่ได้", "Not placed"],
  "report.photos_show_all": ["แสดงทั้งหมด ({0} ภาพ)", "Show all ({0} photos)"],
  "report.photos_show_less": ["ย่อรายการ", "Show fewer"],

  // Warnings / notes
  "report.notes_title": ["หมายเหตุและข้อควรระวัง", "Notes and warnings"],
  "report.missing_photos": [
    "วางตำแหน่งกล้องไม่ได้ {0} ภาพ: {1}",
    "Could not place {0} photos: {1}",
  ],
  "report.html_generated": ["สร้างรายงานเมื่อ {0}", "Generated {0}"],
  "report.html_footer": [
    "สร้างในเบราว์เซอร์โดย ProBIM Splat (PO3DGS Web) · ข้อมูลทั้งหมดอยู่ในเครื่องของคุณ",
    "Generated locally in the browser by ProBIM Splat (PO3DGS Web)",
  ],
} as const satisfies Strings;
