import type { Strings } from "./types";

/**
 * Thai and English texts for the Projects page,
 * matching the PO3DGS desktop project manager (PO3DGS/src/i18n.rs).
 */
export const projectsStrings = {
  "projects.eyebrow": ["จัดการโปรเจกต์", "Project manager"],
  "projects.title": ["โปรเจกต์ที่บันทึกไว้", "Saved projects"],
  "projects.subtitle": [
    "โปรเจกต์ทั้งหมดเก็บอยู่ในพื้นที่ของเบราว์เซอร์บนเครื่องนี้ เปิดดู เทรนต่อ เปลี่ยนชื่อ หรือลบเพื่อคืนพื้นที่ได้จากที่นี่",
    "Projects are stored locally in this browser. Open, continue training, rename, or delete them here.",
  ],
  "projects.new_job": ["+ เริ่มงานใหม่", "+ New project"],
  "projects.refresh": ["รีเฟรช", "Refresh"],
  "projects.loading": ["กำลังโหลดรายการโปรเจกต์…", "Loading saved projects…"],

  // KPI strip & storage meter
  "projects.kpi_total": ["โปรเจกต์ทั้งหมด", "Total projects"],
  "projects.kpi_trained": ["เทรนโมเดลแล้ว", "Trained models"],
  "projects.kpi_used": ["พื้นที่ที่ใช้งาน", "Storage used"],
  "projects.kpi_free": ["พื้นที่ว่างโดยประมาณ", "Estimated free space"],
  "projects.storage_bar": [
    "พื้นที่เก็บข้อมูลของเบราว์เซอร์: ใช้ไป {0} จาก {1} (ว่างประมาณ {2})",
    "Browser storage: {0} used of {1} ({2} free)",
  ],
  "projects.storage_bar_projects_only": [
    "พื้นที่โปรเจกต์ที่บันทึกไว้รวม {0}",
    "Saved projects use {0}",
  ],

  // Search, filter & sort
  "projects.search_placeholder": ["ค้นหาชื่อโปรเจกต์…", "Search projects…"],
  "projects.search_clear": ["ล้างคำค้นหา", "Clear search"],
  "projects.filter_all": ["ทั้งหมด", "All"],
  "projects.filter_trained": ["เทรนแล้ว", "Trained"],
  "projects.filter_cameras": ["จัดกล้องแล้ว", "Cameras ready"],
  "projects.sort_label": ["เรียงตาม", "Sort by"],
  "projects.sort_newest": ["ล่าสุด", "Newest"],
  "projects.sort_name": ["ชื่อ A–Z", "Name A–Z"],
  "projects.sort_largest": ["ขนาดใหญ่สุด", "Largest"],
  "projects.no_match": [
    "ไม่พบโปรเจกต์ที่ตรงกับคำค้นหาหรือตัวกรองนี้",
    "No projects match the current search or filter",
  ],
  "projects.reset_filters": ["แสดงทั้งหมด", "Show all"],

  // Empty state
  "projects.empty_title": ["ยังไม่มีโปรเจกต์ที่บันทึกไว้", "No saved projects yet"],
  "projects.empty_hint": [
    "นำเข้ารูปภาพ วิดีโอ หรือโฟลเดอร์ COLMAP เพื่อสร้างโมเดล 3 มิติ แล้วโปรเจกต์จะถูกเก็บไว้ในเบราว์เซอร์เครื่องนี้",
    "Import photos, a video, or a COLMAP folder to build a 3D model. Saved projects appear here in local browser storage.",
  ],
  "projects.empty_cta": ["ไปที่หน้านำเข้า →", "Go to Import →"],

  // Card badges & facts
  "projects.state_trained": ["เสร็จสมบูรณ์", "Trained"],
  "projects.state_cameras": ["จัดกล้องแล้ว", "Cameras ready"],
  "projects.source_photos": ["รูปภาพ", "Photos"],
  "projects.source_video": ["วิดีโอ", "Video"],
  "projects.source_colmap": ["COLMAP", "COLMAP"],
  "projects.fact_photos": ["{0} ภาพ", "{0} photos"],
  "projects.fact_cameras": ["{0}/{1} กล้อง", "{0}/{1} cameras"],
  "projects.fact_steps": ["{0} รอบ", "{0} steps"],
  "projects.fact_splats": ["{0} splats", "{0} splats"],
  "projects.fact_psnr": ["{0} dB", "{0} dB"],

  // Card actions
  "projects.action_open": ["เปิดดู", "Open"],
  "projects.action_opening": ["กำลังเปิด…", "Opening…"],
  "projects.action_train": ["เทรน", "Train"],
  "projects.action_train_hint": ["เทรนโมเดลจากตำแหน่งกล้องที่บันทึกไว้", "Trains a model from the saved cameras"],
  "projects.action_rename": ["เปลี่ยนชื่อ", "Rename"],
  "projects.action_delete": ["ลบ", "Delete"],

  // Rename dialog
  "projects.rename_title": ["เปลี่ยนชื่อโปรเจกต์", "Rename project"],
  "projects.rename_hint": [
    "เปลี่ยนชื่อที่แสดงของโปรเจกต์ในรายการนี้ ข้อมูลภาพ กล้อง และโมเดลจะยังคงเดิม",
    "Changes the display name in this list. Photos, cameras, and model files stay unchanged.",
  ],
  "projects.rename_label": ["ชื่อโปรเจกต์", "Project name"],
  "projects.rename_save": ["บันทึกชื่อ", "Save name"],
  "projects.rename_saving": ["กำลังบันทึก…", "Saving…"],

  // Delete confirmation dialog
  "projects.delete_title": ["ลบโปรเจกต์ “{0}”?", "Delete project “{0}”?"],
  "projects.delete_intro": [
    "การลบนี้จะลบข้อมูลของโปรเจกต์นี้ออกจากเบราว์เซอร์ถาวรและไม่สามารถกู้คืนได้",
    "This permanently deletes the project from browser storage and cannot be undone.",
  ],
  "projects.delete_will_lose": ["สิ่งที่จะถูกลบถาวร:", "What will be permanently lost:"],
  "projects.delete_loss_photos": ["รูปภาพและตำแหน่งกล้องที่จัดไว้ ({0} ภาพ)", "Saved photos and camera positions ({0} photos)"],
  "projects.delete_loss_cameras": ["ตำแหน่งกล้องและจุด 3 มิติที่จัดไว้แล้ว", "Saved camera positions and 3D points"],
  "projects.delete_loss_model": ["โมเดล 3 มิติที่เทรนแล้ว ({0} splats)", "The trained 3D model ({0} splats)"],
  "projects.delete_loss_model_plain": ["โมเดล 3 มิติที่เทรนแล้วและรายงานของงาน", "The trained 3D model and job report"],
  "projects.delete_loss_report": ["รายงานสรุปและข้อมูลการเทรนของงานนี้", "The saved report and training history"],
  "projects.delete_free_space": ["จะคืนพื้นที่จัดเก็บประมาณ {0}", "This will free about {0} of browser storage."],
  "projects.delete_confirm": ["ลบโปรเจกต์ถาวร", "Delete permanently"],
  "projects.delete_deleting": ["กำลังลบ…", "Deleting…"],
} as const satisfies Strings;
