import type { Strings } from "./types";

/** The toolbar of the 3D view, in the words of the desktop app. */
export const viewerStrings = {
  "viewer.tools": ["การนำทาง", "Navigate"],
  "viewer.orbit": ["หมุน", "Orbit"],
  "viewer.orbit.hint": [
    "หมุนรอบศูนย์กลางทั้งโมเดล · ลากซ้ายหมุน · ลากขวาเลื่อน · ล้อเมาส์ซูม · ดับเบิลคลิกจัดกลาง · Alt+คลิกเลือกจุดหมุน",
    "Orbit around the model · Left-drag orbits · Right-drag pans · Scroll zooms · Double-click reframes · Alt+click picks the pivot",
  ],
  "viewer.pick": ["คลิกจุด", "Pick"],
  "viewer.pick.hint": [
    "คลิกที่จุดใดก็ได้เพื่อตั้งเป็นจุดหมุน · ลากซ้ายหมุนรอบจุดนั้น · ดับเบิลคลิกเพื่อซูมเข้าใกล้จุดนั้น",
    "Click any spot to orbit around it · Left-drag orbits that spot · Double-click picks and zooms closer",
  ],
  "viewer.fly": ["บิน", "Fly"],
  "viewer.fly.hint": [
    "ลากซ้ายเลื่อนกล้อง · ลากขวาหรือ Shift+ลากซ้ายหันมุมมอง · สกรอลล์หรือ W A S D Q E เพื่อบิน · [ / ] ปรับความเร็ว",
    "Left-drag pans · Right-drag or Shift+left-drag looks around · Scroll or W A S D Q E flies · [ / ] adjusts the speed",
  ],
  "viewer.reset.hint": ["รีเซ็ตมุมมอง", "Reset view"],
  "viewer.view_menu": ["มุมมอง", "View"],
  "viewer.fly_speed": ["ความเร็วบิน", "Fly speed"],
  "viewer.fly_speed.hint": [
    "กด [ หรือ ] เพื่อปรับไว · กด Shift ค้างเพื่อเร่ง 2.5×",
    "Press [ or ] to adjust · Hold Shift for a 2.5× boost",
  ],
  "viewer.layers": ["สิ่งที่แสดง", "What to show"],
  "viewer.points": ["จุด 3D", "3D Points"],
  "viewer.splats": ["Splats", "Splats"],
  "viewer.splats.none": ["จะมี Splats เมื่อเริ่มเทรน", "Splats appear once training starts"],
  "viewer.display_menu": ["แสดงผล", "Display"],
  "viewer.splat_size": ["ขนาด splat", "Splat size"],
  "viewer.cameras": ["แสดงกล้อง", "Cameras"],
  "viewer.camera_size": ["ขนาดกล้อง", "Camera size"],
  "viewer.horizon": ["แสดงเส้นขอบฟ้าที่ประเมิน", "Show estimated horizon"],
  "viewer.canvas": ["มุมมอง 3 มิติ", "3D view"],
  "viewer.keys": [
    "ปุ่มลูกศรหมุน · + และ − ซูม · F จัดให้เห็นทั้งฉาก · Home รีเซ็ต",
    "Arrow keys orbit · + and − zoom · F frames the scene · Home resets",
  ],
  "viewer.failed": [
    "เบราว์เซอร์นี้แสดงภาพ 3 มิติไม่ได้ ลองใช้ Chrome หรือ Edge รุ่นล่าสุด",
    "This browser cannot show the 3D view. Try the latest Chrome or Edge.",
  ],
  "viewer.device.lost": [
    "การ์ดจอหยุดแสดงภาพ 3 มิติ กำลังเปิดใหม่…",
    "The graphics card dropped the 3D view. Bringing it back…",
  ],
  "viewer.device.stopped": [
    "การ์ดจอหยุดแสดงภาพ 3 มิติ และเปิดใหม่เองไม่ได้ ถ้ากดแล้วยังไม่ได้ ให้โหลดหน้านี้ใหม่",
    "The graphics card dropped the 3D view and it did not come back by itself. If the button does not help, reload the page.",
  ],
  "viewer.retry": ["ลองอีกครั้ง", "Try again"],
  "viewer.from_camera": ["จากกล้อง", "From a camera"],
  "viewer.from_camera.hint": [
    "คลิกกล้อง: มองจากกล้องนั้น แล้วลากเทียบกับภาพจริง",
    "Click a camera: look through it and drag to compare with its photo",
  ],
  "viewer.camera": ["กล้องที่เลือก", "Selected camera"],
  "viewer.camera.prev": ["กล้องก่อนหน้า (←)", "Previous camera (←)"],
  "viewer.camera.next": ["กล้องถัดไป (→)", "Next camera (→)"],
  "viewer.camera.open": ["ดูภาพ", "View frame"],
  "viewer.camera.free": ["มุมมองอิสระ", "Free view"],
  "viewer.compare": ["เทียบภาพจริงกับโมเดล", "Compare photo and model"],
  "viewer.compare.photo": ["ภาพจริง", "Photo"],
  "viewer.compare.model": ["โมเดล", "Model"],
  "viewer.compare.hint": [
    "ลากเพื่อเทียบภาพจริงกับโมเดล · ←/→ เปลี่ยนกล้อง · Esc มุมมองอิสระ",
    "Drag to compare photo and model · ←/→ camera · Esc free view",
  ],
  "viewer.compare.missing": ["ไม่พบภาพจริงของกล้องนี้", "Photo not found"],
  "viewer.compare.round": [
    "ยังเทียบภาพ 360° หรือ fisheye กับโมเดลไม่ได้ · ←/→ เปลี่ยนกล้อง · Esc มุมมองอิสระ",
    "360° and fisheye photos cannot be compared with the model yet · ←/→ camera · Esc free view",
  ],
} as const satisfies Strings;
