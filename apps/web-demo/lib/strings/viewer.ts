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
} as const satisfies Strings;
