import type { Strings } from "./types";

export const resourcesStrings = {
  "resources.title": ["การใช้งานของแอปนี้", "This app's use"],
  "resources.details": ["รายละเอียด", "Details"],
  "resources.unknown": ["ไม่มีข้อมูล", "Not available"],
  "resources.waiting": ["กำลังวัด…", "Measuring…"],
  "resources.cpu": ["{0} จาก {1} คอร์", "{0} of {1} cores"],
  "resources.cpu.only": ["{0} คอร์", "{0} cores"],
  "resources.machine": ["ทั้งเครื่อง: {0}", "Whole computer: {0}"],
  "resources.pressure.nominal": ["สบายๆ", "at ease"],
  "resources.pressure.fair": ["ทำงานพอสมควร", "working"],
  "resources.pressure.serious": ["ทำงานหนัก", "working hard"],
  "resources.pressure.critical": ["เกือบเต็มกำลัง", "at its limit"],
  "resources.gpu": ["มีงานของแอปนี้ {0}% ของเวลา", "Had work from this app {0}% of the time"],
  "resources.gpu.memory": ["หน่วยความจำการ์ดจอ {0}", "{0} of graphics memory"],
  "resources.ram.of": ["{0} จาก {1} ที่เบราว์เซอร์แจ้ง", "{0} of the {1} this browser reports"],
  "resources.ram.only": ["{0} ใช้โดยแอปนี้", "{0} held by this app"],
  "resources.part.trainer": ["เทรนโมเดล", "Training"],
  "resources.part.mapper": ["จัดกล้อง", "Camera placement"],
  "resources.part.script": ["หน้าเว็บ", "This page"],
  "resources.part.photos": ["รูปที่เปิดไว้", "Opened photos"],
  "resources.note": [
    "นับเฉพาะส่วนที่แอปนี้วัดเองได้ เบราว์เซอร์ไม่เปิดเผยการใช้งานของทั้งเครื่อง และอาจแจ้งแรมน้อยกว่าที่มีจริง",
    "Only what this app can measure itself. Browsers do not tell how much the whole computer uses, and may report less memory than there is.",
  ],
} as const satisfies Strings;
