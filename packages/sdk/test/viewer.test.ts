// SPDX-License-Identifier: Apache-2.0
// Some cases come from the tests of the PO3DGS desktop app, src/viewer/ (f4d9086); see NOTICE.
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  FIELD_OF_VIEW,
  OrbitCamera,
  axesOf,
  cross,
  distance,
  dot,
  horizonLine,
  normalize,
  photoPose,
  pictureIn,
  project,
  rayThrough,
  rollOf,
  rolled,
  type Vec3,
} from "../src/viewer/camera.ts";
import { pickPoint, positionsOf, robustBounds, wordsOf } from "../src/viewer/cloud.ts";
import { DepthSorter } from "../src/viewer/sort.ts";

function random(seed: number): () => number {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}
const close = (a: Vec3, b: Vec3, within = 1e-6) => assert.ok(distance(a, b) < within, `${a} instead of ${b}`);

// ---- Sorting ---------------------------------------------------------------------------

const orderOf = (points: number[][], forward: Vec3) => {
  const order = new Uint32Array(points.length);
  new DepthSorter().sort(new Float32Array(points.flat()), forward, order);
  return [...order];
};
const depths = (...z: number[]) => z.map((v) => [0, 0, v]);

test("points come far to near, and an outlier does not upset the others", () => {
  assert.deepEqual(orderOf(depths(1, 5, 3, -2), [0, 0, 1]), [1, 2, 0, 3]);
  assert.deepEqual(orderOf(depths(1, 1.001, 1e8, -0.5, -1, 1.001), [0, 0, 1]), [2, 1, 5, 0, 3, 4]);
  assert.deepEqual(orderOf([], [0, 0, 1]), []);
  assert.deepEqual(orderOf([[3, 0, 0], [0, 4, 0]], [1, 0, 0]), [0, 1]);
});

test("many points are each listed once, in order, again and again with one sorter", () => {
  const next = random(5);
  const sorter = new DepthSorter();
  for (const count of [70_000, 1_000, 200_000]) {
    const points = Float32Array.from({ length: count * 3 }, () => (next() - 0.5) * 10 ** (next() * 6 - 2));
    const forward = normalize([next() - 0.5, next() - 0.5, next() - 0.5]);
    const order = new Uint32Array(count);
    sorter.sort(points, forward, order);
    const seen = new Uint8Array(count);
    let last = Infinity;
    for (const i of order) {
      seen[i]++;
      const depth = Math.fround(points[i * 3] * forward[0] + points[i * 3 + 1] * forward[1] + points[i * 3 + 2] * forward[2]);
      assert.ok(depth <= last, `${depth} after ${last}`);
      last = depth;
    }
    assert.ok(seen.every((n) => n === 1));
  }
});

// ---- The packed splats -----------------------------------------------------------------

test("positions are read from packed splats, wherever their bytes start", () => {
  const floats = new Float32Array(16);
  floats.set([1, 2, 3], 0);
  floats.set([-4, 5.5, 6], 8);
  const bytes = new Uint8Array(floats.buffer);
  const shifted = new Uint8Array(65);
  shifted.set(bytes, 1);
  for (const data of [bytes, shifted.subarray(1)]) {
    assert.deepEqual([...positionsOf(wordsOf({ count: 2, step: 0, data }))], [1, 2, 3, -4, 5.5, 6]);
  }
});

test("a few far points do not stretch the box around the scene", () => {
  const next = random(9);
  const points = Float32Array.from({ length: 3000 }, () => next() * 2 - 1);
  points.set([900, -900, 900], 300);
  const box = robustBounds(points, 3)!;
  for (let axis = 0; axis < 3; axis++) {
    assert.ok(box.lo[axis] >= -1 && box.lo[axis] < -0.9 && box.hi[axis] <= 1 && box.hi[axis] > 0.9);
  }
  assert.equal(robustBounds(new Float32Array(0), 3), null);
});

test("a click takes the front surface, not a speck before it nor what cannot be seen", () => {
  const camera = new OrbitCamera({ distance: 10, yaw: 0, pitch: 0 });
  const pose = camera.pose();
  const ahead = (depth: number) => pose.eye.map((v, k) => v + pose.forward[k] * depth);
  const points = new Float32Array([ahead(1), ...Array.from({ length: 10 }, (_, i) => ahead(10 + i * 0.02)), ahead(20)].flat());
  const depthOf = (p: Vec3 | null) => distance(p!, pose.eye);
  const picked = pickPoint(points, 3, pose, 800, 600, 400, 300);
  assert.ok(Math.abs(depthOf(picked) - 10) < 0.3);
  assert.ok(pickPoint(points, 3, pose, 800, 600, 420, 300), "a click 20 pixels beside the points still finds them");
  assert.ok(Math.abs(depthOf(pickPoint(points, 3, pose, 800, 600, 400, 300, (i) => i === 11)) - 20) < 1e-4);
  assert.equal(pickPoint(points, 3, pose, 800, 600, 10, 10), null);
});

// ---- The camera ------------------------------------------------------------------------

test("the target is straight ahead and the scene's up points up", () => {
  for (const up of [[0, -1, 0], [0, 1, 0], [0, 0, 1], normalize([0.3, -0.9, 0.2])] as Vec3[]) {
    const camera = new OrbitCamera({ target: [1, 2, 3], distance: 4, up });
    const pose = camera.pose();
    const [x, y, depth] = project(camera.target, pose, 800, 600)!;
    assert.ok(Math.abs(x - 400) < 1e-6 && Math.abs(y - 300) < 1e-6 && Math.abs(depth - 4) < 1e-9);
    assert.ok(Math.abs(dot(pose.right, up)) < 1e-9 && dot(pose.down, up) < 0);
    // Right, down and forward make a right-handed frame, so nothing is mirrored.
    close(cross(pose.right, pose.down), pose.forward);
  }
});

test("finding the scene's up direction keeps the eye and where it looks", () => {
  const camera = new OrbitCamera({ target: [1, 0, 2], distance: 3, yaw: 2, pitch: 0.3 });
  const level = camera.level(normalize([0.2, -0.95, 0.1]));
  close(level.eye, camera.eye);
  close(level.forward, camera.forward);
  close(camera.level(null).eye, camera.eye);
});

test("looking around keeps the eye, flying moves it, and orbiting keeps the target", () => {
  const camera = new OrbitCamera();
  const looked = camera.look(50, -30);
  close(looked.eye, camera.eye);
  assert.ok(distance(looked.forward, camera.forward) > 0.05);
  assert.ok(Math.abs(distance(looked.fly(2.5, 0, 0).eye, looked.eye) - 2.5) < 1e-9);
  close(camera.orbit(40, 900).target, camera.target);
  assert.ok(camera.orbit(0, 1e6).pitch < Math.PI / 2);
});

test("a dragged point stays under the pointer", () => {
  const camera = new OrbitCamera({ target: [0.5, 0.2, -1], distance: 6 });
  const [x, y] = project(camera.target, camera.pan(37, -12, 600).pose(), 800, 600)!;
  assert.ok(Math.abs(x - 437) < 1e-6 && Math.abs(y - 288) < 1e-6);
});

test("a framed box fits views of any shape", () => {
  const [lo, hi]: Vec3[] = [[-2, -1, -3], [1, 2, 4]];
  for (const [width, height] of [[1600, 900], [390, 800]]) {
    for (const preset of ["iso", "front", "back", "left", "right", "top"] as const) {
      const pose = new OrbitCamera().frame(lo, hi, width / height).preset(preset).pose();
      for (let corner = 0; corner < 8; corner++) {
        const p: Vec3 = [corner & 1 ? lo[0] : hi[0], corner & 2 ? lo[1] : hi[1], corner & 4 ? lo[2] : hi[2]];
        const [x, y] = project(p, pose, width, height)!;
        assert.ok(x >= 0 && x <= width && y >= 0 && y <= height, `${preset}: ${x}, ${y}`);
      }
    }
  }
});

test("a camera's rotation gives the directions of its photo", () => {
  const half = Math.sin(Math.PI / 4);
  // A quarter turn around the y axis, which points down: forward becomes right.
  const { right, down, forward } = axesOf(0, half, 0, half);
  close(forward, [1, 0, 0]);
  close(down, [0, 1, 0]);
  close(right, [0, 0, -1]);
});

test("moving to another view takes the short way round and ends exactly there", () => {
  const from = new OrbitCamera({ yaw: 3, pitch: 0 });
  const to = new OrbitCamera({ yaw: -3, pitch: 0.4, distance: 2, target: [4, 0, 0] });
  assert.ok(Math.abs(from.toward(to, 0.5, "target").yaw - Math.PI) < 0.01);
  assert.equal(from.toward(to, 1, "eye"), to);
  close(from.toward(to, 0, "eye").eye, from.eye);
  close(from.toward(to, 0.5, "eye").eye, [0, 1, 2].map((k) => (from.eye[k] + to.eye[k]) / 2) as unknown as Vec3);
});

test("the horizon is level and lies where level rays fall", () => {
  const camera = new OrbitCamera({ pitch: 0.2 });
  const pose = camera.pose();
  const [x0, y0, x1, y1] = horizonLine(camera.up, pose, 800, 600)!;
  assert.ok(x0 === 0 && x1 === 800 && Math.abs(y0 - y1) < 1e-6 && y0 < 300);
  assert.ok(Math.abs(dot(rayThrough(x0, y0, pose, 800, 600), camera.up)) < 1e-9);
  assert.equal(horizonLine(camera.up, camera.with({ pitch: 1.5707 }).pose(), 800, 600), null);
  assert.ok(Math.abs(camera.fov - FIELD_OF_VIEW) < 1e-12);
});

// ---- Looking through the camera of a photo ---------------------------------------------

/** A camera rolled by 25 degrees and turned, as a hand-held one is. */
const PLACED = (() => {
  const q = [0.12, 0.52, 0.21, 0.82];
  const length = Math.hypot(...q);
  return [1, -2, 0.5, ...q.map((v) => v / length)];
})();

test("the picture of a camera is as large as fits, in the middle of the view", () => {
  // Upright, 9:16, in a wide view and in a narrow one.
  const slope = [0.45, 0.8];
  assert.deepEqual(pictureIn(slope, 1000, 800), { left: 275, top: 0, width: 450, height: 800 });
  const narrow = pictureIn(slope, 360, 800);
  assert.ok(Math.abs(narrow.height - 640) < 1e-9 && narrow.left === 0 && Math.abs(narrow.top - 80) < 1e-9);
});

test("through a camera every point falls where it is in the photo, tilt included", () => {
  const [width, height, focal] = [1080, 1920, 969.67];
  const slope = [width / (2 * focal), height / (2 * focal)];
  const { right, down, forward } = axesOf(PLACED[3], PLACED[4], PLACED[5], PLACED[6]);
  for (const [w, h] of [[1400, 700], [390, 800]]) {
    const picture = pictureIn(slope, w, h);
    const pose = photoPose(PLACED, slope, w / h);
    for (const [u, v, depth] of [[0, 0, 2], [1080, 1920, 5], [540, 960, 1], [200, 1500, 9]]) {
      const ray = [0, 1, 2].map((k) => forward[k] + right[k] * ((u - width / 2) / focal) + down[k] * ((v - height / 2) / focal));
      const point = ray.map((r, k) => PLACED[k] + r * depth) as unknown as Vec3;
      const [x, y] = project(point, pose, w, h)!;
      assert.ok(Math.abs(x - (picture.left + (u / width) * picture.width)) < 1e-6, `${x} across`);
      assert.ok(Math.abs(y - (picture.top + (v / height) * picture.height)) < 1e-6, `${y} down`);
    }
  }
});

test("the upright view tilted by its roll is the view of the camera", () => {
  const pose = photoPose(PLACED, [0.5, 0.5], 1);
  const level = new OrbitCamera().lookAlong(pose.eye, pose.forward).pose();
  const roll = rollOf(pose, level);
  assert.ok(Math.abs(roll) > 0.1);
  const tilted = rolled(level, roll);
  close(tilted.right, pose.right);
  close(tilted.down, pose.down);
  close(tilted.eye, pose.eye);
  assert.equal(rolled(level, 0), level);
});
