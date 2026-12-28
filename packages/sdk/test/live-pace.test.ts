// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { test } from "node:test";
import { restAfterCopy } from "../../../apps/web-demo/lib/live-pace.ts";

test("the live view gets new splats every few seconds, however long the first copy waited", () => {
  assert.equal(restAfterCopy(20, 400_000), 2000);
  assert.equal(Math.round(restAfterCopy(90, 400_000)), 3000);
  // The shaders of the training were being built for ten seconds.
  assert.equal(restAfterCopy(10_000, 400_000), 4000);
  assert.equal(restAfterCopy(10_000, 0), 4000);
  // Large models cost more to copy, so they are copied less often.
  assert.equal(restAfterCopy(10_000, 6_000_000), 18_000);
});
