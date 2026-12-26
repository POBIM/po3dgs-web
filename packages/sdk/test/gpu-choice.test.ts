// SPDX-License-Identifier: MIT
import assert from "node:assert/strict";
import { test } from "node:test";
import { cardName, gpuKind, gpuSwitch } from "../src/gpu-choice.ts";

test("the name of the card is found in what WebGL tells", () => {
  assert.equal(cardName("ANGLE (Intel, Intel(R) Iris(R) Xe Graphics (0x0000A7A0) Direct3D11 vs_5_0 ps_5_0, D3D11)"), "Intel(R) Iris(R) Xe Graphics");
  assert.equal(cardName("ANGLE (NVIDIA, NVIDIA GeForce RTX 3060 Laptop GPU (0x00002520) Direct3D11 vs_5_0 ps_5_0, D3D11)"), "NVIDIA GeForce RTX 3060 Laptop GPU");
  assert.equal(cardName("ANGLE (Apple, ANGLE Metal Renderer: Apple M2 Pro, Unspecified Version)"), "Apple M2 Pro");
  assert.equal(cardName("NVIDIA GeForce GTX 980/PCIe/SSE2"), "NVIDIA GeForce GTX 980");
});

test("graphics inside the processor are told from cards", () => {
  const kinds = {
    integrated: [
      "Intel(R) UHD Graphics 630", "Intel(R) Iris(R) Xe Graphics", "Intel(R) Arc(TM) Graphics", "Intel(R) Arc(TM) 140V GPU (16GB)", "Intel gen-12lp",
      "AMD Radeon(TM) Graphics", "AMD Radeon 780M Graphics", "AMD Radeon(TM) 890M Graphics", "AMD Radeon(TM) RX Vega 11 Graphics", "AMD Radeon(TM) Vega 8 Graphics",
    ],
    discrete: [
      "NVIDIA GeForce RTX 3060 Laptop GPU", "Nvidia ampere", "NVIDIA RTX A2000", "Intel(R) Arc(TM) A770 Graphics", "Intel(R) Arc(TM) B580 Graphics", "Intel(R) Arc(TM) A370M Graphics",
      "AMD Radeon RX 6600", "AMD Radeon RX 7900 XTX", "AMD Radeon RX 6700M", "AMD Radeon(TM) RX 7600M XT", "Radeon RX 580 Series", "AMD Radeon Pro W6600", "AMD Radeon RX Vega 64",
    ],
    software: ["Google SwiftShader", "Microsoft Basic Render Driver"],
  };
  for (const [kind, names] of Object.entries(kinds)) for (const name of names) assert.equal(gpuKind(name), kind, name);
  for (const name of ["Amd rdna-2", "Apple M2 Pro", "Qualcomm(R) Adreno(TM) X1-85 GPU", ""]) assert.equal(gpuKind(name), null, name);
});

test("only on Windows the user has to choose the card", () => {
  const windows = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36";
  assert.equal(gpuSwitch(windows)?.flag, "chrome://flags/#force-high-performance-gpu");
  assert.equal(gpuSwitch(`${windows} Edg/143.0.0.0`)?.flag, "edge://flags/#force-high-performance-gpu");
  assert.equal(gpuSwitch("Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:146.0) Gecko/20100101 Firefox/146.0")?.flag, null);
  assert.equal(gpuSwitch("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"), null);
});
