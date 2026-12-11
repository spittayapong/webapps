// The Input section's markup and wiring: the example menu first, then each image followed by its
// mask (MRI then brain mask, histology then tissue mask), each with its summary, then the
// optional inputs; one shared file field for each image, and no image pair.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
const main = readFileSync(new URL("../src/main.js", import.meta.url), "utf8");

test("each image is followed by its mask: example, MRI, brain mask, histology, tissue mask, optional inputs", () => {
  const positions = [
    "exampleControl",
    "mriField", "mriInfo", "clearMri",
    "brainMaskDrop", "brainMaskInfo", "clearBrainMask",
    "histologyField", "histologyInfo", "clearHistology",
    "tissueMaskDrop", "tissueMaskInfo", "cleanslideHint",
    "optionalInputs", "rgbDrop", "sidecarDrop",
  ].map((id) => {
    const index = html.indexOf(`id="${id}"`);
    assert.ok(index >= 0, `#${id} is missing`);
    return index;
  });
  assert.deepEqual(positions, [...positions].sort((a, b) => a - b));
});

test("each image has a summary line and no swap or image pair remains", () => {
  assert.match(html, /<p id="mriInfo" class="nd-file-info"/);
  assert.match(html, /<p id="histologyInfo" class="nd-file-info"/);
  assert.doesNotMatch(html, /imagePair|swap/i);
  assert.doesNotMatch(main, /createImagePair|swap\(/);
});

test("both images come from shared scan fields and the shared example selector", () => {
  assert.match(main, /createFileField\(\{ id: "mriInput", rootId: "mriDrop", kind: "image"/);
  assert.match(main, /createFileField\(\{ id: "histologyInput", rootId: "histologyDrop", kind: "image"/);
  assert.match(main, /createExampleSelector\(\{/);
  assert.doesNotMatch(main, /accept:/);
});

test("the RANSAC sample size sits in Advanced settings with histo2mri's default", () => {
  const advanced = html.slice(html.indexOf('id="advancedSettings"'), html.indexOf("</details>", html.indexOf('id="advancedSettings"')));
  assert.match(advanced, /<input id="ransacSampleSize" type="number" min="3" step="1" value="5"/);
});
