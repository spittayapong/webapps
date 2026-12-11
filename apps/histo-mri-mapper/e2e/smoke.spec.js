// Browser tests against the built app (vite preview, see playwright.config.js): boot, the shared
// shell, the input order, the mounting controls, the export, the hosted examples with their
// failure, retry and cancellation paths, and the browser-agent operation. The examples' files are
// full-resolution NextBrain slides of 165-240 MB; the tests serve small stand-ins at the same URLs
// (see serveExampleFixtures) and never download them.
import { test, expect } from "@playwright/test";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { gunzipSync, gzipSync } from "node:zlib";
import { writeTiffStack } from "@neurodesk/webapp-components/file-io/tiff";
import { parseNiftiVolume } from "@neurodesk/webapp-components/file-io/nifti";
import { syntheticNifti } from "../../../test-utils/nifti-fixture.mjs";
import { mriViewGeometry } from "../src/section-geometry.js";
import { readNpz } from "../src/npz.js";
import { readTransformGrid, sheetSliceSpan } from "../src/result.js";
import { syntheticTransformGrid } from "../test/npz-fixture.mjs";

const examples = JSON.parse(readFileSync(new URL("../examples.json", import.meta.url), "utf8"));
const automation = JSON.parse(readFileSync(new URL("../automation.json", import.meta.url), "utf8"));

const mri = { name: "sub-01_T1w.nii.gz", mimeType: "application/octet-stream", buffer: syntheticNifti() };
const brainMask = { name: "sub-01_desc-brain_mask.nii.gz", mimeType: "application/octet-stream", buffer: syntheticNifti() };
function slide(name, width = 48, height = 32, seed = 0) {
  const data = new Uint8Array(width * height);
  for (let i = 0; i < data.length; i++) data[i] = ((i % width) * 5 + seed) & 255;
  return { name, mimeType: "image/tiff", buffer: Buffer.from(writeTiffStack({ width, height, data })) };
}
const section = slide("sub-01_sample-A_stain-HE_desc-clean_BF.tif");
// A registration result made in code for a synthetic coronal MRI: no run output or lab data.
const runMri = { name: "sub-02_T1w.nii.gz", mimeType: "application/octet-stream", buffer: syntheticNifti({ dims: [24, 28, 20], spacing: [1, 1, 1], value: (i) => (i * 7) % 97 }) };
const runLayout = (() => {
  const volume = parseNiftiVolume(new Uint8Array(gunzipSync(runMri.buffer)).buffer);
  return mriViewGeometry(volume.affine, volume.dims, "coronal");
})();
const npz = (name, options) => ({ name, mimeType: "application/octet-stream", buffer: syntheticTransformGrid(runLayout, options) });
const grid = npz("sub-02_sample-A_stain-HE_transform_grid.npz");
// The same volume stored L, A, I (as NextBrain is) through its sform alone: NiiVue then reorients it,
// so its own voxel indices differ from the stored ones along x and z.
const LAI_AFFINE = [[-1, 0, 0, 23], [0, 1, 0, 0], [0, 0, -1, 19], [0, 0, 0, 1]];
const laiMri = (() => {
  const bytes = Buffer.from(gunzipSync(runMri.buffer));
  bytes.writeInt16LE(0, 252);
  bytes.writeInt16LE(1, 254);
  LAI_AFFINE.slice(0, 3).forEach((row, r) => row.forEach((value, c) => bytes.writeFloatLE(value, 280 + 16 * r + 4 * c)));
  return { name: "sub-03_T1w.nii.gz", mimeType: "application/octet-stream", buffer: gzipSync(bytes) };
})();
// The cutting-axis slices the synthetic sheet spans, as the app computes them.
const gridSpan = async () => sheetSliceSpan(readTransformGrid(await readNpz(grid.buffer)));

// The RGBA pixels of a 2D canvas, or of a PNG screenshot decoded in the page (for the WebGL panel).
const canvasPixels = (page, id) => page.evaluate((id) => {
  const canvas = document.getElementById(id);
  return Array.from(canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data);
}, id);
const screenshotPixels = (page, png) => page.evaluate(async (base64) => {
  const bitmap = await createImageBitmap(await (await fetch(`data:image/png;base64,${base64}`)).blob());
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const context = canvas.getContext("2d");
  context.drawImage(bitmap, 0, 0);
  return { width: bitmap.width, height: bitmap.height, data: Array.from(context.getImageData(0, 0, bitmap.width, bitmap.height).data) };
}, png.toString("base64"));
// The share of a region's pixels that differ from the panel's background (its top-left pixel).
function drawnShare({ width, height, data }, [x0, y0, x1, y1]) {
  const background = data.slice(0, 3);
  let drawn = 0;
  let total = 0;
  for (let y = Math.floor(y0 * height); y < Math.floor(y1 * height); y++) {
    for (let x = Math.floor(x0 * width); x < Math.floor(x1 * width); x++) {
      const i = 4 * (y * width + x);
      total++;
      if ([0, 1, 2].some((k) => Math.abs(data[i + k] - background[k]) > 8)) drawn++;
    }
  }
  return drawn / total;
}
// A colour slide covering the synthetic sheet (canvas 24 × 20 → slide pixels up to about 94 × 78).
const colourSlide = (() => {
  const [width, height] = [84, 100];
  const data = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) data.set([200, 60 + (i % width), 120], 3 * i);
  return { name: "sub-02_sample-A_stain-HE_BF.tif", mimeType: "image/tiff", buffer: Buffer.from(writeTiffStack({ width, height, data, rgb: true })) };
})();
const oldGrid = npz("sub-02_sample-B_stain-HE_transform_grid.npz", { version: 4 });
const tissueMask = slide("sub-01_sample-A_stain-HE_desc-tissue_mask.tif");

async function open(page) {
  await page.goto("/");
  await expect(page.locator("#statusText")).toHaveText("Drag and drop files");
}

async function loadInputs(page) {
  await page.locator("#mriInput").setInputFiles(mri);
  await expect(page.locator("#mriInfo")).toContainText(mri.name, { timeout: 60000 });
  await page.locator("#histologyInput").setInputFiles(section);
  await expect(page.locator("#histologyInfo")).toContainText(section.name, { timeout: 60000 });
  await page.locator("#brainMaskInput").setInputFiles(brainMask);
  await expect(page.locator("#brainMaskInfo")).toContainText(brainMask.name);
  await page.locator("#tissueMaskInput").setInputFiles(tissueMask);
  await expect(page.locator("#tissueMaskInfo")).toContainText(tissueMask.name);
}

async function mount(page, { orientation = "coronal", rotation = "30", flip = "x", pixel = "4" } = {}) {
  await page.locator("#orientation").selectOption(orientation);
  await page.locator("#rotation").fill(rotation);
  await page.locator("#flip").selectOption(flip);
  await page.locator("#pixelSize").fill(pixel);
}

async function downloadText(page, stage) {
  const download = page.waitForEvent("download");
  await page.locator(`#resultList .nd-volume-toggle[data-stage="${stage}"] .nd-download-btn`).click();
  const file = await download;
  return { name: file.suggestedFilename(), text: readFileSync(await file.path(), "utf8") };
}

test("app boots", async ({ page }) => {
  await open(page);
  await expect(page.locator("#viewer")).toBeVisible();
  await expect(page.locator("#runButton")).toBeDisabled();
});

test("shared app bar owns information actions and theme", async ({ page }) => {
  await open(page);
  const bar = page.locator(".nd-app-bar:visible");
  await expect(bar).toHaveCount(1);
  await expect(page.locator("#controls > #aboutBtn")).toBeHidden();
  await bar.getByRole("button", { name: "About", exact: true }).click();
  await expect(page.locator("#infoDialog")).toBeVisible();
  await expect(page.locator("#infoDialog").getByRole("heading", { name: `About ${automation.title}`, exact: true })).toBeVisible();
  await expect(page.locator("#infoDialog")).toContainText("Greedy");
  await page.locator("#infoDialog").getByRole("button", { name: "Close" }).click();
  await bar.locator("[data-neurodesk-theme-toggle]").click();
  await expect(page.locator("html")).toHaveAttribute("data-neurodesk-theme", "light");
});

test("page is cross-origin isolated (COOP/COEP active)", async ({ page }) => {
  await open(page);
  expect(await page.evaluate(() => self.crossOriginIsolated === true)).toBe(true);
});

test("mounting is never defaulted and the mirror indicator follows the flip", async ({ page }) => {
  await open(page);
  await expect(page.locator("#orientation")).toHaveValue("");
  await expect(page.locator("#rotation")).toHaveValue("");
  await expect(page.locator("#flip")).toHaveValue("unset");
  await expect(page.locator("#pixelSize")).toHaveValue("");
  await expect(page.locator("#mirroredValue")).toHaveText("Not set");
  for (const [flip, mirrored] of [["none", "No"], ["x", "Yes"], ["y", "Yes"], ["xy", "No"], ["unset", "Not set"]]) {
    await page.locator("#flip").selectOption(flip);
    await expect(page.locator("#mirroredValue")).toHaveText(mirrored);
  }
  await page.locator("#rotateCcw").click();
  await expect(page.locator("#rotation")).toHaveValue("90");
  await page.locator("#rotateCcw").click();
  await page.locator("#rotateCcw").click();
  await expect(page.locator("#rotation")).toHaveValue("-90");
  await page.locator("#rotateCw").click();
  await expect(page.locator("#rotation")).toHaveValue("180");
});

test("export stays disabled until every input, the pixel size and the mounting are set", async ({ page }) => {
  await open(page);
  await loadInputs(page);
  await expect(page.locator("#runButton")).toBeDisabled();
  await expect(page.locator("#exportMessage")).toBeVisible();
  await mount(page);
  await expect(page.locator("#pixelConfirm")).toBeChecked();
  await expect(page.locator("#runButton")).toBeEnabled();
  await page.locator("#flip").selectOption("unset");
  await expect(page.locator("#runButton")).toBeDisabled();
  await page.locator("#flip").selectOption("none");
  await expect(page.locator("#runButton")).toBeEnabled();
  await page.locator("#pixelConfirm").uncheck();
  await expect(page.locator("#runButton")).toBeDisabled();
  await expect(page.locator("#exportMessage")).toHaveText("Confirm the pixel size.");
});

test("the exported command and sidecar hold exactly what was set", async ({ page }) => {
  await open(page);
  await loadInputs(page);
  await mount(page);
  await page.locator("#runButton").click();
  await expect(page.locator("#statusText")).toHaveText("Command and sidecar ready · mirrored: yes");
  await expect(page.locator("#outputSection")).toHaveAttribute("open", "");
  const command = await downloadText(page, "command");
  expect(command.name).toBe("histo2mri_register.sh");
  expect(command.text).toContain([
    "histo2mri register \\",
    `  --histo ${section.name} \\`,
    `  --histo-mask ${tissueMask.name} \\`,
    `  --mri ${mri.name} \\`,
    `  --mri-mask ${brainMask.name} \\`,
    "  -o out/sub-01_sample-A_stain-HE_desc-clean_BF \\",
    "  --orientation coronal \\",
    "  --histo-pixel-size 4 \\",
    "  --rotation 30 \\",
    "  --flip x \\",
    "  --profile default",
  ].join("\n"));
  const sidecar = await downloadText(page, "sidecar");
  expect(sidecar.name).toBe("sub-01_sample-A_stain-HE_BF.json");
  expect(JSON.parse(sidecar.text)).toEqual({ PixelSize: [4, 4], PixelSizeUnits: "um", SectionOrientation: "coronal", SectionRotation: 30, SectionFlip: "x" });
  await page.locator('#resultList .nd-volume-toggle[data-stage="command"] .nd-view-btn').click();
  await expect(page.locator("#infoDialog .nd-command code")).toContainText("--flip x");
  await page.locator("#infoDialog").getByRole("button", { name: "Close" }).click();
  // Changing an input withdraws the stale export.
  await page.locator("#flip").selectOption("y");
  await expect(page.locator('#resultList .nd-volume-toggle[data-stage="command"]')).toHaveCount(0);
});

test("cleanslide hides the tissue mask, refuses anisotropic pixels and passes the threshold", async ({ page }) => {
  await open(page);
  await page.locator("#mriInput").setInputFiles(mri);
  await expect(page.locator("#mriInfo")).toContainText(mri.name, { timeout: 60000 });
  await page.locator("#histologyInput").setInputFiles(section);
  await expect(page.locator("#histologyInfo")).toContainText(section.name, { timeout: 60000 });
  await page.locator("#brainMaskInput").setInputFiles(brainMask);
  const title = page.locator("#histologyPanelTitle");
  const canvas = page.locator("#histologyPreview");
  await expect(page.locator("#cleanViewField")).toBeHidden();
  await page.locator("#cleanslide").check();
  await expect(page.locator("#tissueMaskDrop")).toBeHidden();
  await expect(page.locator("#thresholdField")).toBeVisible();
  // The cleaning preview needs the pixel size; until then the raw slide is shown.
  await expect(page.locator("#cleanViewField")).toBeVisible();
  await expect(page.locator("#cleanView")).toHaveValue("rgb");
  await expect(title).toHaveText("Cleaning preview needs one pixel size · raw slide shown · rotation, flip not set");
  await mount(page, { pixel: "4 5", flip: "none" });
  await expect(page.locator("#exportMessage")).toContainText("square pixels");
  await expect(page.locator("#runButton")).toBeDisabled();
  await page.locator("#pixelSize").fill("4");
  // Cleaned RGB by default, recomputed as the threshold changes, inverted grey on request.
  await expect(title).toHaveText("Cleaning preview (approx.) · cleaned RGB");
  await expect(canvas).toHaveAttribute("data-clean-threshold", "240");
  await page.locator("#threshold").fill("120");
  await expect(canvas).toHaveAttribute("data-clean-threshold", "120");
  await page.locator("#cleanView").selectOption("raw");
  await expect(title).toHaveText("Histology as mounted");
  await expect(canvas).not.toHaveAttribute("data-clean-threshold");
  await page.waitForTimeout(200);
  const raw = await canvas.screenshot();
  await page.locator("#cleanView").selectOption("grey");
  await expect(title).toHaveText("Cleaning preview (approx.) · inverted grey");
  await page.waitForTimeout(200);
  expect((await canvas.screenshot()).equals(raw)).toBe(false);
  await page.locator("#cleanView").selectOption("rgb");
  await page.locator("#threshold").fill("auto");
  await expect(canvas).toHaveAttribute("data-clean-threshold", /^\d+$/);
  // Unchecking returns to the raw slide at once; checking again brings the preview back.
  await page.locator("#cleanslide").uncheck();
  await expect(title).toHaveText("Histology as mounted");
  await expect(page.locator("#cleanViewField")).toBeHidden();
  await page.locator("#cleanslide").check();
  await expect(title).toHaveText("Cleaning preview (approx.) · cleaned RGB");
  await page.locator("#runButton").click();
  const command = await downloadText(page, "command");
  expect(command.text).not.toContain("--histo-mask");
  expect(command.text).toContain("--flip '' \\\n  --cleanslide \\\n  --cleanslide-background-threshold auto");
});

test("the MRI and the histology have separate shared pickers after the example menu, and no swap", async ({ page }) => {
  await open(page);
  const mriInput = page.locator("#mriDrop input#mriInput");
  const histologyInput = page.locator("#histologyDrop input#histologyInput");
  await expect(mriInput).toHaveAttribute("data-neurodesk-input", "image");
  await expect(histologyInput).toHaveAttribute("data-neurodesk-input", "image");
  await expect(page.locator("#mriDrop label.nd-file")).toBeVisible();
  await expect(page.locator("#histologyDrop label.nd-file")).toBeVisible();
  await expect(page.locator("#swapButton, nd-image-pair")).toHaveCount(0);
  await expect(page.getByRole("button", { name: /swap/i })).toHaveCount(0);
  const options = await page.locator("select[data-neurodesk-example] option").evaluateAll((nodes) => nodes.map((node) => node.value).filter(Boolean));
  expect(options).toEqual(examples.map((example) => example.id));
  await expect(page.locator("#clearMri")).toBeHidden();
  await expect(page.locator("#clearHistology")).toBeHidden();
  await expect(page.locator("#clearBrainMask")).toBeHidden();
});

test("each image is followed by its mask: example, MRI, brain mask, histology, tissue mask, optional inputs", async ({ page }) => {
  await open(page);
  const ids = ["mriDrop", "brainMaskDrop", "histologyDrop", "tissueMaskDrop", "optionalInputs"];
  // Document order, starting from the example menu.
  const order = await page.evaluate((ids) => {
    const nodes = [document.querySelector("select[data-neurodesk-example]"), ...ids.map((id) => document.getElementById(id))];
    return nodes.slice(1).map((node, index) => Boolean(nodes[index].compareDocumentPosition(node) & Node.DOCUMENT_POSITION_FOLLOWING));
  }, ids);
  expect(order).toEqual(ids.map(() => true));
  // On screen, top to bottom in the same order.
  const tops = [];
  for (const id of ["exampleControl", ...ids]) tops.push((await page.locator(`#${id}`).boundingBox()).y);
  expect(tops).toEqual([...tops].sort((a, b) => a - b));
  // Brain mask right under the MRI field, tissue mask right under the histology field.
  const next = (id) => page.evaluate((id) => document.getElementById(id).closest(".nd-field").nextElementSibling?.id ?? null, id);
  expect(await next("mriDrop")).toBe("brainMaskGroup");
  expect(await next("brainMaskDrop")).toBe("histologyGroup");
  expect(await next("histologyDrop")).toBe("tissueMaskGroup");
  // A loaded brain mask can be removed on its own.
  await page.locator("#brainMaskInput").setInputFiles(brainMask);
  await expect(page.locator("#brainMaskInfo")).toContainText(brainMask.name);
  await page.locator("#clearBrainMask").click();
  await expect(page.locator("#brainMaskInfo")).toBeHidden();
  await expect(page.locator("#clearBrainMask")).toBeHidden();
  await expect(page.locator("#statusText")).toHaveText("Brain mask removed");
});

test("the brain mask is checked and exported but never drawn: the 3D panel shows the MRI alone", async ({ page }) => {
  await open(page);
  await page.locator("#mriInput").setInputFiles(mri);
  await expect(page.locator("#mriInfo")).toContainText(mri.name, { timeout: 60000 });
  await page.waitForTimeout(500);
  const before = await page.locator("#gl1").screenshot();
  await page.locator("#brainMaskInput").setInputFiles(brainMask);
  await expect(page.locator("#brainMaskInfo")).toContainText(brainMask.name);
  await expect(page.locator("#statusText")).toHaveText(`${brainMask.name} loaded`);
  await page.waitForTimeout(500);
  const after = await page.locator("#gl1").screenshot();
  expect(after.equals(before)).toBe(true);
  // With no histology overlay the opacity slider waits for one, at full opacity.
  await expect(page.locator('[data-nd-control="overlayOpacityValue"]')).toHaveText("100%");
});

test("files chosen on either field go to the input they belong to", async ({ page }) => {
  await open(page);
  await page.locator("#mriInput").setInputFiles([mri, section]);
  await expect(page.locator("#mriInfo")).toContainText(mri.name, { timeout: 60000 });
  await expect(page.locator("#mriInfo")).toContainText("mm");
  await expect(page.locator("#histologyInfo")).toContainText(section.name, { timeout: 60000 });
  await expect(page.locator("#histologyInfo")).toContainText("48×32 · TIFF");
  await page.locator("#histologyInput").setInputFiles(brainMask);
  await expect(page.locator("#mriInfo")).toContainText(brainMask.name, { timeout: 60000 });
  await expect(page.locator("#histologyInfo")).toContainText(section.name);
  await page.locator("#mriInput").setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("x") });
  await expect(page.locator("#statusText")).toContainText("choose the MRI as a NIfTI file");
  await expect(page.locator("#mriInfo")).toContainText(brainMask.name);
});

test("each field clears on its own and the export waits for it again", async ({ page }) => {
  await open(page);
  await loadInputs(page);
  await mount(page);
  await expect(page.locator("#runButton")).toBeEnabled();
  await page.locator("#clearHistology").click();
  await expect(page.locator("#histologyInfo")).toBeHidden();
  await expect(page.locator("#clearHistology")).toBeHidden();
  await expect(page.locator("#mriInfo")).toContainText(mri.name);
  await expect(page.locator("#runButton")).toBeDisabled();
  await page.locator("#histologyInput").setInputFiles(section);
  await expect(page.locator("#histologyInfo")).toContainText(section.name, { timeout: 60000 });
  await expect(page.locator("#runButton")).toBeEnabled();
  await page.locator("#clearMri").click();
  await expect(page.locator("#mriInfo")).toBeHidden();
  await expect(page.locator("#sliceIndex")).toBeDisabled();
  await expect(page.locator("#runButton")).toBeDisabled();
});

test("the Slice slider and the 3D crosshair follow each other on an MRI stored L, A, I", async ({ page }) => {
  test.setTimeout(60000);
  await open(page);
  await page.locator("#mriInput").setInputFiles(laiMri);
  await expect(page.locator("#mriInfo")).toContainText(laiMri.name, { timeout: 60000 });
  await page.locator("#orientation").selectOption("axial");
  const layout = mriViewGeometry(LAI_AFFINE, [24, 28, 20], "axial");
  const depth = layout.size[2];
  const slider = page.locator("#sliceIndex");
  await expect(slider).toBeEnabled();
  await expect(slider).toHaveAttribute("max", String(depth - 1));
  // The slider moves the 2D MRI slice and the 3D crosshair.
  await page.waitForTimeout(500);
  const slice = await canvasPixels(page, "mriSlice");
  const location = (await page.locator("#location").textContent()) ?? "";
  await slider.fill("2");
  await expect(page.locator("#sliceLabel")).toHaveText(`3 of ${depth} · increasing toward ${layout.viewAxes[2]}`);
  await expect(page.locator("#location")).not.toHaveText(location);
  await page.waitForTimeout(300);
  expect(await canvasPixels(page, "mriSlice")).not.toEqual(slice);
  // A click on the axial tile moves the crosshair within the cutting plane: the slice stays.
  await page.locator("#viewer .nd-view-tab", { hasText: "Axial" }).click();
  await page.waitForTimeout(500);
  const box = await page.locator("#gl1").boundingBox();
  const moved = (await page.locator("#location").textContent()) ?? "";
  await page.mouse.click(box.x + box.width * 0.45, box.y + box.height * 0.4);
  await expect(page.locator("#location")).not.toHaveText(moved);
  await page.waitForTimeout(300);
  await expect(slider).toHaveValue("2");
  // On the sagittal tile superior is up, and the axial slices increase toward S: a click higher
  // up lands on a higher slice, and the 2D MRI slice follows.
  await page.locator("#viewer .nd-view-tab", { hasText: "Sagittal" }).click();
  await page.waitForTimeout(500);
  const picked = [];
  for (const fraction of [0.35, 0.65]) {
    await page.mouse.click(box.x + box.width / 2, box.y + box.height * fraction);
    await page.waitForTimeout(300);
    const value = Number(await slider.inputValue());
    picked.push(value);
    await expect(page.locator("#sliceLabel")).toHaveText(`${value + 1} of ${depth} · increasing toward S`);
  }
  expect(layout.viewAxes[2]).toBe("S");
  expect(picked[0]).toBeGreaterThan(picked[1]);
  expect(picked[1]).not.toBe(2);
});

test("the browser-agent operation exports the command", async ({ page }) => {
  await open(page);
  const report = await page.evaluate(async ({ files, parameters }) => {
    const toFile = ({ name, bytes }) => new File([new Uint8Array(bytes)], name);
    const automation = globalThis.neurodeskAutomation;
    const transfer = document.querySelector("#neurodesk-input-transfer");
    const adopt = async (role, record) => {
      const data = new DataTransfer();
      data.items.add(toFile(record));
      transfer.files = data.files;
      await automation.dispatch("adopt", { role });
    };
    for (const [role, record] of Object.entries(files)) await adopt(role, record);
    await automation.dispatch("start", { parameters });
    for (let i = 0; i < 600; i++) {
      const snapshot = await automation.dispatch("snapshot");
      if (snapshot.state === "succeeded" || snapshot.state === "failed") return snapshot;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    return null;
  }, {
    files: Object.fromEntries(Object.entries({ mri, section, brainMask, tissueMask }).map(([role, file]) => [role, { name: file.name, bytes: [...file.buffer] }])),
    parameters: { orientation: "axial", rotation: -90, flip: "xy", pixelSizeUm: [0.5] },
  });
  expect(report?.state).toBe("succeeded");
  expect(Object.keys(report.report.artifacts).sort()).toEqual(["command", "sidecar"]);
  expect(report.report.provenance.argv).toContain("--orientation");
  expect(report.report.provenance.sidecar.SectionFlip).toBe("xy");
});

// Small stand-ins for one example's files, at its URLs: an MRI and a brain mask on one grid, a
// slide and the example's sidecar values. The page verifies every download against the SHA-256 and
// size examples.json pins, which the built bundle carries, so the bundle is served with the
// stand-ins' checksums in their place. Nothing else in the page changes. Each example's stand-ins
// differ, since the page's verified-download cache is keyed by checksum.
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
const FIXTURE_DIMS = [12, 14, 10];
function exampleFixtures(example) {
  const threshold = Number(example.automation.parameters.backgroundThreshold);
  const bytesFor = {
    mri: () => syntheticNifti({ dims: FIXTURE_DIMS, spacing: [1, 1, 1], value: (i) => (i * 13 + threshold) % 101 }),
    "brain-mask": () => syntheticNifti({ dims: FIXTURE_DIMS, spacing: [1, 1, 1], value: (i) => ((i + threshold) % 3 ? 1 : 0) }),
    section: () => slide("section.tif", 40, 30, threshold).buffer,
    sidecar: () => Buffer.from(JSON.stringify({ PixelSize: [4.0, 4.0], PixelSizeUnits: "um", SectionOrientation: "coronal", SectionRotation: 0, SectionFlip: "x", BodyPart: "BRAIN", BackgroundThreshold: threshold }, null, 2)),
  };
  return example.files.map((file) => ({ ...file, buffer: bytesFor[file.role]() }));
}

async function serveExampleFixtures(page, list = examples) {
  const files = list.flatMap(exampleFixtures);
  let patched = 0;
  await page.route(/\/assets\/index-[^/]+\.js$/, async (route) => {
    const response = await route.fetch();
    let body = await response.text();
    for (const file of files) {
      const pinned = `sha256:"${file.sha256}",bytes:${file.bytes}`;
      if (!body.includes(pinned)) continue;
      body = body.replace(pinned, `sha256:"${sha256(file.buffer)}",bytes:${file.buffer.length}`);
      patched++;
    }
    await route.fulfill({ response, body });
  });
  for (const file of files) {
    await page.route(file.url, (route) => route.fulfill({ status: 200, body: file.buffer, headers: { "content-type": "application/octet-stream", "access-control-allow-origin": "*" } }));
  }
  return { files, patched: () => patched };
}

async function pickExample(page, id) {
  const picker = page.getByRole("combobox", { name: "Input", exact: true });
  await picker.selectOption(id);
  await expect(page.locator("[data-neurodesk-examples]")).toHaveAttribute("data-example-state", "ready", { timeout: 60000 });
}

test.describe("examples", () => {
  // The example service worker answers repeat downloads itself, past page.route.
  test.use({ serviceWorkers: "block" });

  for (const example of examples) {
    test(`example ${example.id} loads the whole case and its sidecar, ready for --cleanslide`, async ({ page }) => {
      const served = await serveExampleFixtures(page);
      await open(page);
      expect(served.patched()).toBe(examples.flatMap((item) => item.files).length);
      await pickExample(page, example.id);
      const name = (role) => example.files.find((file) => file.role === role).name;
      const threshold = example.automation.parameters.backgroundThreshold;
      await expect(page.locator("#mriInfo")).toContainText(`${name("mri")} · ${FIXTURE_DIMS.join("×")}`);
      await expect(page.locator("#brainMaskInfo")).toContainText(name("brain-mask"));
      await expect(page.locator("#clearBrainMask")).toBeVisible();
      await expect(page.locator("#histologyInfo")).toContainText(`${name("section")} · 40×30 · TIFF`);
      await expect(page.locator("#sidecarInfo")).toContainText(name("sidecar"));
      // The sidecar fills the mounting, the pixel size (still to be confirmed) and the threshold.
      await expect(page.locator("#orientation")).toHaveValue("coronal");
      await expect(page.locator("#rotation")).toHaveValue("0");
      await expect(page.locator("#flip")).toHaveValue("x");
      await expect(page.locator("#mirroredValue")).toHaveText("Yes");
      await expect(page.locator("#pixelSize")).toHaveValue("4");
      await expect(page.locator("#pixelSource")).toContainText("BIDS sidecar");
      await expect(page.locator("#pixelConfirm")).not.toBeChecked();
      // A raw slide without a tissue mask: cleanslide is on and the example's RANSAC size is 3.
      await expect(page.locator("#cleanslide")).toBeChecked();
      await expect(page.locator("#threshold")).toHaveValue(threshold);
      await expect(page.locator("#ransacSampleSize")).toHaveValue("3");
      await expect(page.locator("#tissueMaskDrop")).toBeHidden();
      await expect(page.locator("#cleanslideHint")).toBeVisible();
      await expect(page.locator("#exportMessage")).toHaveText("Confirm the pixel size.");
      await expect(page.locator("#runButton")).toBeDisabled();
      await page.locator("#pixelConfirm").check();
      await expect(page.locator("#runButton")).toBeEnabled();
      await page.locator("#runButton").click();
      const command = await downloadText(page, "command");
      expect(command.text).toContain([
        "histo2mri register \\",
        `  --histo ${name("section")} \\`,
        `  --mri ${name("mri")} \\`,
        `  --mri-mask ${name("brain-mask")} \\`,
        `  -o out/${name("section").replace(/\.tif$/, "")} \\`,
        "  --orientation coronal \\",
        "  --histo-pixel-size 4 \\",
        "  --rotation 0 \\",
        "  --flip x \\",
        "  --cleanslide \\",
        `  --cleanslide-background-threshold ${threshold} \\`,
        "  --profile default \\",
        "  --ransac-sample-size 3",
      ].join("\n"));
      const sidecar = await downloadText(page, "sidecar");
      expect(sidecar.name).toBe(name("sidecar"));
      expect(JSON.parse(sidecar.text)).toEqual({ PixelSize: [4, 4], PixelSizeUnits: "um", SectionOrientation: "coronal", SectionRotation: 0, SectionFlip: "x", BodyPart: "BRAIN", BackgroundThreshold: Number(threshold) });
    });
  }

  test("switching examples, or loading one over a case of your own, carries nothing over", async ({ page }) => {
    test.setTimeout(120000);
    expect(examples.length).toBeGreaterThanOrEqual(2);
    const [first, second] = examples;
    await serveExampleFixtures(page);
    await open(page);
    // A case of your own with everything an example does not have: a tissue mask, an RGB slide,
    // a result grid, a profile and a typed threshold.
    await loadInputs(page);
    await mount(page);
    await page.locator("#optionalInputs > summary").click();
    await page.locator("#rgbInput").setInputFiles(slide("sub-01_rgb.tif"));
    await expect(page.locator("#rgbInfo")).toContainText("sub-01_rgb.tif");
    await page.locator("#resultInput").setInputFiles(grid);
    await expect(page.locator("#resultInfo")).toContainText(grid.name, { timeout: 60000 });
    await page.locator("#cleanslide").check();
    await page.locator("#threshold").fill("201");
    await page.locator("#advancedSettings > summary").click();
    await page.locator("#profile").selectOption("he-cblock");
    await page.locator("#ransacSampleSize").fill("4");
    await page.locator("#cleanslide").uncheck();
    await page.locator("#runButton").click();
    await expect(page.locator('#resultList .nd-volume-toggle[data-stage="command"]')).toHaveCount(1);

    await pickExample(page, first.id);
    const check = async (example) => {
      const name = (role) => example.files.find((file) => file.role === role).name;
      await expect(page.locator("#mriInfo")).toContainText(name("mri"));
      await expect(page.locator("#brainMaskInfo")).toContainText(name("brain-mask"));
      await expect(page.locator("#histologyInfo")).toContainText(name("section"));
      await expect(page.locator("#sidecarInfo")).toHaveText(name("sidecar"));
      await expect(page.locator("#threshold")).toHaveValue(example.automation.parameters.backgroundThreshold);
      await expect(page.locator("#profile")).toHaveValue("default");
      await expect(page.locator("#ransacSampleSize")).toHaveValue("3");
      await expect(page.locator("#rotation")).toHaveValue("0");
      await expect(page.locator("#flip")).toHaveValue("x");
      await expect(page.locator("#pixelConfirm")).not.toBeChecked();
      // No result, no export, no RGB slide and no tissue mask from before.
      await expect(page.locator("#resultInfo")).toBeHidden();
      await expect(page.locator("#resultControls")).toBeHidden();
      await expect(page.locator("#mriPanelTitle")).toHaveText("MRI coronal slice");
      await expect(page.locator("#resultList .nd-volume-toggle")).toHaveCount(0);
      await expect(page.locator("#rgbInfo")).toBeHidden();
      await page.locator("#cleanslide").uncheck();
      await expect(page.locator("#tissueMaskInfo")).toBeHidden();
      await expect(page.locator("#exportMessage")).toContainText("Load the tissue mask");
      await page.locator("#cleanslide").check();
    };
    await check(first);
    // A changed mounting and threshold do not survive the next example either.
    await page.locator("#rotation").fill("45");
    await page.locator("#flip").selectOption("y");
    await page.locator("#threshold").fill("199");
    await pickExample(page, second.id);
    await check(second);
    await pickExample(page, first.id);
    await check(first);
  });

  test("a failed example download can be retried", async ({ page }) => {
    const example = examples[0];
    await serveExampleFixtures(page);
    // A 404 is permanent, so the shared downloader does not retry it on its own.
    let failing = true;
    let failures = 0;
    await page.route(example.files[0].url, (route) => {
      if (!failing) return route.fallback();
      failures++;
      return route.fulfill({ status: 404, body: "", headers: { "access-control-allow-origin": "*" } });
    });
    await open(page);
    const picker = page.getByRole("combobox", { name: "Input", exact: true });
    await picker.selectOption(example.id);
    await expect(page.locator("[data-neurodesk-examples]")).toHaveAttribute("data-example-state", "error", { timeout: 60000 });
    await expect(page.locator("#runButton")).toBeDisabled();
    await expect(picker).toBeEnabled();
    expect(failures).toBeGreaterThan(0);
    failing = false;
    await pickExample(page, example.id);
    await expect(page.locator("#mriInfo")).toContainText(FIXTURE_DIMS.join("×"));
  });

  test("a failed download keeps the case already loaded", async ({ page }) => {
    const [first, second] = examples;
    await serveExampleFixtures(page);
    await page.route(second.files[2].url, (route) => route.fulfill({ status: 404, body: "", headers: { "access-control-allow-origin": "*" } }));
    await open(page);
    await pickExample(page, first.id);
    await page.getByRole("combobox", { name: "Input", exact: true }).selectOption(second.id);
    await expect(page.locator("[data-neurodesk-examples]")).toHaveAttribute("data-example-state", "error", { timeout: 60000 });
    await expect(page.locator("#mriInfo")).toContainText(first.files[0].name);
    await expect(page.locator("#sidecarInfo")).toHaveText(first.files[3].name);
  });

  test("cancelling an example download permits a retry", async ({ page }) => {
    const example = examples[0];
    await serveExampleFixtures(page);
    let release;
    const held = new Promise((resolve) => { release = resolve; });
    await page.route(example.files[0].url, async (route) => {
      await held;
      await route.fallback().catch(() => {});
    });
    await open(page);
    const picker = page.getByRole("combobox", { name: "Input", exact: true });
    await picker.selectOption(example.id);
    await page.getByRole("button", { name: "Cancel example download", exact: true }).click();
    release();
    await expect(page.locator("[data-neurodesk-examples]")).toHaveAttribute("data-example-state", "cancelled");
    await expect(page.locator("#mriInfo")).toBeHidden();
    await expect(picker).toBeEnabled();
    await page.unroute(example.files[0].url);
    await serveExampleFixtures(page);
    await pickExample(page, example.id);
  });
});

test.describe("registration result", () => {
  async function downloadBytes(page, stage) {
    const download = page.waitForEvent("download");
    await page.locator(`#resultList .nd-volume-toggle[data-stage="${stage}"] .nd-download-btn`).click();
    const file = await download;
    return { name: file.suggestedFilename(), bytes: readFileSync(await file.path()) };
  }

  test("a version-5 grid shows the registered sheet, the 3D overlay and its download, then goes", async ({ page }) => {
    test.setTimeout(120000);
    await open(page);
    await expect(page.locator("#resultSection")).not.toHaveAttribute("open", "");
    await expect(page.locator("#resultControls")).toBeHidden();
    const input = page.locator("#resultDrop input#resultInput");
    await expect(input).toHaveAttribute("data-neurodesk-input", "metadata");
    expect(await input.getAttribute("accept")).toBeNull();
    // The sheet alone: the 2D view works, and the 3D overlay waits for the run's MRI.
    await input.setInputFiles(grid);
    await expect(page.locator("#resultInfo")).toContainText(`${grid.name} · v5 · coronal`, { timeout: 60000 });
    await expect(page.locator("#resultSection")).toHaveAttribute("open", "");
    await expect(page.locator("#resultMessage")).toHaveText("Load the run's MRI (sub-01_T1w.nii.gz) to see it in 3D.");
    await expect(page.locator("#emptyState")).toBeHidden();
    // The sheet view opens on the checkerboard; the histology weight only belongs to blend.
    await expect(page.locator("#sheetMode")).toHaveValue("checkerboard");
    await expect(page.locator("#mriPanelTitle")).toHaveText("Registered sheet · Checkerboard");
    await expect(page.locator("#histologyPanelTitle")).toHaveText("Histology on the sheet");
    await expect(page.locator("#sheetWeight")).toBeHidden();
    // The right panel already shows the histology on the sheet, so the left one offers the rest.
    await expect(page.locator("#sheetMode option")).toHaveText(["Checkerboard", "Blend", "MRI"]);
    await expect(page.locator("#overlayMode")).toHaveCount(0);
    // There is no 3D overlay style: the overlay is always solid. The tile size sits right under
    // Sheet view and is enabled with the checkerboard view only.
    await expect(page.locator("#overlayStyle")).toHaveCount(0);
    expect(await page.evaluate(() => document.querySelector("#sheetMode").closest(".nd-field").nextElementSibling?.id)).toBe("checkerTileField");
    for (const [mode, label] of [["blend", "Blend"], ["mri", "MRI"], ["checkerboard", "Checkerboard"]]) {
      await page.locator("#sheetMode").selectOption(mode);
      await expect(page.locator("#mriPanelTitle")).toHaveText(`Registered sheet · ${label}`);
      await expect(page.locator("#sheetWeight")).toBeVisible({ visible: mode === "blend" });
      await expect(page.locator("#checkerTile")).toBeVisible();
      if (mode === "checkerboard") await expect(page.locator("#checkerTile")).toBeEnabled();
      else await expect(page.locator("#checkerTile")).toBeDisabled();
    }
    // The 2D checkerboard uses the tile size (24 px by default, one tile over the whole 24 × 20
    // synthetic sheet) and follows the slider down to 4 px tiles, which split it.
    await expect(page.locator("#sheetMode")).toHaveValue("checkerboard");
    await expect(page.locator("#checkerTileValue")).toHaveText("24 px");
    await page.waitForTimeout(200);
    const coarseBoard = await page.locator("#mriSlice").screenshot();
    await page.locator("#checkerTile").fill("4");
    await expect(page.locator("#checkerTileValue")).toHaveText("4 px");
    await page.waitForTimeout(200);
    expect((await page.locator("#mriSlice").screenshot()).equals(coarseBoard)).toBe(false);
    await page.locator("#checkerTile").fill("24");
    // Every sheet view is masked to valid_surf: the MRI view is black off the tissue, and blend at
    // weight 0 is that same masked MRI, pixel for pixel.
    await page.locator("#sheetMode").selectOption("mri");
    await page.waitForTimeout(200);
    const mriOnly = await canvasPixels(page, "mriSlice");
    await page.locator("#sheetMode").selectOption("blend");
    await page.locator("#sheetWeight").fill("0");
    await page.waitForTimeout(200);
    const blendZero = await canvasPixels(page, "mriSlice");
    expect(blendZero).toEqual(mriOnly);
    let black = 0;
    let lit = 0;
    for (let i = 0; i < mriOnly.length; i += 4) {
      if (mriOnly[i + 3] !== 255) continue;
      if ([0, 1, 2].every((k) => mriOnly[i + k] === 0)) black++;
      else lit++;
    }
    expect(black).toBeGreaterThan(0);
    expect(lit).toBeGreaterThan(0);
    await page.locator("#sheetWeight").fill("0.8");
    await expect(page.locator("#sheetWeightValue")).toHaveText("80%");
    await expect(page.locator('#overlayColour option[value="stain"]')).toBeDisabled();
    // Inverted greyscale is a Colour option, not a separate checkbox; it redraws the sheet.
    await expect(page.locator("#invertHistology")).toHaveCount(0);
    await expect(page.locator("#overlayColour option")).toHaveText(["Greyscale", "Inverted greyscale", "Stain colour"]);
    expect(await page.locator("#overlayColour option").evaluateAll((options) => options.map((o) => o.value))).toEqual(["grey", "grey-inverted", "stain"]);
    await expect(page.locator("#overlayColour")).toHaveValue("grey");
    const greySheet = await canvasPixels(page, "histologyPreview");
    await page.locator("#overlayColour").selectOption("grey-inverted");
    await page.waitForTimeout(200);
    const invertedSheet = await canvasPixels(page, "histologyPreview");
    expect(invertedSheet).not.toEqual(greySheet);
    await page.locator("#overlayColour").selectOption("grey");
    await page.waitForTimeout(200);
    expect(await canvasPixels(page, "histologyPreview")).toEqual(greySheet);
    await page.locator("#panelView").selectOption("mounting");
    await expect(page.locator("#mriPanelTitle")).toHaveText("MRI slice");
    await page.locator("#panelView").selectOption("sheet");
    await expect(page.locator("#mriPanelTitle")).toHaveText("Registered sheet · Blend");
    // The run's MRI: the overlay is written on its grid and listed under Output.
    await page.locator("#mriInput").setInputFiles(runMri);
    await expect(page.locator("#mriInfo")).toContainText(runMri.name, { timeout: 60000 });
    const row = page.locator('#resultList .nd-volume-toggle[data-stage="overlay"]');
    await expect(row).toContainText("Histology in MRI space", { timeout: 60000 });
    await expect(page.locator("#resultMessage")).toBeHidden();
    await expect(page.locator("#outputSection")).toHaveAttribute("open", "");
    // The toolbar's opacity now drives the histology overlay, shown at full opacity.
    await expect(page.locator('[data-nd-control="overlayOpacityValue"]')).toHaveText("100%");
    const sheet = await downloadBytes(page, "overlay");
    expect(sheet.name).toBe("sub-01_sample-A_stain-HE_desc-histologySheetGrey_rgba.nii");
    // RGBA32 on the MRI's whole grid, with the MRI's own geometry header.
    const mriHeader = gunzipSync(runMri.buffer).subarray(0, 352);
    expect(sheet.bytes.readInt16LE(70)).toBe(2304);
    expect([0, 1, 2].map((i) => sheet.bytes.readInt16LE(42 + 2 * i))).toEqual([24, 28, 20]);
    expect(sheet.bytes.subarray(252, 344).equals(mriHeader.subarray(252, 344))).toBe(true);
    expect(sheet.bytes.length).toBe(352 + 4 * 24 * 28 * 20);
    // The overlay is drawn: hiding it changes the 3D panel, showing it restores it.
    await page.waitForTimeout(500);
    const shown = await page.locator("#gl1").screenshot();
    await row.locator(".nd-result-visibility input").uncheck();
    await page.waitForTimeout(500);
    const hidden = await page.locator("#gl1").screenshot();
    expect(shown.equals(hidden)).toBe(false);
    await row.locator(".nd-result-visibility input").check();
    // The Slice slider stays live on the registered sheet: it steps the 3D panel through the run's
    // coronal cutting axis, opened on the sheet's centre slice, and names the slices it spans.
    const span = await gridSpan();
    const depth = runLayout.size[2];
    const slider = page.locator("#sliceIndex");
    await expect(page.locator("#panelView")).toHaveValue("sheet");
    await expect(slider).toBeEnabled();
    await expect(slider).toHaveAttribute("max", String(depth - 1));
    await expect(slider).toHaveValue(String(Math.round(span.centre)));
    await expect(page.locator("#sliceLabel")).toHaveText(`${Math.round(span.centre) + 1} of ${depth} · sheet ${span.min + 1}–${span.max + 1} · toward ${runLayout.viewAxes[2]}`);
    await page.waitForTimeout(500);
    const sheetBeforeSlice = await canvasPixels(page, "mriSlice");
    const histologyBeforeSlice = await canvasPixels(page, "histologyPreview");
    const volumeBeforeSlice = await page.locator("#gl1").screenshot();
    const locationBeforeSlice = await page.locator("#location").textContent();
    const nextSlice = Math.round(span.centre) > 3 ? 2 : depth - 3;
    await slider.fill(String(nextSlice));
    await expect(page.locator("#sliceLabel")).toHaveText(`${nextSlice + 1} of ${depth} · sheet ${span.min + 1}–${span.max + 1} · toward ${runLayout.viewAxes[2]}`);
    await expect(page.locator("#location")).not.toHaveText(locationBeforeSlice ?? "");
    await page.waitForTimeout(500);
    expect((await page.locator("#gl1").screenshot()).equals(volumeBeforeSlice)).toBe(false);
    // The 2D registered sheet does not move with the slider.
    expect(await canvasPixels(page, "mriSlice")).toEqual(sheetBeforeSlice);
    expect(await canvasPixels(page, "histologyPreview")).toEqual(histologyBeforeSlice);
    // View on the overlay row brings the slider and the crosshair back to the sheet's centre.
    await row.locator(".nd-view-btn").click();
    await expect(slider).toHaveValue(String(Math.round(span.centre)));
    // A crosshair moved in the 3D panel moves the slider: on the axial tile the cutting (A-P)
    // axis runs up the screen, so clicks above and below the centre land on different slices.
    await page.locator("#viewer .nd-view-tab", { hasText: "Axial" }).click();
    await page.waitForTimeout(500);
    const box = await page.locator("#gl1").boundingBox();
    const clickedSlices = [];
    for (const fraction of [0.35, 0.65]) {
      await page.mouse.click(box.x + box.width / 2, box.y + box.height * fraction);
      await page.waitForTimeout(300);
      const value = Number(await slider.inputValue());
      clickedSlices.push(value);
      await expect(page.locator("#sliceLabel")).toHaveText(new RegExp(`^${value + 1} of ${depth} · sheet `));
    }
    expect(clickedSlices[0]).not.toBe(clickedSlices[1]);
    expect(await canvasPixels(page, "mriSlice")).toEqual(sheetBeforeSlice);
    await page.locator("#viewer .nd-view-tab", { hasText: "Multiplanar" }).click();
    await page.waitForTimeout(300);
    // The view tabs: Multiplanar is a 2 × 2 grid whose fourth tile is the 3D render; 3D fills the panel.
    const tabs = page.locator("#viewer .nd-view-tab");
    await expect(tabs).toHaveText(["Multiplanar", "Axial", "Coronal", "Sagittal", "3D"]);
    await expect(tabs.filter({ hasText: "Multiplanar" })).toHaveAttribute("aria-pressed", "true");
    await page.waitForTimeout(500);
    const multiplanar = await screenshotPixels(page, await page.locator("#gl1").screenshot());
    expect(drawnShare(multiplanar, [0.5, 0.5, 1, 1])).toBeGreaterThan(0.05);
    await page.locator("#viewer .nd-view-tab", { hasText: "Axial" }).click();
    await page.waitForTimeout(500);
    const axialPng = await page.locator("#gl1").screenshot();
    const axial = await screenshotPixels(page, axialPng);
    await page.locator("#viewer .nd-view-tab", { hasText: "3D" }).click();
    await expect(tabs.filter({ hasText: "3D" })).toHaveAttribute("aria-pressed", "true");
    await page.waitForTimeout(500);
    const render = await page.locator("#gl1").screenshot();
    expect(drawnShare(await screenshotPixels(page, render), [0, 0, 1, 1])).toBeGreaterThan(0.05);
    expect(drawnShare(axial, [0, 0, 1, 1])).toBeGreaterThan(0.05);
    expect(render.equals(axialPng)).toBe(false);
    await page.locator("#viewer .nd-view-tab", { hasText: "Multiplanar" }).click();
    await page.waitForTimeout(500);
    expect(drawnShare(await screenshotPixels(page, await page.locator("#gl1").screenshot()), [0.5, 0.5, 1, 1])).toBeGreaterThan(0.05);
    // The 3D overlay is always solid: the checkerboard sheet view and its tile size only change
    // the 2D sheet, never the overlay file.
    await page.locator("#sheetMode").selectOption("checkerboard");
    await expect(page.locator("#checkerTile")).toBeEnabled();
    const sheetBefore = await canvasPixels(page, "mriSlice");
    await page.locator("#checkerTile").fill("4");
    await expect(page.locator("#checkerTileValue")).toHaveText("4 px");
    await page.waitForTimeout(500);
    expect(await canvasPixels(page, "mriSlice")).not.toEqual(sheetBefore);
    await expect(row).toContainText("histologySheetGrey");
    await expect(row).not.toContainText("Checker");
    const still = await downloadBytes(page, "overlay");
    expect(still.name).toBe("sub-01_sample-A_stain-HE_desc-histologySheetGrey_rgba.nii");
    expect(still.bytes.equals(sheet.bytes)).toBe(true);
    await page.locator("#checkerTile").fill("24");
    await page.locator("#sheetMode").selectOption("blend");
    await expect(page.locator("#checkerTile")).toBeDisabled();
    // MRI opacity fades the MRI in the 3D panel and leaves the overlay file and the 2D panels alone.
    await expect(page.locator("#mriOpacityValue")).toHaveText("100%");
    await page.waitForTimeout(500);
    const solidMri = await page.locator("#gl1").screenshot();
    const sheetPanel = await canvasPixels(page, "mriSlice");
    await page.locator("#mriOpacity").fill("0.25");
    await expect(page.locator("#mriOpacityValue")).toHaveText("25%");
    await page.waitForTimeout(500);
    expect((await page.locator("#gl1").screenshot()).equals(solidMri)).toBe(false);
    expect(await canvasPixels(page, "mriSlice")).toEqual(sheetPanel);
    expect(await page.evaluate(() => document.querySelector("#resultList").textContent)).toContain("histologySheetGrey");
    await page.locator("#overlayColour").selectOption("grey-inverted");
    await expect(row).toContainText("histologySheetGreyInverted", { timeout: 60000 });
    const inverted = await downloadBytes(page, "overlay");
    expect(inverted.name).toBe("sub-01_sample-A_stain-HE_desc-histologySheetGreyInverted_rgba.nii");
    expect(inverted.bytes.length).toBe(sheet.bytes.length);
    expect(inverted.bytes.subarray(352).equals(sheet.bytes.subarray(352))).toBe(false);
    await page.locator("#overlayColour").selectOption("grey");
    await expect(row).not.toContainText("GreyInverted", { timeout: 60000 });
    await expect(row).toContainText("histologySheetGrey", { timeout: 60000 });
    await page.locator("#overlayColour").selectOption("grey-inverted");
    await expect(row).toContainText("histologySheetGreyInverted", { timeout: 60000 });
    // Remove: the grid, its controls, the overlay row and the sheet view all go.
    await page.locator("#clearResult").click();
    await expect(page.locator("#resultInfo")).toBeHidden();
    await expect(page.locator("#resultControls")).toBeHidden();
    await expect(row).toHaveCount(0);
    await expect(page.locator("#mriOpacity")).toHaveValue("1");
    await expect(page.locator("#mriOpacityValue")).toHaveText("100%");
    await expect(page.locator("#mriPanelTitle")).toHaveText("MRI slice");
    await expect(page.locator("#statusText")).toHaveText("Result removed");
    await expect(page.locator("#mriInfo")).toContainText(runMri.name);
    await expect(page.locator("#overlayColour")).toHaveValue("grey");
    // The sheet view was left on blend; removing the result puts it back on the checkerboard.
    await expect(page.locator("#sheetMode")).toHaveValue("checkerboard");
    await expect(page.locator("#sheetWeight")).toBeHidden();
  });

  test("a grid defaults to stain colour when its colour slide is loaded, and to greyscale without one", async ({ page }) => {
    test.setTimeout(120000);
    await open(page);
    // Without a colour slide: greyscale, and stain colour is unavailable.
    await page.locator("#resultInput").setInputFiles(grid);
    await expect(page.locator("#resultInfo")).toContainText(grid.name, { timeout: 60000 });
    await expect(page.locator("#overlayColour")).toHaveValue("grey");
    await expect(page.locator('#overlayColour option[value="stain"]')).toBeDisabled();
    // The run's colour slide loaded afterwards switches it to stain colour.
    await page.locator("#rgbInput").setInputFiles(colourSlide);
    await expect(page.locator("#colourHint")).toContainText(`Stain from ${colourSlide.name}`, { timeout: 60000 });
    await expect(page.locator("#overlayColour")).toHaveValue("stain");
    // A greyscale chosen by hand is kept while the result stays.
    await page.locator("#overlayColour").selectOption("grey-inverted");
    await page.locator("#rgbInput").setInputFiles(colourSlide);
    await expect(page.locator("#colourHint")).toContainText(`Stain from ${colourSlide.name}`, { timeout: 60000 });
    await page.waitForTimeout(300);
    await expect(page.locator("#overlayColour")).toHaveValue("grey-inverted");
    // A grid loaded with the colour slide already there starts in stain colour.
    await page.locator("#clearResult").click();
    await expect(page.locator("#overlayColour")).toHaveValue("grey");
    await page.locator("#resultInput").setInputFiles(grid);
    await expect(page.locator("#resultInfo")).toContainText(grid.name, { timeout: 60000 });
    await expect(page.locator("#overlayColour")).toHaveValue("stain", { timeout: 60000 });
    await expect(page.locator('#overlayColour option[value="stain"]')).toBeEnabled();
  });

  test("a version-4 grid and a different MRI are refused with a reason", async ({ page }) => {
    await open(page);
    await page.locator("#resultInput").setInputFiles(oldGrid);
    await expect(page.locator("#statusText")).toContainText("version 4; the viewer reads version 5", { timeout: 60000 });
    await expect(page.locator("#resultInfo")).toBeHidden();
    await page.locator("#mriInput").setInputFiles(mri);
    await expect(page.locator("#mriInfo")).toContainText(mri.name, { timeout: 60000 });
    await page.locator("#resultInput").setInputFiles(grid);
    await expect(page.locator("#resultInfo")).toContainText(grid.name, { timeout: 60000 });
    await expect(page.locator("#resultMessage")).toHaveText("This is not the run's MRI, so the 3D overlay is off. See the log.");
    await expect(page.locator("#statusText")).toContainText("This MRI is not the run's MRI");
    await expect(page.locator('#resultList .nd-volume-toggle[data-stage="overlay"]')).toHaveCount(0);
    // The 2D sheet still works without a matching MRI.
    await expect(page.locator("#mriPanelTitle")).toHaveText("Registered sheet · Checkerboard");
  });

  test("a grid chosen with the MRI on the MRI field goes to the result", async ({ page }) => {
    test.setTimeout(120000);
    await open(page);
    await page.locator("#mriInput").setInputFiles([grid, runMri]);
    await expect(page.locator("#mriInfo")).toContainText(runMri.name, { timeout: 60000 });
    await expect(page.locator("#resultInfo")).toContainText(grid.name, { timeout: 60000 });
    const row = page.locator('#resultList .nd-volume-toggle[data-stage="overlay"]');
    // A result opens on the checkerboard sheet view at the default 24 px tile, slider enabled.
    await expect(page.locator("#sheetMode")).toHaveValue("checkerboard");
    await expect(page.locator("#checkerTile")).toBeEnabled();
    await expect(page.locator("#checkerTileValue")).toHaveText("24 px");
    // The 3D overlay is solid even though one 24 px tile of the checkerboard view covers the whole
    // 20 × 24 synthetic sheet as an MRI tile: the histology is still written in full.
    await expect(row).toContainText("Histology in MRI space", { timeout: 60000 });
    await expect(row).toContainText("histologySheetGrey", { timeout: 60000 });
    await expect(row).not.toContainText("Checker");
    await expect(page.locator("#technicalLog")).not.toContainText("No histology tile");
    // Moving the tile size leaves the solid overlay alone.
    await page.locator("#checkerTile").fill("4");
    await expect(page.locator("#checkerTileValue")).toHaveText("4 px");
    await page.waitForTimeout(500);
    await expect(row).not.toContainText("Checker");
    await page.locator("#sheetMode").selectOption("mri");
    await expect(page.locator("#checkerTile")).toBeDisabled();
  });
});
