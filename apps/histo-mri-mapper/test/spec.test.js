import { test } from "node:test";
import assert from "node:assert/strict";
import {
  backgroundThresholdFromSidecar,
  buildRun,
  commandText,
  parseBackgroundThreshold,
  parsePixelSize,
  parseRansacSampleSize,
  parseRotation,
  pixelSizeFromSidecar,
  pixelSizeFromTiff,
  pixelSizeText,
  shellQuote,
  sidecarName,
  validate,
} from "../src/spec.js";

const file = (name) => ({ name });

function complete(overrides = {}) {
  return {
    mri: file("sub-01_T1w.nii.gz"),
    histology: file("sub-01_sample-A_stain-HE_desc-clean_BF.tif"),
    brainMask: file("sub-01_desc-brain_mask.nii.gz"),
    tissueMask: file("sub-01_sample-A_stain-HE_desc-tissue_mask.tif"),
    rgb: null,
    sidecar: null,
    cleanslide: false,
    threshold: "240",
    profile: "default",
    pixelSize: { text: "4", confirmed: true },
    orientation: "coronal",
    rotation: "30",
    flip: "x",
    ...overrides,
  };
}

test("a complete section is ready", () => {
  assert.deepEqual(validate(complete()), { errors: {}, ready: true });
});

test("nothing about the mounting or pixel size is defaulted", () => {
  const { errors, ready } = validate(complete({ orientation: "", rotation: "", flip: null, pixelSize: { text: "", confirmed: false } }));
  assert.equal(ready, false);
  assert.deepEqual(Object.keys(errors).sort(), ["flip", "orientation", "pixelSize", "rotation"]);
});

test("an auto-filled pixel size must be confirmed", () => {
  assert.equal(validate(complete({ pixelSize: { text: "4", confirmed: false } })).errors.pixelSize, "Confirm the pixel size.");
});

test("the flip None is a choice, distinct from not set", () => {
  assert.equal(validate(complete({ flip: "" })).ready, true);
  assert.ok(validate(complete({ flip: null })).errors.flip);
  assert.ok(validate(complete({ flip: "z" })).errors.flip);
});

test("required files and their formats", () => {
  const { errors } = validate(complete({ mri: file("t1.mgz"), histology: null, brainMask: null, tissueMask: null }));
  assert.match(errors.mri, /t1\.mgz/);
  assert.ok(errors.histology && errors.brainMask && errors.tissueMask);
});

test("cleanslide makes the tissue mask, needs a TIFF or PNG slide and square pixels", () => {
  assert.equal(validate(complete({ cleanslide: true, tissueMask: null })).ready, true);
  assert.ok(validate(complete({ cleanslide: true, histology: file("slide.jpg") })).errors.histology);
  assert.equal(validate(complete({ cleanslide: false, histology: file("slide.jpg") })).ready, true);
  assert.match(validate(complete({ cleanslide: true, pixelSize: { text: "4 5", confirmed: true } })).errors.pixelSize, /square/);
  assert.equal(validate(complete({ cleanslide: false, pixelSize: { text: "4 5", confirmed: true } })).ready, true);
  assert.ok(validate(complete({ cleanslide: true, threshold: "300" })).errors.threshold);
});

test("pixel size parsing", () => {
  assert.deepEqual(parsePixelSize("4"), { values: [4] });
  assert.deepEqual(parsePixelSize("4, 5"), { values: [4, 5] });
  assert.deepEqual(parsePixelSize("4 × 5"), { values: [4, 5] });
  assert.deepEqual(parsePixelSize("4 4"), { values: [4] });
  assert.ok(parsePixelSize("").error);
  assert.ok(parsePixelSize("0").error);
  assert.ok(parsePixelSize("-1").error);
  assert.ok(parsePixelSize("1 2 3").error);
  assert.equal(pixelSizeText(4), "4");
  assert.equal(pixelSizeText(4, 5), "4 5");
  assert.equal(pixelSizeText(84.66666666), "84.6667");
});

test("a BIDS sidecar gives an exact pixel size in µm", () => {
  assert.deepEqual(pixelSizeFromSidecar({ PixelSize: [4, 4], PixelSizeUnits: "um" }, "a.json"), { x: 4, y: 4, source: "a.json (PixelSize, um)" });
  assert.equal(pixelSizeFromSidecar({ PixelSize: [0.004, 0.005], PixelSizeUnits: "mm" }).y, 5);
  assert.equal(pixelSizeFromSidecar({ PixelSize: [400, 400], PixelSizeUnits: "nm" }).x, 0.4);
  assert.equal(pixelSizeFromSidecar({ SectionFlip: "" }), null);
  assert.throws(() => pixelSizeFromSidecar({ PixelSize: [4, 4] }), /PixelSizeUnits/);
  assert.throws(() => pixelSizeFromSidecar({ PixelSize: [4], PixelSizeUnits: "um" }), /two positive/);
});

test("OME and ImageJ TIFFs are exact; plain TIFF tags are only a hint; none gives nothing", () => {
  const ome = pixelSizeFromTiff({ pixelSize: { x: 0.5, y: 0.5 }, declaredSpacing: { x: 0.5, y: 0.5, unit: "µm" }, kind: "ome" });
  assert.deepEqual(ome, { exact: { x: 0.5, y: 0.5, source: "OME-TIFF metadata" }, hint: null });
  const plain = pixelSizeFromTiff({ pixelSize: null, declaredSpacing: { x: 1 / 300, y: 1 / 300, z: null, unit: "inch" }, kind: "baseline" });
  assert.equal(plain.exact, null);
  assert.ok(Math.abs(plain.hint.x - 84.6667) < 1e-3);
  assert.equal(plain.hint.text, "File tags suggest ≈ 84.67 µm (300 dpi)");
  const cm = pixelSizeFromTiff({ pixelSize: null, declaredSpacing: { x: 0.0004, y: 0.0004, unit: "centimeter" } });
  assert.ok(Math.abs(cm.hint.x - 4) < 1e-9);
  assert.deepEqual(pixelSizeFromTiff({ pixelSize: null, declaredSpacing: null }), { exact: null, hint: null });
  assert.deepEqual(pixelSizeFromTiff({ pixelSize: null, declaredSpacing: { x: 1, y: 1, unit: null } }), { exact: null, hint: null });
});

test("rotation and threshold parsing", () => {
  assert.deepEqual(parseRotation("270"), { value: -90 });
  assert.ok(parseRotation("").error);
  assert.ok(parseRotation("abc").error);
  assert.deepEqual(parseBackgroundThreshold("auto"), { value: "auto" });
  assert.deepEqual(parseBackgroundThreshold(" 240 "), { value: "240" });
  assert.ok(parseBackgroundThreshold("12.5").error);
});

test("the histo2mri register argv", () => {
  const run = buildRun(complete({ rgb: file("sub-01_sample-A_stain-HE_desc-cleanrgb_BF.tif"), rotation: "-45" }));
  assert.deepEqual(run.argv, [
    "histo2mri", "register",
    "--histo", "sub-01_sample-A_stain-HE_desc-clean_BF.tif",
    "--histo-mask", "sub-01_sample-A_stain-HE_desc-tissue_mask.tif",
    "--histo-rgb", "sub-01_sample-A_stain-HE_desc-cleanrgb_BF.tif",
    "--mri", "sub-01_T1w.nii.gz",
    "--mri-mask", "sub-01_desc-brain_mask.nii.gz",
    "-o", "out/sub-01_sample-A_stain-HE_desc-clean_BF",
    "--orientation", "coronal",
    "--histo-pixel-size", "4",
    "--rotation", "-45",
    "--flip", "x",
    "--profile", "default",
  ]);
  assert.equal(run.mirrored, true);
  assert.match(run.command, /^histo2mri register \\\n {2}--histo /);
  assert.match(run.command, /--rotation -45 \\\n/);
});

test("with cleanslide the masks are left out and the threshold is passed", () => {
  const run = buildRun(complete({ cleanslide: true, tissueMask: file("ignored.tif"), rgb: file("ignored_rgb.tif"), threshold: "auto", flip: "", pixelSize: { text: "4.5", confirmed: true }, profile: "he-cblock" }));
  assert.ok(!run.argv.includes("--histo-mask") && !run.argv.includes("--histo-rgb"));
  assert.deepEqual(run.argv.slice(run.argv.indexOf("--flip"), run.argv.indexOf("--flip") + 2), ["--flip", ""]);
  assert.deepEqual(run.argv.slice(-5), ["--cleanslide", "--cleanslide-background-threshold", "auto", "--profile", "he-cblock"]);
  assert.match(run.command, /--flip '' \\\n/);
});

test("the sidecar of a cleanslide run records the threshold the command passes", () => {
  const sidecar = { name: "sub-01_sample-A_stain-HE_BF.json", json: { PixelSize: [4, 4], PixelSizeUnits: "um", BackgroundThreshold: 235 } };
  assert.equal(buildRun(complete({ cleanslide: true, threshold: "240", sidecar })).sidecar.BackgroundThreshold, 240);
  assert.equal(buildRun(complete({ cleanslide: true, threshold: "auto", sidecar })).sidecar.BackgroundThreshold, "auto");
  // Without cleanslide the threshold is not used, so the loaded sidecar's own value is kept.
  assert.equal(buildRun(complete({ threshold: "240", sidecar })).sidecar.BackgroundThreshold, 235);
  assert.equal(Object.hasOwn(buildRun(complete()).sidecar, "BackgroundThreshold"), false);
});

test("a sidecar's BackgroundThreshold fills the threshold field when it is valid", () => {
  assert.equal(backgroundThresholdFromSidecar({ BackgroundThreshold: 235 }), "235");
  assert.equal(backgroundThresholdFromSidecar({ BackgroundThreshold: 240.0 }), "240");
  assert.equal(backgroundThresholdFromSidecar({ BackgroundThreshold: "AUTO" }), "auto");
  for (const value of [undefined, 300, -1, "235", true, null]) assert.equal(backgroundThresholdFromSidecar({ BackgroundThreshold: value }), null);
  assert.equal(backgroundThresholdFromSidecar(null), null);
});

test("the RANSAC sample size: default 5 is left out, 3 or more is passed, anything else is refused", () => {
  assert.deepEqual(parseRansacSampleSize(""), { value: 5 });
  assert.deepEqual(parseRansacSampleSize(" 3 "), { value: 3 });
  for (const text of ["2", "0", "3.5", "-3", "x"]) assert.ok(parseRansacSampleSize(text).error, text);
  assert.ok(validate(complete({ ransacSampleSize: "2" })).errors.ransacSampleSize);
  assert.equal(buildRun(complete({ ransacSampleSize: "5" })).argv.includes("--ransac-sample-size"), false);
  assert.equal(buildRun(complete({ ransacSampleSize: undefined })).argv.includes("--ransac-sample-size"), false);
  const run = buildRun(complete({ cleanslide: true, tissueMask: null, ransacSampleSize: "3" }));
  assert.deepEqual(run.argv.slice(-7), ["--cleanslide", "--cleanslide-background-threshold", "240", "--profile", "default", "--ransac-sample-size", "3"]);
  assert.match(run.command, /--profile default \\\n {2}--ransac-sample-size 3$/);
});

test("anisotropic pixels become X Y", () => {
  const run = buildRun(complete({ pixelSize: { text: "4, 5", confirmed: true } }));
  const at = run.argv.indexOf("--histo-pixel-size");
  assert.deepEqual(run.argv.slice(at, at + 3), ["--histo-pixel-size", "4", "5"]);
  assert.deepEqual(run.sidecar.PixelSize, [4, 5]);
});

test("the sidecar holds the pixel size and mounting, keeping the loaded sidecar's other fields", () => {
  const run = buildRun(complete({ sidecar: { name: "sub-01_sample-A_stain-HE_BF.json", json: { PixelSize: [1, 1], PixelSizeUnits: "mm", BodyPart: "BRAIN", SectionFlip: "y" } } }));
  assert.equal(run.sidecarName, "sub-01_sample-A_stain-HE_BF.json");
  assert.deepEqual(run.sidecar, {
    PixelSize: [4, 4],
    PixelSizeUnits: "um",
    BodyPart: "BRAIN",
    SectionFlip: "x",
    SectionOrientation: "coronal",
    SectionRotation: 30,
  });
  assert.deepEqual(JSON.parse(run.sidecarText), run.sidecar);
});

test("sidecar names follow BIDS", () => {
  assert.equal(sidecarName("sub-01_sample-A_stain-HE_desc-clean_BF.tif"), "sub-01_sample-A_stain-HE_BF.json");
  assert.equal(sidecarName("sub-01_sample-A_stain-HE_BF.ome.tif"), "sub-01_sample-A_stain-HE_BF.json");
  assert.equal(sidecarName("slide 3.png"), "slide 3_BF.json");
});

test("buildRun refuses an incomplete section", () => {
  assert.throws(() => buildRun(complete({ flip: null })), /flip/);
});

test("shell quoting", () => {
  assert.equal(shellQuote("a.nii.gz"), "a.nii.gz");
  assert.equal(shellQuote("my slide.tif"), "'my slide.tif'");
  assert.equal(shellQuote("it's.tif"), "'it'\\''s.tif'");
  assert.equal(shellQuote(""), "''");
  assert.equal(commandText(["histo2mri", "register", "--flip", "", "--rotation", "-90"]), "histo2mri register \\\n  --flip '' \\\n  --rotation -90");
});
