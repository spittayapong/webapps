// Histology to MRI Mapper: sets up one histology section for histo2mri (curved-surface PyTorch
// registration, run outside the browser). The page loads the MRI and the section, shows the MRI
// slice and the mounted section the way histo2mri.io will load them (src/section-geometry.js), and exports
// the `histo2mri register` command and the BIDS sidecar (src/spec.js). Nothing is uploaded.
import "@neurodesk/webapp-components/styles/imaging-workspace.css";
import NiiVue, { MULTIPLANAR_TYPE, SHOW_RENDER, SLICE_TYPE } from "@niivue/niivue";
import { mountImagingWorkspace } from "@neurodesk/webapp-components/core/mount-imaging-workspace";
import {
  ProgressManager,
  bindFileDrop,
  bindInfoTooltips,
  createConsole,
  createExampleSelector,
  createFileField,
  createInfoDialog,
  createResultList,
  createViewerToolbar,
  renderCommand,
} from "@neurodesk/webapp-components/ui";
import { decodeNiftiBuffer, downloadFile, readNiftiHeader, sameVoxelGrid } from "@neurodesk/webapp-components/file-io";
import { parseNiftiVolume } from "@neurodesk/webapp-components/file-io/nifti";
import { assertNiftiDecodedSize } from "@neurodesk/webapp-components/file-io/input-limits";
import { openTiffPages } from "@neurodesk/webapp-components/file-io/tiff";
import { probeRasterImage } from "@neurodesk/webapp-components/file-io/raster-image";
import { registerAppAutomation } from "@neurodesk/webapp-components/automation";
import { APP } from "./config.js";
import { edgeLabels, extractSlice, isMirrored, mriViewGeometry, normalizeDegrees, rotatedExtent, sliceFromVoxel, voxelIndex } from "./section-geometry.js";
import { previewFromSums } from "./histology.js";
import {
  DEFAULT_BACKGROUND_THRESHOLD,
  DEFAULT_RANSAC_SAMPLE_SIZE,
  backgroundThresholdFromSidecar,
  buildRun,
  parseBackgroundThreshold,
  parsePixelSize,
  pixelSizeFromSidecar,
  pixelSizeText,
  validate,
} from "./spec.js";
import { CHECKER_TILE, composeSheet, greyColours, isColourImage, matchMri, mriGrey, sheetCentre, sheetSliceSpan, stainColours, voxelToWorld, worldToVoxel } from "./result.js";
import { cleanPreview } from "./clean-preview.js";
import examples from "../examples.json";

const $ = (id) => document.getElementById(id);
const NIFTI = /\.nii(\.gz)?$/i;
const SLIDE = /\.(tiff?|png|jpe?g)$/i;
const NPZ = /\.npz$/i;
// The histology overlay is written on the MRI's whole grid with the MRI's header kept verbatim.
// A box around the sheet alone would be a few MB instead of 4 bytes per MRI voxel, but NiiVue
// 1.0.0-rc.26 misplaces an RGBA32 overlay whose grid differs from the base volume's (a scalar
// overlay with the same box header lands correctly), so the box is not used.
const OVERLAY_EXTENT = "full";

const workspace = mountImagingWorkspace({
  controls: "#controls",
  viewer: "#viewer",
  status: "#status",
  title: APP.title,
  subtitle: "Section set-up for histo2mri",
  controlsContract: { about: "#aboutBtn", privacy: "#privacyBtn" },
});

// --- Viewer chrome: the 3D MRI panel (radiological, as the 2D slice), toolbar, log, status.
const viewer = new NiiVue({ isDragDropEnabled: false, isRadiological: true });
const SLICE_TYPES = { multiplanar: SLICE_TYPE.MULTIPLANAR, axial: SLICE_TYPE.AXIAL, coronal: SLICE_TYPE.CORONAL, sagittal: SLICE_TYPE.SAGITTAL, render: SLICE_TYPE.RENDER };
let layout = SLICE_TYPE.MULTIPLANAR;
let histologyOpacity = 1;
let mriOpacity = 1;
let attached = null;
// The NiiVue volumes by role, matched by identity: never by position. The brain mask is checked
// and exported but never drawn, so the 3D panel holds the MRI and the histology overlay only.
const roles = { mri: null, overlay: null };
const volumeIndex = (volume) => (volume && attached ? viewer.volumes.indexOf(volume) : -1);
function viewerReady() {
  attached ??= viewer.attachTo("gl1").then(() => {
    viewer.sliceType = layout;
    // Multiplanar is a 2 × 2 grid: the three planes and the 3D render as the fourth tile.
    viewer.multiplanarType = MULTIPLANAR_TYPE.GRID;
    viewer.showRender = SHOW_RENDER.ALWAYS;
    viewer.isRadiological = true;
    viewer.createExtensionContext().on("locationChange", (event) => {
      $("location").textContent = event.detail.string;
      followCrosshair(event.detail);
    });
  });
  return attached;
}
const toolbar = createViewerToolbar({
  contrast: viewer,
  overlay: true,
  colormap: false,
  download: false,
  screenshot: false,
  views: [
    { id: "multiplanar", label: "Multiplanar", active: true },
    { id: "axial", label: "Axial" },
    { id: "coronal", label: "Coronal" },
    { id: "sagittal", label: "Sagittal" },
    { id: "render", label: "3D" },
  ],
});
toolbar.addEventListener("nd-view-change", ({ detail }) => {
  layout = SLICE_TYPES[detail.value] ?? SLICE_TYPE.MULTIPLANAR;
  if (attached) void attached.then(() => { viewer.sliceType = layout; });
});
// The toolbar's opacity acts on the histology overlay only.
toolbar.addEventListener("nd-overlay-change", ({ detail }) => {
  histologyOpacity = detail.value;
  const index = volumeIndex(roles.overlay);
  if (index >= 0 && overlayVisible) void viewer.setVolume(index, { opacity: detail.value });
});
function syncOpacitySlider() {
  const value = histologyOpacity;
  const slider = toolbar.querySelector('[data-nd-control="overlayOpacity"]');
  if (!slider) return;
  slider.value = String(value);
  const label = toolbar.querySelector('[data-nd-control="overlayOpacityValue"]');
  if (label) label.textContent = `${Math.round(value * 100)}%`;
}
$("viewer").prepend(toolbar);
const log = createConsole({ id: "technicalLog", resizable: true });
$("viewer").append(log);
const progress = new ProgressManager();
bindInfoTooltips(document);

const info = createInfoDialog();
$("aboutBtn").onclick = () => info.open(`About ${APP.title}`, $("aboutContent"));
$("privacyBtn").onclick = () => info.open("Privacy", $("privacyContent"));

function status(message, error = false) {
  $("statusText").textContent = message;
  $("statusText").classList.toggle("error", error);
  log.log(message, error ? "error" : "info");
}

// --- State. Files are kept as chosen; the export names them, it never rewrites them.
const state = {
  mri: null, // { file, data, dims, affine, header, range }
  histology: null, // { file, info } (info from readHistology)
  brainMask: null, // { file, header }
  tissueMask: null, // { file, size: [w, h] }
  rgb: null, // { file }
  sidecar: null, // { file, json }
};
let geometry = null;
let pixelOrigin = null; // "metadata" | "hint" | "manual"
let thresholdTouched = false; // typed by the person: a sidecar's BackgroundThreshold does not replace it
let busy = false;
// Set once the user picks a greyscale Colour by hand; until then a result shows in stain colour
// whenever its colour slide is loaded. A new or removed result clears it.
let colourChosen = false;
// Masks, RGB and sidecar files still loading: the export waits for them.
let pendingLoads = 0;
let current = null;
let exported = null; // { run, results } of the last export
// The registration result: the transform grid, whether the loaded MRI is the run's, the stain
// colours when a matching colour slide is loaded, and the overlay written from them.
// `centre` (sheetCentre) and `span` (sheetSliceSpan) are computed once per grid.
const result = { file: null, grid: null, match: null, mriGrey: null, stain: null, overlay: null, centre: null, span: null };

// --- Inputs: the MRI and the histology section, each in its own shared file field.
const FIELD_TEXT = { mri: "Drop the MRI (NIfTI)", histology: "Drop the histology section" };
const fields = {
  mri: createFileField({ id: "mriInput", rootId: "mriDrop", kind: "image", text: FIELD_TEXT.mri, label: "Choose the MRI volume (NIfTI)" }),
  histology: createFileField({ id: "histologyInput", rootId: "histologyDrop", kind: "image", text: FIELD_TEXT.histology, label: "Choose the histology section (TIFF, PNG or JPEG)" }),
};
$("mriField").append(fields.mri);
$("histologyField").append(fields.histology);
const RESULT_TEXT = "Drop the _transform_grid.npz";
const resultField = createFileField({ id: "resultInput", rootId: "resultDrop", kind: "metadata", text: RESULT_TEXT, label: "Choose the histo2mri transform grid (.npz)" });
$("resultField").append(resultField);

async function readMri(file, signal) {
  if (!file.size) throw new Error(`${file.name} is empty.`);
  await assertNiftiDecodedSize(file);
  const buffer = await decodeNiftiBuffer(await file.arrayBuffer());
  signal?.throwIfAborted();
  const volume = parseNiftiVolume(buffer);
  return { file, data: volume.imageData, dims: volume.dims, affine: volume.affine, header: volume.header, headerBytes: volume.headerBytes, range: displayRange(volume.imageData) };
}

function displayRange(data) {
  const step = Math.max(1, Math.floor(data.length / 200000));
  const sample = [];
  for (let i = 0; i < data.length; i += step) if (Number.isFinite(data[i])) sample.push(data[i]);
  sample.sort((a, b) => a - b);
  const low = sample[Math.floor(sample.length * 0.01)] ?? 0;
  const high = sample[Math.floor(sample.length * 0.995)] ?? 1;
  return [low, high > low ? high : low + 1];
}

const formatMm = (value) => String(Number(value.toFixed(3)));

// Show what a field holds, and tell the page drop which fields are filled so a dropped scan
// goes to an empty one.
function showField(key, file, text) {
  showInfo(`${key}Info`, file ? text : null);
  $(key === "mri" ? "clearMri" : "clearHistology").hidden = !file;
  fields[key].setHasFiles(Boolean(file));
  fields[key].setText(file ? file.name : FIELD_TEXT[key]);
  reportFiles(fields[key].input, file);
}

// A failed read keeps the previous image: state changes only once the new one is read.
async function openMri(file, signal) {
  const mri = await readMri(file, signal);
  signal?.throwIfAborted();
  state.mri = mri;
  updateGeometry({ recentre: true });
  const spacing = mri.header.voxelSize.map((value) => formatMm(Math.abs(value)));
  await showVolumes(signal);
  showField("mri", file, `${file.name} · ${mri.dims.join("×")} · ${spacing.join("×")} mm`);
  changed();
}

async function openHistology(file, signal) {
  const started = performance.now();
  const histology = await readHistologyOffThread(file, { signal, onProgress: (fraction) => progress.setProgress(fraction) });
  signal?.throwIfAborted();
  if (histology.preview) log.log(`${file.name}: Gaussian-smoothed preview ${histology.preview.width}×${histology.preview.height} in ${((performance.now() - started) / 1000).toFixed(1)} s`, "info");
  state.histology = { file, info: histology };
  applyPixelMetadata();
  const preview = histology.preview ? "" : ` · ${histology.note}`;
  showField("histology", file, `${file.name} · ${histology.width}×${histology.height} · ${histology.format.toUpperCase()}${preview}`);
  changed();
  await updateStain();
}

function clearInput(key) {
  if (busy) return;
  exampleControl.reset();
  if (key === "mri") {
    state.mri = null;
    updateGeometry({ recentre: true });
    void showVolumes();
  } else {
    state.histology = null;
    applyPixelMetadata();
    void updateStain();
  }
  showField(key, null);
  status(key === "mri" ? "MRI removed" : "Histology removed");
  changed();
}
$("clearMri").addEventListener("click", () => clearInput("mri"));
$("clearHistology").addEventListener("click", () => clearInput("histology"));

// Loads run one at a time, so a page drop that fills both fields loads them in turn.
let queue = Promise.resolve();
function enqueue(task) {
  const run = queue.then(task);
  queue = run.catch(() => {});
  return run;
}

// The slide and its preview are read off the page's thread (src/histology-worker.js): a TIFF in
// row stripes, one worker each, whose Gaussian sums add up to the preview. Aborting terminates
// the workers. The File is only read.
const PREVIEW_WORKERS = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
function readHistologyOffThread(file, { signal, onProgress } = {}) {
  const parts = /\.tiff?$/i.test(file.name) ? PREVIEW_WORKERS : 1;
  const workers = [];
  const shares = [];
  const done = new Array(parts).fill(0);
  let left = parts;
  return new Promise((resolve, reject) => {
    const abort = () => settle(() => reject(signal.reason ?? new DOMException("Loading cancelled", "AbortError")));
    function settle(then) {
      signal?.removeEventListener("abort", abort);
      for (const worker of workers) worker.terminate();
      then();
    }
    if (signal?.aborted) return abort();
    signal?.addEventListener("abort", abort, { once: true });
    for (let part = 0; part < parts; part++) {
      const worker = new Worker(new URL("./histology-worker.js", import.meta.url), { type: "module" });
      workers.push(worker);
      worker.onmessage = ({ data }) => {
        if (data.progress !== undefined) {
          done[part] = data.progress;
          onProgress?.(done.reduce((a, b) => a + b, 0) / parts);
        } else if (data.error) settle(() => reject(new Error(data.error)));
        else if (data.info) settle(() => resolve(data.info));
        else if (data.part) {
          shares[part] = data.part;
          if (--left === 0) settle(() => resolve(joinShares(shares)));
        }
      };
      worker.onerror = (event) => {
        event.preventDefault();
        settle(() => reject(new Error(event.message || `${file.name} could not be read.`)));
      };
      worker.postMessage(parts > 1 ? { file, part, parts } : { file });
    }
  });
}

function joinShares(shares) {
  const { previewWidth: width, previewHeight: height, sums, ...info } = shares[0];
  for (const share of shares.slice(1)) for (let i = 0; i < sums.length; i++) sums[i] += share.sums[i];
  return { ...info, preview: { width, height, data: previewFromSums(sums, width, height) }, note: "" };
}

async function perform(message, task) {
  const controller = new AbortController();
  current = controller;
  setBusy(true);
  progress.begin(message);
  status(message);
  try {
    return await task(controller.signal);
  } finally {
    current = null;
    setBusy(false);
    progress.stopTimer();
    progress.setCancellable(false);
  }
}

function loadFailed(error) {
  progress.end(null, { success: false });
  if (error?.name === "AbortError") status("Loading cancelled");
  else status(error?.message || String(error), true);
}

// Either field takes either image: NIfTI files are the MRI, slides the histology and a JSON
// file the sidecar, so a drop or a choice on the wrong field still lands where it belongs.
// The page drop fills both fields in one turn; collecting them first loads them together.
let incoming = [];
function receive(files) {
  incoming.push(files);
  if (incoming.length === 1) queueMicrotask(() => {
    const batch = incoming;
    incoming = [];
    void enqueue(() => importFiles(batch));
  });
}
fields.mri.onFiles(receive);
fields.histology.onFiles(receive);
resultField.onFiles(receive);

async function importFiles(batch) {
  let files;
  try {
    files = (await Promise.all(batch)).flat();
  } catch (error) {
    status(`Could not read the files: ${error.message}`, true);
    return;
  }
  const mri = files.find((file) => NIFTI.test(file.name));
  const slide = files.find((file) => SLIDE.test(file.name));
  const sidecar = files.find((file) => /\.json$/i.test(file.name));
  const grid = files.find((file) => NPZ.test(file.name));
  if (sidecar) void loadSecondary("sidecarInput", sidecar);
  if (!mri && !slide && !grid) {
    if (!sidecar && files.length) status(`${files[0].name}: choose the MRI as a NIfTI file, the histology as a TIFF, PNG or JPEG file, or a result .npz.`, true);
    return;
  }
  const names = [mri, slide, grid].filter(Boolean).map((file) => file.name);
  try {
    // The result comes last, so it is checked against an MRI dropped with it.
    await perform(`Loading ${names.join(" and ")}…`, async (signal) => {
      if (mri) await openMri(mri, signal);
      if (slide) await openHistology(slide, signal);
      if (grid) await openResult(grid, signal);
    });
    progress.end(`${names.join(" and ")} loaded`);
    // A grid that does not fit the MRI says so rather than "loaded".
    if (result.match && !result.match.ok) status(result.match.reason, true);
    else status(`${names.join(" and ")} loaded`);
  } catch (error) {
    loadFailed(error);
  }
}

// An example is one whole case: the MRI, its brain mask, the raw slide and its BIDS sidecar (roles
// mri, brain-mask, section and sidecar of examples.json; tissue-mask and rgb are read too), plus the example's own `parameters`
// (cleanslide, ransacSampleSize). The files are downloaded verified and kept as they are; only the
// preview is downsampled. The fields are the app's own pickers, so the menu lists only the examples.
let exampleLoading = false;
const exampleControl = createExampleSelector({
  examples,
  fileActions: false,
  onStatus: status,
  onLoad: (example, { fetchFiles, assertCurrent, signal }) => enqueue(async () => {
    exampleLoading = true;
    try {
      await perform(`Loading ${example.label}…`, async (taskSignal) => {
        const loadSignal = AbortSignal.any([taskSignal, signal]);
        // The footer's cancel stops the example's download too.
        const onAppAbort = () => exampleControl.cancel();
        taskSignal.addEventListener("abort", onAppAbort, { once: true });
        try {
          const files = await fetchFiles();
          assertCurrent();
          const byRole = Object.fromEntries(example.files.map((asset, index) => [asset.role, files[index]]));
          if (!byRole.mri || !byRole.section) throw new Error(`${example.label} needs an mri and a section file.`);
          // Nothing of the previous case survives: masks, RGB, sidecar, result and mounting.
          await resetCase();
          if (byRole["brain-mask"]) await readBrainMask(byRole["brain-mask"]);
          await openMri(byRole.mri, loadSignal);
          assertCurrent();
          if (byRole.sidecar) await loadSidecar(byRole.sidecar);
          await openHistology(byRole.section, loadSignal);
          assertCurrent();
          if (byRole["tissue-mask"]) await loadTissueMask(byRole["tissue-mask"]);
          if (byRole.rgb) await loadRgb(byRole.rgb);
          applyExampleParameters(example.parameters ?? {});
        } finally {
          taskSignal.removeEventListener("abort", onAppAbort);
        }
      });
      progress.end(`${example.label} loaded`);
    } catch (error) {
      progress.end(null, { success: false });
      throw error;
    } finally {
      exampleLoading = false;
      exampleControl.disabled = busy;
    }
  }),
});
$("exampleControl").append(exampleControl);

// --- Secondary inputs: brain mask, tissue mask, RGB histology and the BIDS sidecar.
function showInfo(id, text) {
  $(id).hidden = !text;
  $(id).textContent = text ?? "";
}

function reportFiles(input, file) {
  input.dispatchEvent(new CustomEvent("nd-files", { bubbles: true, detail: { files: file ? [file] : [] } }));
}

// The header alone: it is checked against the MRI grid and named in the command, never drawn.
async function readBrainMask(file) {
  if (!NIFTI.test(file.name)) throw new Error(`${file.name}: the brain mask must be NIfTI.`);
  const header = await readNiftiHeader(file);
  state.brainMask = { file, header };
  showInfo("brainMaskInfo", `${file.name} · ${header.dims.slice(1, 4).join("×")}`);
  $("clearBrainMask").hidden = false;
  reportFiles($("brainMaskInput"), file);
}

async function loadBrainMask(file) {
  await readBrainMask(file);
}

$("clearBrainMask").addEventListener("click", () => {
  if (busy || !state.brainMask) return;
  exampleControl.reset();
  state.brainMask = null;
  showInfo("brainMaskInfo", null);
  $("clearBrainMask").hidden = true;
  reportFiles($("brainMaskInput"), null);
  status("Brain mask removed");
  changed();
});

async function imageSize(file) {
  if (/\.tiff?$/i.test(file.name)) {
    const pages = await openTiffPages(file);
    return [pages.width, pages.height];
  }
  const header = probeRasterImage(new Uint8Array(await file.slice(0, 65536).arrayBuffer()));
  if (!header) throw new Error(`${file.name} is not a TIFF or PNG image.`);
  return [header.width, header.height];
}

async function loadTissueMask(file) {
  const size = await imageSize(file);
  state.tissueMask = { file, size };
  showInfo("tissueMaskInfo", `${file.name} · ${size.join("×")}`);
  reportFiles($("tissueMaskInput"), file);
}

async function loadRgb(file) {
  const size = await imageSize(file);
  state.rgb = { file, size, info: null };
  showInfo("rgbInfo", `${file.name} · ${size.join("×")}`);
  reportFiles($("rgbInput"), file);
  await updateStain();
}

async function loadSidecar(file) {
  let json;
  try {
    json = JSON.parse(await file.text());
  } catch {
    throw new Error(`${file.name} is not valid JSON.`);
  }
  if (!json || typeof json !== "object" || Array.isArray(json)) throw new Error(`${file.name} must hold a JSON object.`);
  state.sidecar = { file, json };
  showInfo("sidecarInfo", file.name);
  reportFiles($("sidecarInput"), file);
  // The person's own sidecar may already record the mounting; fill only what is not set.
  if (!$("orientation").value && ["axial", "coronal", "sagittal"].includes(String(json.SectionOrientation).toLowerCase())) {
    $("orientation").value = String(json.SectionOrientation).toLowerCase();
    updateGeometry({ recentre: true });
  }
  if (!$("rotation").value.trim() && Number.isFinite(json.SectionRotation)) $("rotation").value = String(json.SectionRotation);
  if ($("flip").value === "unset" && typeof json.SectionFlip === "string" && /^(|x|y|xy|yx)$/i.test(json.SectionFlip.trim())) {
    const flip = json.SectionFlip.trim().toLowerCase();
    $("flip").value = flip === "" ? "none" : flip === "yx" ? "xy" : flip;
  }
  const threshold = backgroundThresholdFromSidecar(json);
  if (threshold && !thresholdTouched) $("threshold").value = threshold;
  log.log(`${file.name}: read PixelSize, Section* and BackgroundThreshold fields where present`, "info");
  applyPixelMetadata();
  changed();
}

const LOADERS = {
  brainMaskInput: { load: loadBrainMask, drop: "brainMaskDrop", key: "brainMask" },
  tissueMaskInput: { load: loadTissueMask, drop: "tissueMaskDrop", key: "tissueMask" },
  rgbInput: { load: loadRgb, drop: "rgbDrop", key: "rgb" },
  sidecarInput: { load: loadSidecar, drop: "sidecarDrop", key: "sidecar" },
};

async function loadSecondary(id, file) {
  const { load } = LOADERS[id];
  pendingLoads += 1;
  changed();
  try {
    await load(file);
    status(`${file.name} loaded`);
  } catch (error) {
    status(error.message, true);
  } finally {
    pendingLoads -= 1;
  }
  changed();
}

for (const [id, { drop }] of Object.entries(LOADERS)) {
  $(id).addEventListener("change", (event) => {
    const [file] = Array.from(event.target.files);
    event.target.value = "";
    if (file) void loadSecondary(id, file);
  });
  bindFileDrop($(drop), (filesPromise) => filesPromise.then((files) => {
    if (files[0]) void loadSecondary(id, files[0]);
  }), document, () => busy);
}

// Forget the whole case, as before anything was loaded: every input, the registration result,
// the export, and the mounting, pixel size and run settings. The example menu is left alone,
// since an example that is loading calls this.
async function resetCase() {
  for (const key of Object.keys(state)) state[key] = null;
  for (const key of Object.keys(fields)) showField(key, null);
  for (const [id, { key }] of Object.entries(LOADERS)) {
    showInfo(`${key}Info`, null);
    reportFiles($(id), null);
  }
  $("clearBrainMask").hidden = true;
  Object.assign(result, { file: null, grid: null, match: null, mriGrey: null, stain: null, grey: null, centre: null, span: null });
  showInfo("resultInfo", null);
  $("clearResult").hidden = true;
  resultField.setHasFiles(false);
  resultField.setText(RESULT_TEXT);
  reportFiles(resultField.input, null);
  $("resultControls").hidden = true;
  $("panelView").value = "sheet";
  $("sheetMode").value = DEFAULT_SHEET_MODE;
  $("overlayColour").value = "grey";
  colourChosen = false;
  setMriOpacity(1);
  exported = null;
  renderResults();
  $("orientation").value = "";
  $("rotation").value = "";
  $("flip").value = "unset";
  $("pixelSize").value = "";
  $("pixelConfirm").checked = false;
  pixelOrigin = null;
  setPixelSource(null);
  $("cleanslide").checked = false;
  $("threshold").value = DEFAULT_BACKGROUND_THRESHOLD;
  thresholdTouched = false;
  $("cleanView").value = "rgb";
  $("profile").value = "default";
  $("ransacSampleSize").value = String(DEFAULT_RANSAC_SAMPLE_SIZE);
  applyPixelMetadata();
  updateColourOptions();
  updateResultMessage();
  updateGeometry({ recentre: true });
  updateSheetControls();
  await showVolumes();
  changed();
}

// The run settings an example states in its `parameters`, by their automation.json names.
function applyExampleParameters(parameters) {
  if (typeof parameters.cleanslide === "boolean") $("cleanslide").checked = parameters.cleanslide;
  if (parameters.backgroundThreshold !== undefined) $("threshold").value = String(parameters.backgroundThreshold);
  if (parameters.profile) $("profile").value = parameters.profile;
  if (Number.isInteger(parameters.ransacSampleSize)) $("ransacSampleSize").value = String(parameters.ransacSampleSize);
  void updateStain();
  changed();
}

// --- Pixel size: exact values are filled in but must be confirmed; file tags are only a hint.
function setPixelSource(text) {
  $("pixelSource").hidden = !text;
  $("pixelSource").textContent = text ?? "";
}

function pixelMetadata() {
  let exact = null;
  if (state.sidecar) {
    try {
      exact = pixelSizeFromSidecar(state.sidecar.json, "BIDS sidecar");
    } catch (error) {
      log.log(error.message, "warning");
    }
  }
  return { exact: exact ?? state.histology?.info.pixel.exact ?? null, hint: state.histology?.info.pixel.hint ?? null };
}

function applyPixelMetadata() {
  const { exact, hint } = pixelMetadata();
  if (pixelOrigin !== "manual") {
    if (exact) {
      $("pixelSize").value = pixelSizeText(exact.x, exact.y);
      $("pixelConfirm").checked = false;
      pixelOrigin = "metadata";
      setPixelSource(`From ${exact.source}. Check it, then confirm.`);
    } else if (pixelOrigin === "metadata" || (pixelOrigin === "hint" && !hint)) {
      $("pixelSize").value = "";
      $("pixelConfirm").checked = false;
      pixelOrigin = null;
    }
  }
  const showHint = Boolean(hint && !exact);
  $("pixelHint").hidden = !showHint;
  $("pixelHint").textContent = showHint ? `${hint.text}; often a nominal value.` : "";
  $("applyPixelHint").hidden = !showHint;
  if (!exact && !pixelOrigin) {
    const format = state.histology?.info.format;
    setPixelSource(format && format !== "tiff" ? `${format.toUpperCase()} files record no pixel size; enter it.` : state.histology ? "No calibrated pixel size in the file; enter it." : null);
  }
}

$("applyPixelHint").addEventListener("click", () => {
  const { hint } = pixelMetadata();
  if (!hint) return;
  $("pixelSize").value = pixelSizeText(hint.x, hint.y);
  $("pixelConfirm").checked = true;
  pixelOrigin = "hint";
  setPixelSource("Applied from the file tags and confirmed.");
  changed();
});
$("pixelSize").addEventListener("input", () => {
  pixelOrigin = $("pixelSize").value.trim() ? "manual" : null;
  $("pixelConfirm").checked = Boolean(pixelOrigin);
  setPixelSource(pixelOrigin ? "Entered by hand." : null);
  changed();
});
$("pixelConfirm").addEventListener("change", changed);

// --- Mounting.
function flipValue() {
  const value = $("flip").value;
  return value === "unset" ? null : value === "none" ? "" : value;
}

function rotationValue() {
  const value = Number($("rotation").value);
  return $("rotation").value.trim() && Number.isFinite(value) ? value : null;
}

function rotateBy(degrees) {
  $("rotation").value = String(normalizeDegrees((rotationValue() ?? 0) + degrees));
  changed();
}
$("rotateCcw").addEventListener("click", () => rotateBy(90));
$("rotateCw").addEventListener("click", () => rotateBy(-90));
$("rotation").addEventListener("input", changed);
$("flip").addEventListener("change", changed);
$("orientation").addEventListener("change", () => {
  updateGeometry({ recentre: true });
  changed();
});
for (const id of ["cleanslide", "profile", "cleanView"]) $(id).addEventListener("change", changed);
$("threshold").addEventListener("input", () => {
  thresholdTouched = true;
  changed();
});
$("ransacSampleSize").addEventListener("input", changed);

function updateGeometry({ recentre = false } = {}) {
  geometry = null;
  const orientation = $("orientation").value;
  const slider = $("sliceIndex");
  if (state.mri && orientation) {
    try {
      geometry = mriViewGeometry(state.mri.affine, state.mri.dims, orientation);
    } catch (error) {
      status(error.message, true);
    }
  }
  updateSliceSlider({ recentre });
  drawMri();
  syncCrosshair();
}

// The registered sheet on the run's own MRI: the 3D panel and the slider then follow the run's
// cutting plane.
function matchedSheet() {
  return sheetView() && Boolean(result.match?.ok && result.match.geometry);
}

// The layout the Slice slider steps through: the run's when its sheet is shown on its MRI,
// otherwise the cutting plane chosen under Mounting set-up.
function activeSliceGeometry() {
  return matchedSheet() ? result.match.geometry : geometry;
}

// The slider stays live whenever there is an MRI and a cutting plane, in either panel view.
function updateSliceSlider({ recentre = false } = {}) {
  const active = activeSliceGeometry();
  const slider = $("sliceIndex");
  slider.disabled = !state.mri || !active;
  if (active) {
    const depth = active.size[2];
    slider.max = String(depth - 1);
    if (recentre && matchedSheet() && result.span) slider.value = String(Math.round(result.span.centre));
    else if (recentre || Number(slider.value) > depth - 1) slider.value = String(Math.floor(depth / 2));
  }
  updateSliceLabel();
}

function updateSliceLabel() {
  const active = activeSliceGeometry();
  if (!state.mri || !active) {
    $("sliceLabel").textContent = state.mri ? "Set the cutting plane to browse MRI slices" : "";
    return;
  }
  const z = Number($("sliceIndex").value);
  const depth = active.size[2];
  const towards = active.viewAxes[2];
  $("sliceLabel").textContent = matchedSheet() && result.span
    ? `${z + 1} of ${depth} · sheet ${result.span.min + 1}–${result.span.max + 1} · toward ${towards}`
    : `${z + 1} of ${depth} · increasing toward ${towards}`;
}

// The 2D MRI slice follows the slider in the mounting view; the registered sheet stays put.
function showSlice() {
  updateSliceLabel();
  if (!sheetView()) drawMri();
}

$("sliceIndex").addEventListener("input", () => {
  showSlice();
  syncCrosshair();
});

// --- Validation and the primary action.
function formState() {
  const named = (entry) => (entry ? { name: entry.file.name } : null);
  return {
    mri: named(state.mri),
    histology: named(state.histology),
    brainMask: named(state.brainMask),
    tissueMask: named(state.tissueMask),
    rgb: named(state.rgb),
    sidecar: state.sidecar ? { name: state.sidecar.file.name, json: state.sidecar.json } : null,
    cleanslide: $("cleanslide").checked,
    threshold: $("threshold").value,
    profile: $("profile").value,
    ransacSampleSize: $("ransacSampleSize").value,
    pixelSize: { text: $("pixelSize").value, confirmed: $("pixelConfirm").checked },
    orientation: $("orientation").value,
    rotation: $("rotation").value,
    flip: flipValue(),
  };
}

// Checks that need the files themselves: masks must lie on their image's grid.
function gridErrors() {
  const errors = {};
  if (state.mri && state.brainMask && !sameVoxelGrid(state.mri.header, state.brainMask.header)) {
    errors.brainMask = "The brain mask is not on the MRI grid.";
  }
  const histology = state.histology?.info;
  const cleanslide = $("cleanslide").checked;
  for (const key of ["tissueMask", "rgb"]) {
    const size = state[key]?.size;
    if (!cleanslide && histology && size && (size[0] !== histology.width || size[1] !== histology.height)) {
      errors[key] = `The ${key === "rgb" ? "RGB image" : "tissue mask"} is ${size.join("×")}, the histology ${histology.width}×${histology.height}.`;
    }
  }
  return errors;
}

function currentErrors() {
  const { errors } = validate(formState());
  return { ...errors, ...gridErrors() };
}

function changed() {
  const cleanslide = $("cleanslide").checked;
  $("thresholdField").hidden = !cleanslide;
  $("cleanViewField").hidden = !cleanslide;
  for (const id of ["tissueMaskDrop", "rgbDrop"]) $(id).hidden = cleanslide;
  $("tissueMaskInfo").hidden = cleanslide || !state.tissueMask;
  $("rgbInfo").hidden = cleanslide || !state.rgb;
  $("cleanslideHint").hidden = !cleanslide;

  const mirrored = isMirrored(flipValue());
  $("mirroredValue").textContent = mirrored === null ? "Not set" : mirrored ? "Yes" : "No";

  const errors = Object.values(currentErrors());
  const anything = Object.values(state).some(Boolean);
  $("exportMessage").hidden = !anything || !errors.length;
  $("exportMessage").textContent = errors.length > 1 ? `${errors[0]} (${errors.length - 1} more)` : errors[0] ?? "";
  $("runButton").disabled = busy || pendingLoads > 0 || errors.length > 0;

  $("emptyState").hidden = Boolean(state.mri || state.histology || result.grid);
  if (exported) {
    exported = null;
    renderResults();
    if (!result.overlay) $("outputSection").open = false;
    log.log("Inputs changed; export again for an up-to-date command.", "info");
  }
  drawMri();
  drawHistology();
}

function setBusy(value) {
  busy = value;
  for (const field of Object.values(fields)) field.disabled = value;
  for (const id of ["clearMri", "clearHistology", "clearBrainMask"]) $(id).disabled = value;
  // A loading example keeps its own Cancel; the menu disables itself while it loads.
  if (!exampleLoading) exampleControl.disabled = value;
  resultField.disabled = value;
  for (const id of [...Object.keys(LOADERS), ...RESULT_CONTROLS, "clearResult", "orientation", "rotation", "rotateCcw", "rotateCw", "flip", "pixelSize", "pixelConfirm", "applyPixelHint", "cleanslide", "threshold", "cleanView", "profile", "ransacSampleSize"]) $(id).disabled = value;
  // Stain colour stays unavailable without a matching colour slide, busy or not.
  if (!value) updateColourOptions();
  // The tile size belongs to the 2D checkerboard sheet view only.
  $("checkerTile").disabled = value || $("sheetMode").value !== "checkerboard";
  results.inert = value;
  $("runButton").disabled = value || pendingLoads > 0 || Object.keys(currentErrors()).length > 0;
}

const results = createResultList({
  element: $("resultList"),
  onView: (_stage, item) => {
    if (item.kind === "overlay") {
      showOverlay(true);
      centreOnSheet();
      return;
    }
    const command = renderCommand({ id: `${item.kind}Text`, command: item.text, label: item.description });
    info.open(item.description, [command.root], { wide: true });
  },
  onVisibilityChange: (_stage, visible) => showOverlay(visible),
  onDownload: (_stage, item) => downloadFile(item.file),
});

// The Output rows: the exported command and sidecar, then the histology overlay.
function renderResults() {
  const rows = { ...(exported?.results ?? {}) };
  if (result.overlay) {
    rows.overlay = { description: `Histology in MRI space · ${result.overlay.file.name}`, file: result.overlay.file, kind: "overlay", visible: result.overlay.visible, viewable: true };
  }
  results.render(rows);
}

function exportRun() {
  const errors = Object.values(gridErrors());
  if (errors.length) throw new Error(errors[0]);
  const run = buildRun(formState());
  const script = `#!/usr/bin/env bash\n# Written by ${APP.title} ${APP.version}. Run where histo2mri is installed, next to the input files.\nset -euo pipefail\n${run.command}\n`;
  const commandFile = new File([script], "histo2mri_register.sh", { type: "text/x-shellscript" });
  const sidecarFile = new File([run.sidecarText], run.sidecarName, { type: "application/json" });
  exported = {
    run,
    results: {
      command: { description: "histo2mri register command", file: commandFile, text: run.command, kind: "command", viewable: true },
      sidecar: { description: `BIDS sidecar · ${run.sidecarName}`, file: sidecarFile, text: run.sidecarText.trim(), kind: "sidecar", viewable: true },
    },
  };
  renderResults();
  $("outputSection").open = true;
  progress.end("Command and sidecar ready");
  status(`Command and sidecar ready · mirrored: ${run.mirrored ? "yes" : "no"}`);
  log.log(run.command, "info");
  return {
    artifacts: [{ role: "command", file: commandFile }, { role: "sidecar", file: sidecarFile }],
    provenance: { app: APP.id, version: APP.version, argv: run.argv, sidecar: run.sidecar, registration: "not run; the command runs histo2mri outside the browser" },
  };
}

$("runButton").addEventListener("click", () => {
  if (busy || pendingLoads) return;
  try {
    exportRun();
  } catch (error) {
    status(error.message, true);
  }
});
$("cancelButton").addEventListener("click", () => {
  exampleControl.cancel();
  current?.abort();
});

// --- Drawing: the MRI slice and the mounted section, letterboxed with edge labels.
function token(name) {
  return getComputedStyle($("viewer")).getPropertyValue(name).trim();
}

function prepareCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
  const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.clearRect(0, 0, width, height);
  return { context, width, height, ratio };
}

// The largest rectangle of this aspect that fits, leaving room for the edge labels.
function fit(width, height, contentWidth, contentHeight, margin) {
  const scale = Math.min((width - 2 * margin) / contentWidth, (height - 2 * margin) / contentHeight);
  const w = contentWidth * scale;
  const h = contentHeight * scale;
  return { x: (width - w) / 2, y: (height - h) / 2, w, h, scale };
}

function drawLabels(context, box, labels, ratio) {
  const size = 12 * ratio;
  context.font = `600 ${size}px Inter, system-ui, sans-serif`;
  context.textAlign = "center";
  context.textBaseline = "middle";
  const half = size * 0.8;
  const places = {
    left: [Math.max(half, box.x - half - 2 * ratio), box.y + box.h / 2],
    right: [Math.min(context.canvas.width - half, box.x + box.w + half + 2 * ratio), box.y + box.h / 2],
    top: [box.x + box.w / 2, Math.max(half, box.y - half - 2 * ratio)],
    bottom: [box.x + box.w / 2, Math.min(context.canvas.height - half, box.y + box.h + half + 2 * ratio)],
  };
  for (const [edge, letter] of Object.entries(labels)) {
    const [x, y] = places[edge];
    context.fillStyle = token("--nd-color-surface");
    context.fillRect(x - half, y - half, 2 * half, 2 * half);
    context.fillStyle = token("--nd-color-text");
    context.fillText(letter, x, y);
  }
}

function sliceImage(slice, [low, high]) {
  const canvas = document.createElement("canvas");
  canvas.width = slice.width;
  canvas.height = slice.height;
  const context = canvas.getContext("2d");
  const image = context.createImageData(slice.width, slice.height);
  const scale = 255 / (high - low);
  for (let i = 0; i < slice.data.length; i++) {
    const value = Math.max(0, Math.min(255, (slice.data[i] - low) * scale));
    image.data[4 * i] = value;
    image.data[4 * i + 1] = value;
    image.data[4 * i + 2] = value;
    image.data[4 * i + 3] = 255;
  }
  context.putImageData(image, 0, 0);
  return canvas;
}

function drawMri() {
  if (sheetView()) {
    drawSheet();
    return;
  }
  $("mriSlice").setAttribute("aria-label", "MRI slice in the cutting plane");
  $("mriPanelTitle").textContent = geometry ? `MRI ${$("orientation").value} slice` : "MRI slice";
  const { context, width, height, ratio } = prepareCanvas($("mriSlice"));
  if (!state.mri || !geometry) return;
  const z = Number($("sliceIndex").value);
  const slice = extractSlice(state.mri.data, state.mri.dims, geometry, z);
  const box = fit(width, height, slice.width * geometry.spacing[0], slice.height * geometry.spacing[1], 22 * ratio);
  context.imageSmoothingEnabled = false;
  context.drawImage(sliceImage(slice, state.mri.range), box.x, box.y, box.w, box.h);
  drawLabels(context, box, edgeLabels(geometry), ratio);
}

let previewCanvas = null;
let previewSource = null;
function histologyCanvas(image) {
  if (previewSource === image) return previewCanvas;
  previewCanvas = document.createElement("canvas");
  previewCanvas.width = image.width;
  previewCanvas.height = image.height;
  previewCanvas.getContext("2d").putImageData(new ImageData(image.data, image.width, image.height), 0, 0);
  previewSource = image;
  return previewCanvas;
}

// The cleaning preview (src/clean-preview.js) of the section's preview at the current threshold
// and pixel size. The first one for a preview is made at once; later ones (a threshold being
// typed) wait for a pause, and the panel keeps the previous one meanwhile. The file and its
// preview are only read.
const CLEAN_DELAY_MS = 150;
const cleaned = { preview: null, key: "", result: null, timer: 0 };
function cleaningInputs() {
  const threshold = parseBackgroundThreshold($("threshold").value);
  const pixel = parsePixelSize($("pixelSize").value).values;
  if (threshold.error) return { problem: "needs a valid threshold" };
  if (!pixel || pixel.length !== 1) return { problem: "needs one pixel size" };
  return { threshold: threshold.value === "auto" ? "auto" : Number(threshold.value), pixelUm: pixel[0] };
}

function computeCleaning(section, inputs, key) {
  const started = performance.now();
  const result = cleanPreview(section.preview, { pixelUm: inputs.pixelUm, fullWidth: section.width, fullHeight: section.height, threshold: inputs.threshold });
  // One image object per style, so the drawn canvas is reused across redraws.
  result.images = Object.fromEntries(["rgb", "grey"].map((style) => [style, { width: result.width, height: result.height, data: result[style] }]));
  Object.assign(cleaned, { preview: section.preview, key, result });
  const { info } = result;
  log.log(`Cleaning preview: threshold ${info.backgroundThreshold}${inputs.threshold === "auto" ? " (auto)" : ""}, ${info.previewPixelUm.toFixed(1)} µm preview pixels, tissue ${info.maskAreaPx} px, crop ${result.width}×${result.height} from ${result.origin.join(",")}, ${Math.round(performance.now() - started)} ms`, "info");
  return result;
}

function cleaningFor(section) {
  const inputs = cleaningInputs();
  if (inputs.problem) return { problem: inputs.problem };
  const key = `${inputs.threshold}|${inputs.pixelUm}`;
  if (cleaned.preview === section.preview && cleaned.key === key) return { result: cleaned.result };
  clearTimeout(cleaned.timer);
  if (cleaned.preview !== section.preview) return { result: computeCleaning(section, inputs, key) };
  cleaned.timer = setTimeout(() => {
    if (state.histology?.info === section && $("cleanslide").checked) {
      computeCleaning(section, inputs, key);
      drawHistology();
    }
  }, CLEAN_DELAY_MS);
  return { result: cleaned.result };
}

const CLEAN_LABELS = { rgb: "cleaned RGB", grey: "inverted grey" };
function drawHistology() {
  // In the sheet view drawMri paints both panels.
  if (sheetView()) return;
  $("histologyPreview").setAttribute("aria-label", "Histology after rotation and flip");
  const { context, width, height, ratio } = prepareCanvas($("histologyPreview"));
  const section = state.histology?.info;
  const parts = [];
  if (rotationValue() === null) parts.push("rotation");
  if (flipValue() === null) parts.push("flip");
  const unset = section && parts.length ? ` · ${parts.join(", ")} not set` : "";
  // With --cleanslide the panel shows the approximate cleaned section; raw otherwise.
  const style = $("cleanslide").checked ? $("cleanView").value : "raw";
  let image = section?.preview ?? null;
  let title = "Histology as mounted";
  delete $("histologyPreview").dataset.cleanThreshold;
  if (image && style !== "raw") {
    let cleaning;
    try {
      cleaning = cleaningFor(section);
    } catch (error) {
      cleaning = { problem: "failed (see the log)" };
      log.log(`Cleaning preview: ${error.message}`, "error");
    }
    if (cleaning.result) {
      image = cleaning.result.images[style];
      title = `Cleaning preview (approx.) · ${CLEAN_LABELS[style]}`;
      $("histologyPreview").dataset.cleanThreshold = String(cleaning.result.info.backgroundThreshold);
    } else {
      title = `Cleaning preview ${cleaning.problem} · raw slide shown`;
    }
  }
  $("histologyPanelTitle").textContent = `${title}${unset}`;
  if (!image) return;
  const pixel = parsePixelSize($("pixelSize").value).values ?? [1];
  const [sx, sy = sx] = pixel;
  const degrees = rotationValue() ?? 0;
  const flip = flipValue() ?? "";
  // The image's extent in slide pixels: the preview is downsampled, the cleaned one also cropped.
  const physicalWidth = image.width * (section.width / section.preview.width) * sx;
  const physicalHeight = image.height * (section.height / section.preview.height) * sy;
  const [extentWidth, extentHeight] = rotatedExtent(physicalWidth, physicalHeight, degrees);
  const box = fit(width, height, extentWidth, extentHeight, 22 * ratio);
  // Rotation first (counter-clockwise on screen), then the flip: the order histo2mri applies.
  context.save();
  context.translate(box.x + box.w / 2, box.y + box.h / 2);
  context.scale(flip.includes("x") ? -1 : 1, flip.includes("y") ? -1 : 1);
  context.rotate((-degrees * Math.PI) / 180);
  const drawWidth = physicalWidth * box.scale;
  const drawHeight = physicalHeight * box.scale;
  context.drawImage(histologyCanvas(image), -drawWidth / 2, -drawHeight / 2, drawWidth, drawHeight);
  context.restore();
  if (geometry) drawLabels(context, box, edgeLabels(geometry), ratio);
}

new ResizeObserver(() => {
  drawMri();
  drawHistology();
}).observe(document.querySelector(".nd-viewer-panel-grid"));

// --- The 3D panel: the MRI with the histology over it. Every change to the
// panel's volumes runs in one queue, so a reload and an overlay never interleave.
let viewerQueue = Promise.resolve();
function inViewer(task) {
  const run = viewerQueue.then(task);
  viewerQueue = run.catch(() => {});
  return run;
}

function showVolumes(signal) {
  return inViewer(async () => {
    roles.mri = roles.overlay = null;
    if (!state.mri) {
      if (attached) await viewer.removeAllVolumes?.();
      await buildOverlay();
      return;
    }
    await viewerReady();
    await viewer.loadVolumes([{ url: state.mri.file, name: state.mri.file.name, colormap: "gray" }]);
    roles.mri = viewer.volumes[0] ?? null;
    if (mriOpacity < 1) await viewer.setVolume(volumeIndex(roles.mri), { opacity: mriOpacity });
    signal?.throwIfAborted();
    syncCrosshair();
    await buildOverlay();
  });
}

// Set while the app itself moves the crosshair, so its locationChange is not fed back to the slider.
let movingCrosshair = false;
function moveCrosshair(voxel, affine = baseAffine()) {
  movingCrosshair = true;
  try {
    viewer.crosshairPos = viewer.model.mm2scene(voxelToWorld(affine, voxel));
  } catch (error) {
    log.log(`Crosshair not moved: ${error.message}`, "warning");
  } finally {
    movingCrosshair = false;
  }
}

// A crosshair moved in the 3D panel moves the slider to its slice along the cutting axis. NiiVue's
// own `vox` counts voxels of its RAS-reoriented copy, so the location's mm is mapped back to the
// stored voxel through the affine the crosshair is placed with. The slider does not move the
// crosshair back.
function followCrosshair(location) {
  const mm = location?.mm;
  if (movingCrosshair || !state.mri || !location?.vox || !mm || mm.length < 3) return;
  const active = activeSliceGeometry();
  if (!active) return;
  const ijk = worldToVoxel(baseAffine(), Array.from(mm).slice(0, 3).map(Number));
  if (!ijk?.every(Number.isFinite)) return;
  const depth = active.size[2];
  const z = Math.min(depth - 1, Math.max(0, Math.round(sliceFromVoxel(active, state.mri.dims, ijk))));
  const slider = $("sliceIndex");
  if (z === Number(slider.value)) return;
  slider.value = String(z);
  showSlice();
}

// The voxel-to-world matrix NiiVue placed the MRI with (it may read qform where the file
// parser reads sform); the overlay copies it, so both sit on the same voxels.
function baseAffine() {
  const affine = roles.mri?.hdr?.affine;
  const rows = affine?.length === 4 ? Array.from(affine, (row) => Array.from(row, Number)) : null;
  return rows?.every((row) => row.length === 4 && row.every(Number.isFinite)) ? rows : Array.from(state.mri.affine, (row) => Array.from(row));
}

// The crosshair goes to the slider's slice, at the sheet's in-plane centre when the run's sheet is
// shown on its MRI and at the slice centre otherwise.
function syncCrosshair() {
  const active = activeSliceGeometry();
  if (!active || !state.mri || !attached || !viewer.volumes.length) return;
  const [width, height] = active.size;
  const [x, y] = matchedSheet() && result.centre ? result.centre : [(width - 1) / 2, (height - 1) / 2];
  moveCrosshair(voxelIndex(active, state.mri.dims, x, y, Number($("sliceIndex").value)));
}

// --- Registration result: the transform grid, its 2D sheet, and the histology in the 3D panel.
const RESULT_CONTROLS = ["panelView", "sheetMode", "sheetWeight", "checkerTile", "mriOpacity", "overlayColour"];
// The 2D sheet opens on the checkerboard, as histo2mri's own QC does.
const DEFAULT_SHEET_MODE = "checkerboard";
const SHEET_LABELS = { blend: "Blend", checkerboard: "Checkerboard", mri: "MRI" };
let overlayVisible = true;

// The transform grid is unpacked and the sheet rasterised in a worker; each request is answered once.
let worker = null;
let requests = 0;
const pending = new Map();
function callWorker(message, transfer = []) {
  if (!worker) {
    worker = new Worker(new URL("./result-worker.js", import.meta.url), { type: "module" });
    worker.onmessage = ({ data }) => {
      const request = pending.get(data.id);
      if (!request) return;
      pending.delete(data.id);
      if (data.error) request.reject(new Error(data.error));
      else request.resolve(data);
    };
    worker.onerror = (event) => {
      event.preventDefault();
      for (const request of pending.values()) request.reject(new Error(event.message || "The result reader stopped."));
      pending.clear();
      worker?.terminate();
      worker = null;
    };
  }
  const id = ++requests;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ ...message, id }, transfer);
  });
}

function checkerTile() {
  const value = Number($("checkerTile").value);
  return Number.isFinite(value) && value > 0 ? Math.round(value) : CHECKER_TILE;
}

function sheetView() {
  return Boolean(result.grid) && $("panelView").value === "sheet";
}

const shortName = (name, max = 48) => (name.length > max ? `${name.slice(0, max - 1)}…` : name);

async function openResult(file, signal) {
  if (!file.size) throw new Error(`${file.name} is empty.`);
  const buffer = await file.arrayBuffer();
  signal?.throwIfAborted();
  const { grid } = await callWorker({ type: "read", buffer }, [buffer]);
  signal?.throwIfAborted();
  Object.assign(result, { file, grid, match: null, mriGrey: mriGrey(grid), stain: null, grey: null, centre: sheetCentre(grid), span: sheetSliceSpan(grid) });
  showInfo("resultInfo", `${file.name} · v${grid.version} · ${grid.orientation} · ${grid.validCount} sheet pixels`);
  $("clearResult").hidden = false;
  resultField.setHasFiles(true);
  resultField.setText(file.name);
  reportFiles(resultField.input, file);
  $("resultControls").hidden = false;
  $("resultSection").open = true;
  $("panelView").value = "sheet";
  $("sheetMode").value = DEFAULT_SHEET_MODE;
  $("overlayColour").value = "grey";
  colourChosen = false;
  log.log(`${file.name}: ${grid.orientation} run of ${grid.histoSource || "a section"} on ${grid.mriSource || "an MRI"}; canvas ${grid.width}×${grid.height}, MRI ${grid.mriSize.join("×")}`, "info");
  await updateStain({ redraw: false });
  updateSheetControls();
  changed();
  await refreshOverlay();
}

function clearResult() {
  if (busy) return;
  Object.assign(result, { file: null, grid: null, match: null, mriGrey: null, stain: null, grey: null, centre: null, span: null });
  showInfo("resultInfo", null);
  $("clearResult").hidden = true;
  resultField.setHasFiles(false);
  resultField.setText(RESULT_TEXT);
  reportFiles(resultField.input, null);
  $("resultControls").hidden = true;
  $("sheetMode").value = DEFAULT_SHEET_MODE;
  $("overlayColour").value = "grey";
  colourChosen = false;
  setMriOpacity(1);
  updateColourOptions();
  updateResultMessage();
  updateSheetControls();
  changed();
  void refreshOverlay();
  status("Result removed");
}
$("clearResult").addEventListener("click", clearResult);

// Histology colours per canvas pixel: the stain when a matching colour slide is loaded, else grey
// (inverted when the Colour menu asks for it).
function resultColours() {
  if ($("overlayColour").value === "stain" && result.stain) return result.stain.colours;
  const invert = $("overlayColour").value === "grey-inverted";
  if (result.grey?.invert !== invert) result.grey = { invert, colours: greyColours(result.grid, { invert }) };
  return result.grey.colours;
}

// Stain colour needs the run's slide in colour: the RGB histology, or the section when it is
// the colour slide (the raw one is recognised by its size and placed with crop_origin_xy).
const colourImages = new WeakMap();
async function updateStain({ redraw = true } = {}) {
  const before = result.stain;
  result.stain = null;
  if (result.grid) {
    const sources = [];
    if (state.rgb && !$("cleanslide").checked) {
      try {
        state.rgb.info ??= await readHistologyOffThread(state.rgb.file);
        sources.push({ name: state.rgb.file.name, info: state.rgb.info });
      } catch (error) {
        log.log(`${state.rgb.file.name}: ${error.message}`, "warning");
      }
    }
    if (state.histology?.info.preview) sources.push({ name: state.histology.file.name, info: state.histology.info });
    for (const { name, info } of sources) {
      if (!info?.preview) continue;
      if (!colourImages.has(info.preview)) colourImages.set(info.preview, isColourImage(info.preview.data));
      if (!colourImages.get(info.preview)) continue;
      const stain = stainColours(result.grid, info);
      if (stain.coverage < 0.9) {
        log.log(`${name}: only ${(stain.coverage * 100).toFixed(1)}% of the sheet falls on it, so it is not the run's slide`, "warning");
        continue;
      }
      result.stain = { ...stain, name };
      log.log(`Stain colour from ${name} (${stain.frame}; ${(stain.coverage * 100).toFixed(1)}% of the sheet)`, "info");
      break;
    }
  }
  updateColourOptions();
  if (redraw && result.grid && before !== result.stain) {
    drawMri();
    drawHistology();
    await refreshOverlay();
  }
}

function updateColourOptions() {
  const select = $("overlayColour");
  select.querySelector('option[value="stain"]').disabled = !result.stain;
  if (!result.stain && select.value === "stain") select.value = "grey";
  else if (result.stain && !colourChosen) select.value = "stain";
  $("colourHint").hidden = !result.grid;
  $("colourHint").textContent = result.stain ? `Stain from ${shortName(result.stain.name)}` : "Load the run's colour slide for stain colour.";
}

function updateResultMessage() {
  const message = $("resultMessage");
  let text = "";
  let kind = "warning";
  if (result.grid && !state.mri) text = `Load the run's MRI (${shortName(result.grid.mriSource || "T1w", 40)}) to see it in 3D.`;
  else if (result.grid && result.match && !result.match.ok) {
    text = "This is not the run's MRI, so the 3D overlay is off. See the log.";
    kind = "error";
  }
  message.className = `nd-message ${kind}`;
  message.textContent = text;
  message.hidden = !text;
}

function updateSheetControls() {
  $("sheetWeight").closest(".nd-field").hidden = $("sheetMode").value !== "blend";
  $("sheetWeightValue").textContent = `${Math.round(Number($("sheetWeight").value) * 100)}%`;
  // The tile size sits under Sheet view and is enabled with the 2D checkerboard only.
  $("checkerTile").disabled = busy || $("sheetMode").value !== "checkerboard";
  $("checkerTileValue").textContent = `${checkerTile()} px`;
  updateSliceLabel();
}

// The registered sheet, row 0 at the top as on the mounting preview: the chosen view on the
// left, the histology on the sheet beside it.
function drawSheet() {
  const mode = $("sheetMode").value;
  const colours = resultColours();
  $("mriPanelTitle").textContent = `Registered sheet · ${SHEET_LABELS[mode]}`;
  $("histologyPanelTitle").textContent = "Histology on the sheet";
  $("mriSlice").setAttribute("aria-label", `Registered sheet, ${SHEET_LABELS[mode]}`);
  $("histologyPreview").setAttribute("aria-label", "Histology on the registered sheet");
  paintSheet($("mriSlice"), composeSheet(result.grid, { colours, mri: result.mriGrey, mode, weight: Number($("sheetWeight").value), tile: checkerTile() }));
  paintSheet($("histologyPreview"), composeSheet(result.grid, { colours, mri: result.mriGrey, mode: "histology" }));
}

function paintSheet(canvas, rgba) {
  const { width: columns, height: rows } = result.grid;
  const { context, width, height, ratio } = prepareCanvas(canvas);
  const image = document.createElement("canvas");
  image.width = columns;
  image.height = rows;
  image.getContext("2d").putImageData(new ImageData(rgba, columns, rows), 0, 0);
  const box = fit(width, height, columns, rows, 8 * ratio);
  context.imageSmoothingEnabled = false;
  context.drawImage(image, box.x, box.y, box.w, box.h);
}

$("panelView").addEventListener("change", () => {
  updateSheetControls();
  if (matchedSheet()) centreOnSheet();
  else updateGeometry();
  changed();
});
$("sheetMode").addEventListener("change", () => {
  updateSheetControls();
  drawMri();
});
$("sheetWeight").addEventListener("input", () => {
  updateSheetControls();
  drawMri();
});
// The tile size only redraws the 2D sheet; the 3D overlay is always solid.
$("checkerTile").addEventListener("input", () => {
  updateSheetControls();
  drawMri();
});
// The MRI's opacity in the 3D panel: lowered, the histology sheet shows inside the volume.
function setMriOpacity(value) {
  mriOpacity = Math.max(0, Math.min(1, value));
  $("mriOpacity").value = String(mriOpacity);
  $("mriOpacityValue").textContent = `${Math.round(mriOpacity * 100)}%`;
  const index = volumeIndex(roles.mri);
  if (index >= 0) void viewer.setVolume(index, { opacity: mriOpacity });
}
$("mriOpacity").addEventListener("input", () => setMriOpacity(Number($("mriOpacity").value)));
$("overlayColour").addEventListener("change", () => {
  colourChosen = $("overlayColour").value !== "stain";
  drawMri();
  void refreshOverlay();
});

function refreshOverlay() {
  return inViewer(buildOverlay);
}

// Runs in the viewer queue: drop the old overlay, check the MRI against the grid, and write the
// sheet into the MRI's voxel grid as RGBA (alpha 0 off the sheet) on top of it.
async function buildOverlay() {
  const hadOverlay = Boolean(result.overlay);
  let newlyMatched = false;
  try {
    const index = volumeIndex(roles.overlay);
    if (index >= 0) await viewer.removeVolume(index);
    roles.overlay = null;
    result.overlay = null;
    const previous = result.match;
    result.match = result.grid && state.mri ? matchMri(result.grid, state.mri.affine, state.mri.dims) : null;
    newlyMatched = Boolean(result.match?.ok) && !previous?.ok;
    updateResultMessage();
    // A grid just matched to its MRI: the slider takes the run's cutting plane, on the sheet's centre.
    updateSliceSlider({ recentre: newlyMatched && matchedSheet() });
    if (result.match && !result.match.ok && result.match.reason !== previous?.reason) status(result.match.reason, true);
    if (!result.match?.ok || !attached || !roles.mri) return;
    const colour = $("overlayColour").value === "stain" && result.stain ? "Stain" : $("overlayColour").value === "grey-inverted" ? "GreyInverted" : "Grey";
    const stem = (result.grid.sectionId || "section").replace(/[^\w.-]+/g, "_");
    const name = `${stem}_desc-histologySheet${colour}_rgba.nii`;
    const started = performance.now();
    const reply = await callWorker({
      type: "overlay",
      grid: result.grid,
      geometry: result.match.geometry,
      dims: Array.from(state.mri.dims),
      affine: baseAffine(),
      sourceHeader: state.mri.headerBytes,
      colours: resultColours(),
      extent: OVERLAY_EXTENT,
      name: "histo2mri histology overlay",
    });
    const file = new File([reply.nifti], name, { type: "application/octet-stream" });
    await viewer.addVolume({ url: file, name, opacity: overlayVisible ? histologyOpacity : 0 });
    roles.overlay = viewer.volumes.at(-1) ?? null;
    result.overlay = { file, centreVoxel: reply.centreVoxel, get visible() { return overlayVisible; } };
    log.log(`Histology overlay ${name}: curved sheet, ${reply.voxels} voxels in a ${reply.size.join("×")} box from voxel ${reply.origin.join(",")}, slices ${reply.zRange.join("–")}, ${Math.round(performance.now() - started)} ms`, "info");
    if (!hadOverlay || newlyMatched) centreOnSheet();
    if (!hadOverlay) $("outputSection").open = true;
  } catch (error) {
    status(`The histology overlay was not drawn: ${error.message}`, true);
  } finally {
    syncOpacitySlider();
    if (hadOverlay || result.overlay) renderResults();
  }
}

// The slider jumps to the sheet's centre slice (along whichever cutting plane it steps through)
// and the crosshair to the sheet's centre.
function centreOnSheet() {
  if (!result.grid || !result.match?.ok || !state.mri) return;
  const centreVoxel = result.overlay?.centreVoxel ?? voxelIndex(result.match.geometry, state.mri.dims, ...result.centre);
  const active = activeSliceGeometry();
  if (active) {
    const slider = $("sliceIndex");
    slider.value = String(Math.min(active.size[2] - 1, Math.max(0, Math.round(sliceFromVoxel(active, state.mri.dims, centreVoxel)))));
    showSlice();
  }
  if (attached && viewer.volumes.length) moveCrosshair(centreVoxel);
}

function showOverlay(visible) {
  overlayVisible = visible;
  const index = volumeIndex(roles.overlay);
  if (index >= 0) void viewer.setVolume(index, { opacity: visible ? histologyOpacity : 0 });
  renderResults();
}

// --- Browser agents: the same inputs and fields, then the export.
registerAppAutomation({
  app: APP.id,
  operations: {
    "export-command": async ({ inputs, parameters, signal }) => {
      // The operation's inputs are the whole case: nothing loaded before carries over.
      await enqueue(async () => {
        await resetCase();
        await readBrainMask(inputs.brainMask[0]);
        await openMri(inputs.mri[0], signal);
        await openHistology(inputs.section[0], signal);
      });
      if (inputs.tissueMask?.[0]) await loadTissueMask(inputs.tissueMask[0]);
      $("orientation").value = parameters.orientation;
      $("rotation").value = String(parameters.rotation);
      $("flip").value = parameters.flip === "" ? "none" : parameters.flip;
      $("pixelSize").value = parameters.pixelSizeUm.join(" ");
      $("pixelConfirm").checked = true;
      pixelOrigin = "manual";
      $("cleanslide").checked = Boolean(parameters.cleanslide);
      $("threshold").value = parameters.backgroundThreshold ?? DEFAULT_BACKGROUND_THRESHOLD;
      $("profile").value = parameters.profile ?? "default";
      $("ransacSampleSize").value = String(parameters.ransacSampleSize ?? DEFAULT_RANSAC_SAMPLE_SIZE);
      updateGeometry({ recentre: true });
      changed();
      signal?.throwIfAborted();
      return exportRun();
    },
  },
});

window.addEventListener("pagehide", () => {
  exampleControl.destroy();
  current?.abort();
  worker?.terminate();
});
changed();

export default Object.freeze({ workspace, toolbar, log, info, results });
