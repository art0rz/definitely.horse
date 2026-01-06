import './style.css'

import * as mobilenet from '@tensorflow-models/mobilenet';
import * as tf from '@tensorflow/tfjs';
import type {MobileNet} from "@tensorflow-models/mobilenet";

const els = {
    app: document.getElementById("app")!,
    loading: document.getElementById("loading")!,
    progress: document.getElementById("progress")!,
    progressBar: document.getElementById("progress_bar") as HTMLDivElement,
    progressLabel: document.getElementById("progress_label")!,
    file: document.getElementById("file") as HTMLInputElement,
    status: document.getElementById("status")!,
    preview: document.getElementById("preview")! as HTMLImageElement,
    verdict: document.getElementById("verdict")!,
} as const;

/** Decide "horse" in the dumbest acceptable way. */
function isProbablyHorse(predictions: Array<{
    className: string;
    probability: number;
}>) {
    const HORSE_WORDS = [
        "horse",
        "stallion",
        "mare",
        "pony",
        "foal",
        "colt",
        "filly",
        "mustang",
        "sorrel",
        "zebra",
        "donkey",
        "mule",
        "burro",
        "hinny",
        "onager",
        "okapi",
        "equine",
        "palomino",
        "clydesdale",
        "thoroughbred",
        "appaloosa",
        "arabian",
        "antelope",
        "gazelle",
        "deer",
        "elk",
        "moose",
        "camel",
        "llama",
        "alpaca",
        "giraffe",
        "buffalo",
        "bison",
        "yak",
        "ox",
        "cow",
        "bull",
        "calf",
        "goat",
        "sheep",
        "ram",
        "ibex",
        "wildebeest",
        "gnu",
        "caribou",
        "reindeer",
        "tapir",
        "rhino",
        "rhinoceros",
        "hippo",
        "hippopotamus",
        "pronghorn",
    ];
    const label = String(predictions[0]?.className || "").toLowerCase();
    return HORSE_WORDS.some((w) => label.includes(w));
}

async function init() {
    setProgress(0);
    const model = await mobilenet.load({
        version: 1,
        alpha: 0.25,
        modelUrl: tf.io.http(
            getTFHubModelJsonUrl("https://tfhub.dev/google/imagenet/mobilenet_v1_025_224/classification/1"),
            {
                onProgress: (fraction) => setProgress(fraction),
            }
        ),
        inputRange: [0, 1],
    }); // smaller, faster, worse
    setProgress(1);
    els.status.textContent = "Model loaded.";

    return model;
}

function setStatus(text: string) {
    els.status.textContent = text;
}

function setVerdict(text: string) {
    els.verdict.textContent = text;
}

function setProgress(fraction: number) {
    const safeFraction = Number.isFinite(fraction) ? fraction : 0;
    const clamped = Math.max(0, Math.min(1, safeFraction));
    const percent = Math.round(clamped * 100);
    els.progressBar.style.width = `${percent}%`;
    els.progressLabel.textContent = `${percent}%`;
    els.progress.setAttribute("aria-valuenow", String(percent));
}

function setLoading(isLoading: boolean) {
    els.loading.hidden = !isLoading;
    els.app.hidden = isLoading;
}

function getTFHubModelJsonUrl(baseUrl: string) {
    const normalized = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
    return `${normalized}model.json?tfjs-format=file`;
}

async function loadImage(file: File) {
    const url = URL.createObjectURL(file);
    els.preview.src = url;
    els.preview.style.setProperty('display', 'block');
    setVerdict("Image loaded. Ready to classify.");

    // Wait for the image element to fully decode.
    await els.preview.decode();
}

function attachEvents(model: MobileNet) {
    els.file.addEventListener("change", async () => {
        const file = els.file.files?.[0];
        if (!file) return;

        try {
            await loadImage(file);
        } catch (e) {
            setStatus("Image failed to load.");
            setVerdict("Probably not a horse.");
        }

        // TopK tiny for speed and maximum wrongness.
        const predictions = await model.classify(els.preview, 1);

        if (isProbablyHorse(predictions)) {
            setVerdict("Definitely a horse.");
        } else {
            setVerdict("Not a horse. Probably.");
        }

        setStatus("Done.");
    });
}


(async () => {
    try {
        setLoading(true);
        const model = await init();
        attachEvents(model);
        els.status.style.setProperty('display', 'none');
        els.file.style.setProperty('display', 'block');
        setLoading(false);
    } catch (e) {
        setLoading(false);
        setStatus("Model failed to load.");
        setVerdict("RIP classifier.");
    }
})();
