
"use strict";

const $ = (id) => document.getElementById(id);

let modelReady = false;
let generating = false;
let lastOutput = "";

const promptInput = $("prompt");
const contextInput = $("context-input");
const generateButton = $("generate-button");
const copyButton = $("copy-button");
const result = $("result");


// ============================================================
// Interface utilities
// ============================================================

function updateGenerateButton() {
    generateButton.disabled =
        !modelReady ||
        generating ||
        !promptInput.value.trim();
}

function setStatus(text, className = "") {
    $("status").textContent = text;
    $("status").className = `status ${className}`;
}

function showError(message) {
    $("error").textContent = message;
    $("error").hidden = !message;
}

function formatCount(value) {
    if (value == null || !Number.isFinite(Number(value))) {
        return "—";
    }

    const number = Number(value);

    if (number >= 1e9) {
        return `${(number / 1e9).toFixed(2)}B`;
    }

    if (number >= 1e6) {
        return `${(number / 1e6).toFixed(2)}M`;
    }

    if (number >= 1e3) {
        return `${(number / 1e3).toFixed(2)}K`;
    }

    return number.toLocaleString();
}

function resetPerformance() {
    $("speed").textContent = "—";
    $("latency").textContent = "—";
    $("generated-tokens").textContent = "—";
    $("stop-reason").textContent = "";
}

function showPlaceholder(message) {
    const span = document.createElement("span");

    span.className = "placeholder";
    span.textContent = message;

    result.replaceChildren(span);
}

function getErrorMessage(data, fallback) {
    if (typeof data?.detail === "string") {
        return data.detail;
    }

    if (Array.isArray(data?.detail)) {
        return data.detail.map((item) => {
            const field = item.loc?.slice(1).join(".") || "Input";
            return `${field}: ${item.msg}`;
        }).join("; ");
    }

    return fallback;
}


// ============================================================
// Model metadata
// ============================================================

async function loadModelInfo() {
    modelReady = false;

    setStatus("● Connecting", "");
    updateGenerateButton();

    try {
        const response = await fetch("/api/model", {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error("Model is unavailable.");
        }

        const model = await response.json();

        $("parameters").textContent =
            formatCount(model.parameters);

        $("training-tokens").textContent =
            formatCount(model.training_tokens);

        $("perplexity").textContent =
            model.perplexity != null &&
            Number.isFinite(Number(model.perplexity))
                ? Number(model.perplexity).toFixed(2)
                : "—";

        $("device").textContent =
            String(model.device || "Unknown").toUpperCase();

        $("layers").textContent =
            `${model.layers} layers`;

        $("heads").textContent =
            `${model.attention_heads} attention heads`;

        $("context").textContent =
            `${model.context_length}-token context`;

        $("vocabulary").textContent =
            `${Number(model.vocab_size).toLocaleString()} vocabulary`;

        modelReady = true;

        showError("");
        setStatus("● Model ready", "ready");

    } catch (error) {
        modelReady = false;

        setStatus("● Offline", "offline");
        showError(error.message);
    }

    updateGenerateButton();
}


// ============================================================
// Answer generation
// ============================================================

async function generateText() {
    if (!modelReady || generating) return;

    const prompt = promptInput.value.trim();
    const context = contextInput.value.trim();

    if (!prompt) return;

    const request = {
        prompt: prompt,
        context: context,

        max_new_tokens: Number(
            $("max-tokens").value
        ),

        temperature: Number(
            $("temperature").value
        ),

        top_k: Number(
            $("top-k").value
        ),

        top_p: Number(
            $("top-p").value
        ),

        repetition_penalty: Number(
            $("repetition-penalty").value
        ),

        no_repeat_ngram_size: Number(
            $("no-repeat-ngram").value
        ),

        seed: Number(
            $("seed").value
        )
    };

    if (
        !$("seed").value.trim() ||
        !Number.isInteger(request.seed) ||
        request.seed < 0 ||
        request.seed > 4294967295
    ) {
        showError(
            "Enter a valid random seed between 0 and 4294967295."
        );

        return;
    }

    generating = true;
    lastOutput = "";

    updateGenerateButton();

    generateButton.textContent = "Generating...";
    copyButton.disabled = true;

    promptInput.disabled = true;
    contextInput.disabled = true;

    setStatus("● Generating", "ready");

    showError("");
    resetPerformance();
    showPlaceholder("Generating answer...");

    try {
        const response = await fetch("/api/generate", {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(request)
        });

        let data;

        try {
            data = await response.json();
        } catch {
            throw new Error(
                `Server returned an invalid response (${response.status}).`
            );
        }

        if (!response.ok) {
            throw new Error(
                getErrorMessage(
                    data,
                    "Generation request failed."
                )
            );
        }

        const answer = String(
            data.answer ?? data.completion ?? ""
        ).trim();

        if (answer) {
            const answerSpan = document.createElement("span");

            answerSpan.className = "completion-text";
            answerSpan.textContent = answer;
            answerSpan.style.whiteSpace = "pre-wrap";

            result.replaceChildren(answerSpan);

            lastOutput = answer;
            copyButton.disabled = false;

        } else {
            showPlaceholder(
                "The model returned an empty answer. " +
                "Try another question or generation setting."
            );
        }

        $("speed").textContent =
            Number.isFinite(data.tokens_per_second)
                ? `${data.tokens_per_second.toFixed(1)} t/s`
                : "—";

        $("latency").textContent =
            Number.isFinite(data.generation_seconds)
                ? `${(data.generation_seconds * 1000).toFixed(0)} ms`
                : "—";

        $("generated-tokens").textContent =
            data.generated_tokens ?? "—";

        $("stop-reason").textContent =
            data.stopped_on_eos
                ? "Generation ended naturally (EOS)."
                : "Maximum token limit reached.";

    } catch (error) {
        showError(error.message);

        showPlaceholder(
            "Unable to generate an answer. Please try again."
        );

    } finally {
        generating = false;

        promptInput.disabled = false;
        contextInput.disabled = false;

        generateButton.textContent = "Generate answer";

        setStatus("● Model ready", "ready");

        updateGenerateButton();
    }
}


// ============================================================
// Generation settings
// ============================================================

const sliderIds = [
    "temperature",
    "top-k",
    "top-p",
    "max-tokens",
    "repetition-penalty",
    "no-repeat-ngram"
];

for (const id of sliderIds) {
    const slider = $(id);
    const output = $(`${id}-value`);

    const updateValue = () => {
        output.textContent = slider.value;
    };

    slider.addEventListener("input", updateValue);

    updateValue();
}


// ============================================================
// Example questions
// ============================================================

document.querySelectorAll(".example").forEach((button) => {
    button.addEventListener("click", () => {
        if (generating) return;

        promptInput.value = button.dataset.prompt || "";
        contextInput.value = button.dataset.context || "";

        lastOutput = "";
        copyButton.disabled = true;

        resetPerformance();
        showError("");

        showPlaceholder(
            "The model's answer will appear here."
        );

        updateGenerateButton();

        promptInput.focus();
    });
});


// ============================================================
// Random seed
// ============================================================

$("random-seed").addEventListener("click", () => {
    if (generating) return;

    const values = new Uint32Array(1);

    crypto.getRandomValues(values);

    $("seed").value = values[0];
});


// ============================================================
// Clear workspace
// ============================================================

$("clear-button").addEventListener("click", () => {
    if (generating) return;

    promptInput.value = "";
    contextInput.value = "";

    lastOutput = "";

    showPlaceholder(
        "The model's answer will appear here."
    );

    resetPerformance();
    showError("");

    copyButton.disabled = true;
    copyButton.textContent = "Copy";

    updateGenerateButton();

    promptInput.focus();
});


// ============================================================
// Copy generated answer
// ============================================================

copyButton.addEventListener("click", async () => {
    if (!lastOutput) return;

    try {
        if (!navigator.clipboard) {
            throw new Error("Clipboard API unavailable.");
        }

        await navigator.clipboard.writeText(lastOutput);

        copyButton.textContent = "Copied";

        setTimeout(() => {
            copyButton.textContent = "Copy";
        }, 1500);

    } catch {
        showError(
            "Clipboard unavailable. Select and copy the answer manually."
        );
    }
});


// ============================================================
// Keyboard shortcuts
// ============================================================

promptInput.addEventListener(
    "input",
    updateGenerateButton
);

function handleGenerationShortcut(event) {
    if (
        event.key === "Enter" &&
        (event.metaKey || event.ctrlKey)
    ) {
        event.preventDefault();
        generateText();
    }
}

promptInput.addEventListener(
    "keydown",
    handleGenerationShortcut
);

contextInput.addEventListener(
    "keydown",
    handleGenerationShortcut
);

generateButton.addEventListener(
    "click",
    generateText
);


// ============================================================
// Theme management
// ============================================================

let savedTheme = null;

try {
    savedTheme = localStorage.getItem("optiweave-theme");
} catch {
    // Continue if browser storage is unavailable.
}

document.documentElement.dataset.theme =
    savedTheme === "light" ? "light" : "dark";

$("theme-button").addEventListener("click", () => {
    const current =
        document.documentElement.dataset.theme;

    const next =
        current === "dark" ? "light" : "dark";

    document.documentElement.dataset.theme = next;

    try {
        localStorage.setItem("optiweave-theme", next);
    } catch {
        // Theme still works without persistent storage.
    }
});


// ============================================================
// Initialization
// ============================================================

resetPerformance();
updateGenerateButton();
loadModelInfo();
