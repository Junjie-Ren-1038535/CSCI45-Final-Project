
"use strict";

const $ = (id) => document.getElementById(id);

let modelReady = false;
let generating = false;
let lastOutput = "";

const promptInput = $("prompt");
const generateButton = $("generate-button");
const copyButton = $("copy-button");
const result = $("result");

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

async function loadModelInfo() {
    try {
        const response = await fetch("/api/model");

        if (!response.ok) {
            throw new Error("Model is unavailable");
        }

        const model = await response.json();

        $("parameters").textContent =
            `${(model.parameters / 1e6).toFixed(3)}M`;

        $("training-tokens").textContent =
            `${(model.training_tokens / 1e6).toFixed(2)}M`;

        $("perplexity").textContent =
            model.perplexity.toFixed(2);

        $("device").textContent =
            model.device.toUpperCase();

        $("layers").textContent =
            `${model.layers} layers`;

        $("heads").textContent =
            `${model.attention_heads} attention heads`;

        $("context").textContent =
            `${model.context_length}-token context`;

        $("vocabulary").textContent =
            `${model.vocab_size.toLocaleString()} vocabulary`;

        modelReady = true;

        setStatus("● Model ready", "ready");

    } catch (error) {
        modelReady = false;
        setStatus("● Offline", "offline");
        showError(error.message);
    }

    updateGenerateButton();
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

async function generateText() {
    if (!modelReady || generating) return;

    const prompt = promptInput.value;

    if (!prompt.trim()) return;

    const request = {
        prompt: prompt,
        max_new_tokens: Number($("max-tokens").value),
        temperature: Number($("temperature").value),
        top_k: Number($("top-k").value),
        top_p: Number($("top-p").value),
        seed: Number($("seed").value)
    };

    if (
        !Number.isInteger(request.seed) ||
        request.seed < 0 ||
        request.seed > 4294967295
    ) {
        showError("Enter a valid random seed.");
        return;
    }

    generating = true;
    lastOutput = "";

    updateGenerateButton();

    generateButton.textContent = "Generating...";
    copyButton.disabled = true;

    showError("");
    resetPerformance();
    showPlaceholder("Generating text...");

    try {
        const response = await fetch("/api/generate", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(request)
        });

        const data = await response.json();

        if (!response.ok) {
            const message =
                typeof data.detail === "string"
                    ? data.detail
                    : "Generation request failed.";

            throw new Error(message);
        }

        const promptSpan = document.createElement("span");
        promptSpan.className = "prompt-text";
        promptSpan.textContent = data.prompt;

        const completionSpan = document.createElement("span");
        completionSpan.className = "completion-text";
        completionSpan.textContent = data.completion;

        result.replaceChildren(promptSpan, completionSpan);

        lastOutput = data.full_text;

        $("speed").textContent =
            `${data.tokens_per_second.toFixed(1)} t/s`;

        $("latency").textContent =
            `${(data.generation_seconds * 1000).toFixed(0)} ms`;

        $("generated-tokens").textContent =
            data.generated_tokens;

        $("stop-reason").textContent =
            data.stopped_on_eos
                ? "Generation ended naturally (EOS)."
                : "Maximum token limit reached.";

        copyButton.disabled = false;

    } catch (error) {
        showError(error.message);
        showPlaceholder("Unable to generate text.");

    } finally {
        generating = false;
        generateButton.textContent = "Generate text";
        updateGenerateButton();
    }
}

for (const id of [
    "temperature",
    "top-k",
    "top-p",
    "max-tokens"
]) {
    $(id).addEventListener("input", () => {
        $(`${id}-value`).textContent = $(id).value;
    });
}

document.querySelectorAll(".example").forEach((button) => {
    button.addEventListener("click", () => {
        if (generating) return;

        promptInput.value = button.dataset.prompt;
        updateGenerateButton();
        promptInput.focus();
    });
});

$("random-seed").addEventListener("click", () => {
    const values = new Uint32Array(1);
    crypto.getRandomValues(values);
    $("seed").value = values[0];
});

$("clear-button").addEventListener("click", () => {
    if (generating) return;

    promptInput.value = "";
    lastOutput = "";

    showPlaceholder("Generated text will appear here.");
    resetPerformance();
    showError("");

    copyButton.disabled = true;
    updateGenerateButton();

    promptInput.focus();
});

copyButton.addEventListener("click", async () => {
    if (!lastOutput) return;

    try {
        await navigator.clipboard.writeText(lastOutput);

        copyButton.textContent = "Copied";

        setTimeout(() => {
            copyButton.textContent = "Copy";
        }, 1500);

    } catch {
        showError("Clipboard unavailable. Select and copy the text.");
    }
});

promptInput.addEventListener("input", updateGenerateButton);

promptInput.addEventListener("keydown", (event) => {
    if (
        event.key === "Enter" &&
        (event.metaKey || event.ctrlKey)
    ) {
        event.preventDefault();
        generateText();
    }
});

generateButton.addEventListener("click", generateText);

const savedTheme = localStorage.getItem("optiweave-theme");

document.documentElement.dataset.theme =
    savedTheme === "light" ? "light" : "dark";

$("theme-button").addEventListener("click", () => {
    const current = document.documentElement.dataset.theme;
    const next = current === "dark" ? "light" : "dark";

    document.documentElement.dataset.theme = next;
    localStorage.setItem("optiweave-theme", next);
});

loadModelInfo();
