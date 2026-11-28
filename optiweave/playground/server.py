
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import torch

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from optiweave.llm.generate_text import TextGenerator
from optiweave.llm.sft.formatting import format_prompt


MODEL_PATH = Path(os.getenv(
    "OPTIWEAVE_MODEL_PATH",
    "/mnt/optiweave-data/checkpoints/llm/"
    "instruction_sft_2b/inference/best.pt",
))

TOKENIZER_PATH = Path(os.getenv(
    "OPTIWEAVE_TOKENIZER_PATH",
    "/mnt/optiweave-data/tokenizer/tokenizer.json",
))

STATIC_DIR = Path(__file__).parent / "static"

DEVICE = os.getenv("OPTIWEAVE_DEVICE", "cpu")
THREADS = int(os.getenv("OPTIWEAVE_THREADS", "4"))

generator = None
generation_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global generator

    torch.set_num_threads(THREADS)

    print("Loading OptiWeave instruction-tuned model...")

    generator = TextGenerator(
        checkpoint_path=MODEL_PATH,
        tokenizer_path=TOKENIZER_PATH,
        device=DEVICE,
    )

    print(
        "Model loaded:",
        f"{generator.model.num_parameters():,}",
        "parameters",
    )

    print("Inference device:", generator.device)

    yield

    generator = None


app = FastAPI(
    title="OptiWeave Playground",
    description="Experimental distributed AI research model",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=16000)
    context: str = Field(default="", max_length=16000)

    max_new_tokens: int = Field(default=100, ge=1, le=256)
    temperature: float = Field(default=0.5, ge=0, le=2)
    top_k: int = Field(default=30, ge=1, le=200)
    top_p: float = Field(default=0.9, gt=0, le=1)

    repetition_penalty: float = Field(
        default=1.2, ge=1, le=2
    )

    no_repeat_ngram_size: int = Field(
        default=3, ge=0, le=8
    )

    seed: int = Field(
        default=42, ge=0, le=4294967295
    )


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": (
            "ready" if generator is not None else "loading"
        )
    }


@app.get("/api/model")
def model_info():
    if generator is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded",
        )

    config = generator.config
    summary = generator.summary

    return {
        "name": "OptiWeave GPT",
        "architecture": "Decoder-only GPT",
        "model_type": "Instruction-tuned",
        "parameters": generator.model.num_parameters(),
        "vocab_size": config.vocab_size,
        "context_length": config.block_size,
        "layers": config.n_layer,
        "attention_heads": config.n_head,
        "embedding_dimension": config.n_embd,
        "training_tokens": summary.get("pretraining_tokens"),
        "supervised_tokens": summary.get(
            "supervised_tokens",
            summary.get("tokens_seen"),
        ),
        "validation_loss": summary.get("validation_loss"),
        "perplexity": summary.get("perplexity"),
        "device": str(generator.device),
    }


@app.post("/api/generate")
def generate_text(request: GenerationRequest):
    if generator is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded",
        )

    question = request.prompt.strip()
    context = request.context.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty",
        )

    prompt = format_prompt(question, context)

    input_tokens = len(
        generator.tokenizer.encode(
            prompt,
            add_special_tokens=False,
        ).ids
    ) + 1

    if input_tokens >= generator.config.block_size:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Formatted input contains {input_tokens} tokens. "
                "Please shorten your question or context."
            ),
        )

    if not generation_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="Model is busy. Try again shortly.",
        )

    try:
        result = generator.complete(
            prompt=prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            seed=request.seed,
            add_bos=True,
            repetition_penalty=request.repetition_penalty,
            no_repeat_ngram_size=request.no_repeat_ngram_size,
        )

        result["question"] = question
        result["context"] = context
        result["answer"] = result["completion"].strip()

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    finally:
        generation_lock.release()
