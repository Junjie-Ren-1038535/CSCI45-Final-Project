
import torch



def apply_repetition_controls(
    logits,
    generated_ids,
    repetition_penalty=1.0,
    no_repeat_ngram_size=0,
):

    if repetition_penalty < 1.0:
        raise ValueError("Repetition penalty must be >= 1")

    if repetition_penalty > 1.0 and generated_ids:

        unique_ids = list(set(generated_ids))

        scores = logits[:, unique_ids]

        logits[:, unique_ids] = torch.where(
            scores < 0,
            scores * repetition_penalty,
            scores / repetition_penalty,
        )

    n = no_repeat_ngram_size

    if n > 0 and len(generated_ids) >= n - 1:

        prefix = (
            tuple(generated_ids[-(n - 1):])
            if n > 1
            else ()
        )

        banned = set()

        for i in range(len(generated_ids) - n + 1):

            previous = tuple(
                generated_ids[i:i + n - 1]
            )

            if previous == prefix:
                banned.add(generated_ids[i + n - 1])

        if banned:

            candidate = logits.clone()

            candidate[:, list(banned)] = float("-inf")

            if torch.isfinite(candidate).any():
                logits = candidate

    return logits



@torch.inference_mode()
def generate(
    model,
    input_ids,
    max_new_tokens=128,
    temperature=0.8,
    top_k=50,
    top_p=0.95,
    eos_id=None,
    seed=None,
    repetition_penalty=1.0,
    no_repeat_ngram_size=0,
):
    if temperature < 0:
        raise ValueError("Invalid temperature")

    if not 0 < top_p <= 1:
        raise ValueError("Invalid top_p")

    if top_k is not None and top_k < 1:
        raise ValueError("Invalid top_k")

    if input_ids.ndim != 2 or input_ids.size(0) != 1:
        raise ValueError("Expected a single input sequence")

    if input_ids.size(1) == 0:
        raise ValueError("Input cannot be empty")

    model.eval()

    device = next(model.parameters()).device

    tokens = input_ids.to(device)

    generator = None

    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    prompt_length = tokens.size(1)

    for _ in range(max_new_tokens):

        context = tokens[:, -model.config.block_size:]

        logits, _ = model(context)

        logits = logits[:, -1, :].float()

        if repetition_penalty != 1.0 or no_repeat_ngram_size > 0:

            generated_ids = tokens[
                0, prompt_length:
            ].tolist()

            logits = apply_repetition_controls(
                logits,
                generated_ids,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )

        if temperature == 0:

            next_token = logits.argmax(
                dim=-1,
                keepdim=True
            )

        else:

            logits = logits / temperature

            if top_k is not None:

                k = min(top_k, logits.size(-1))

                values, _ = torch.topk(logits, k)

                logits = logits.masked_fill(
                    logits < values[:, -1:],
                    float("-inf")
                )

            if top_p < 1.0:

                sorted_logits, sorted_indices = (
                    torch.sort(
                        logits,
                        descending=True
                    )
                )

                cumulative_probs = torch.cumsum(
                    torch.softmax(
                        sorted_logits,
                        dim=-1
                    ),
                    dim=-1
                )

                remove = cumulative_probs > top_p

                remove[..., 1:] = (
                    remove[..., :-1].clone()
                )

                remove[..., 0] = False

                sorted_logits = (
                    sorted_logits.masked_fill(
                        remove,
                        float("-inf")
                    )
                )

                logits = torch.full_like(
                    logits,
                    float("-inf")
                ).scatter(
                    -1,
                    sorted_indices,
                    sorted_logits
                )

            probabilities = torch.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1,
                generator=generator
            )

        tokens = torch.cat(
            [tokens, next_token],
            dim=1
        )

        if (
            eos_id is not None
            and next_token.item() == eos_id
        ):
            break

    return tokens
