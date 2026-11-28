
import torch

from optiweave.llm.sft.loss import (
    masked_loss_sum,
    supervised_token_count,
    distributed_backward_loss,
)


def main():

    torch.manual_seed(42)

    logits = torch.randn(
        4, 8, 32,
        requires_grad=True,
    )

    labels = torch.randint(
        0, 32, (4, 8)
    )

    labels[0, :5] = -100
    labels[1, :3] = -100
    labels[2, :6] = -100
    labels[3, :2] = -100

    total = supervised_token_count(labels)

    full_loss = (
        masked_loss_sum(logits, labels)
        / total
    )

    full_gradient = torch.autograd.grad(
        full_loss,
        logits,
    )[0]

    split_loss = 0

    for start, end in [(0, 3), (3, 4)]:

        loss_sum = masked_loss_sum(
            logits[start:end],
            labels[start:end],
        )

        split_loss = (
            split_loss
            + distributed_backward_loss(
                loss_sum,
                total,
            )
        )

    split_gradient = torch.autograd.grad(
        split_loss,
        logits,
    )[0]

    print("Supervised tokens:", total)
    print("Full loss:", full_loss.item())
    print("Accumulated loss:", split_loss.item())

    assert torch.allclose(
        full_loss,
        split_loss,
        atol=1e-6,
    )

    assert torch.allclose(
        full_gradient,
        split_gradient,
        atol=1e-6,
    )

    # Simulate two-rank DDP averaging.
    rank0 = masked_loss_sum(
        logits[:3],
        labels[:3],
    ) * 2 / total

    rank1 = masked_loss_sum(
        logits[3:],
        labels[3:],
    ) * 2 / total

    ddp_loss = (rank0 + rank1) / 2

    ddp_gradient = torch.autograd.grad(
        ddp_loss,
        logits,
    )[0]

    assert torch.allclose(
        full_gradient,
        ddp_gradient,
        atol=1e-6,
    )

    print("PASS: Answer-only loss")
    print("PASS: Gradient accumulation")
    print("PASS: Simulated DDP weighting")


if __name__ == "__main__":
    main()
