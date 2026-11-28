
import torch
import torch.distributed as dist
import torch.nn.functional as F


IGNORE_INDEX = -100


def supervised_token_count(labels):

    return int(
        (labels != IGNORE_INDEX).sum().item()
    )


def global_token_count(local_count, device):

    count = torch.tensor(
        local_count,
        dtype=torch.long,
        device=device,
    )

    if dist.is_initialized():

        dist.all_reduce(
            count,
            op=dist.ReduceOp.SUM,
        )

    return int(count.item())


def masked_loss_sum(logits, labels):

    return F.cross_entropy(
        logits.reshape(
            -1,
            logits.size(-1),
        ),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )


def distributed_backward_loss(
    loss_sum,
    total_supervised_tokens,
):

    if total_supervised_tokens <= 0:

        raise ValueError(
            "No supervised tokens in global batch"
        )

    world_size = (
        dist.get_world_size()
        if dist.is_initialized()
        else 1
    )

    return (
        loss_sum
        * world_size
        / total_supervised_tokens
    )
