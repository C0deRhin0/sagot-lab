"""Explicit supervised objectives with correct padding boundaries."""


def validate_completion(tokenizer, messages):
    """Reject templates that insert hidden assistant tokens into plain targets."""
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("A supervised example must end with an assistant answer")
    full = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
    prefix = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False
    )
    target = tokenizer.encode(messages[-1]["content"], add_special_tokens=False)
    offset = len(prefix)
    if not target or full[:offset] != prefix or full[offset:offset + len(target)] != target:
        raise ValueError(
            "Chat template changes the plain assistant target; verify the exact upstream "
            "model template before training (reasoning/tool prefixes are not support answers)"
        )
    return full, offset


def assistant_loss(model, batch, lengths, prefix_weight=1.0, prefix_tokens=16):
    import mlx.core as mx
    import mlx.nn as nn

    logits = model(batch[:, :-1])
    targets = batch[:, 1:]
    positions = mx.arange(1, targets.shape[1] + 1)
    # Positions are target token indices. The exclusive length is the first
    # padding index, not a valid target. Keep EOS, exclude padding.
    valid = (positions >= lengths[:, :1]) & (positions < lengths[:, 1:])
    weights = valid.astype(mx.float32)
    if prefix_weight != 1:
        early = positions < lengths[:, :1] + prefix_tokens
        weights = weights * mx.where(early, prefix_weight, 1.0)
    ce = nn.losses.cross_entropy(logits, targets).astype(mx.float32)
    return (ce * weights).sum() / mx.maximum(weights.sum(), 1), valid.sum()


def leaf_code_loss(model, batch, lengths, code_token_ids):
    """Next-token cross entropy restricted to the same valid ToC codes as inference."""
    import mlx.core as mx
    import mlx.nn as nn

    logits = model(batch[:, :-1])
    rows = mx.arange(batch.shape[0])
    offsets = lengths[:, 0]
    allowed = mx.array(code_token_ids)
    decision = logits[rows, offsets - 1, :][:, allowed]
    target_tokens = batch[rows, offsets]
    labels = mx.argmax(target_tokens[:, None] == allowed[None, :], axis=-1)
    return nn.losses.cross_entropy(decision, labels).mean(), mx.array(batch.shape[0])
