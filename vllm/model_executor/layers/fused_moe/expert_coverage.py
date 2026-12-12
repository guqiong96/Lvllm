# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which experts the step that sizes the KV budget really visited.

The profile step's peak is what the KV cache is made from, and an expert that
received no token contributes nothing to it: the grouped buffers a served step
pays for stay unmeasured, and the first real step asks for that memory from a
budget that never counted it. So coverage is counted during the profile window
and reported, rather than assumed from how the tokens were chosen.

Recording costs a scatter per layer, so it lives only inside begin()/end(); a
served step is never measured and never slowed.
"""

import torch

_RECORD: dict[str, torch.Tensor] | None = None


def begin() -> None:
    """Start counting. Anything already counted is dropped: it is another step."""
    global _RECORD
    _RECORD = {}


def note(layer_name: str, topk_ids: torch.Tensor, num_experts: int) -> None:
    """Mark the experts this layer was given. No-op outside the window."""
    if _RECORD is None or topk_ids.numel() == 0:
        return
    mask = _RECORD.get(layer_name)
    if mask is None or mask.numel() < num_experts:
        grown = torch.zeros(max(num_experts, mask.numel() if mask is not None else 0),
                            dtype=torch.bool, device=topk_ids.device)
        if mask is not None:
            grown[: mask.numel()] = mask
        _RECORD[layer_name] = grown = grown
        mask = grown
    picked = topk_ids.reshape(-1)
    picked = picked[picked >= 0].to(torch.int64)
    mask.scatter_(0, picked, True)


def end() -> dict[str, tuple[int, int, list[int]]]:
    """Per layer: experts touched, experts there, and the ones left cold."""
    global _RECORD
    counted, _RECORD = _RECORD, None
    out: dict[str, tuple[int, int, list[int]]] = {}
    for name, mask in (counted or {}).items():
        touched = int(mask.sum())
        cold = [int(i) for i in torch.nonzero(~mask).flatten()[:8]]
        out[name] = (touched, int(mask.numel()), cold)
    return out
