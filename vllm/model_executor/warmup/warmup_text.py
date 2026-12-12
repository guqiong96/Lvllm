# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prompt a memory-profile forward reads: real English, shipped in the wheel.

Token ids decide which experts a step visits. Ids left at zero keep every token on
one expert, and uniformly random ids spread them evenly; a real prefill does neither,
and it is the uneven batch that sets the size of the grouped buffers a step pays for.
So the step whose peak becomes the KV budget reads real prose.

The text lives in this module rather than in a file on disk because a warmup that
quietly skips when its corpus is missing measures nothing and says nothing.
"""

import torch

WARMUP_TEXT = """
The river changed its course twice in the century the surveyors first mapped it,
and each time the village moved its mill rather than the mill race. Records from
the older parish describe a market square that no longer exists, buried under
silt in a flood whose date nobody wrote down, and a second church built because
the first one leaned. Such is the ordinary texture of local history: not the
battles and successions of the chronicles, but roads that silted up, families
who moved a few miles to be nearer work, and the slow argument between a farmer
and a river over who would give way.

Nobody plans a language either. A word enters as slang, is used carelessly by
people who think it clever, and survives only once it has been forgotten as a
coinage and remembered as a fact. Grammars are descriptions written afterwards,
which is why every rule has an exception attached to it and why the exception
itself eventually stops being interesting. Children learn the system in a few
years without being able to state it, and adults lose the ability to hear it
when they stop reading anything that was written for someone else.

The engineer's problem is rarely the machine. It is the assumption that has been
in the code so long that it reads as a property of the world: the buffer that is
always a power of two, the counter that never wraps, the file that is always
present, the clock that always runs forward. Each of these is reasonable on the
day it is written and expensive a year later, when a customer's data happens to
disagree. The fix is not more caution but a place to write the assumption down,
so that the next person can argue with something specific rather than discover
the same edge alone.

In the mountains the weather arrives from the west with no warning worth
mentioning, and the rule is simple: turn back before you want to. Everyone who
has been caught above the treeline can name the moment they should have
descended, and none of them can explain why it seemed reasonable then. That
much, at least, is well documented.
What a machine remembers of a war is a roster, a mileage figure and a weather
report. The men who dug the trench line behind the ridge left letters that
complain of the water in the boots and the price of tobacco, and only now and
then notice that the world has changed shape while they were busy with it. The
officers wrote the other kind of document, the one that says the attack was
supported by an appropriate expenditure of ammunition, and the historian reads
both kinds side by side and knows that neither is lying. That is the ordinary
condition of evidence: it is not that the record is wrong, but that it was
written by someone who had a reason to look where they were looking.

A library keeps what survives by accident as much as by design. The antiquarian
who copied an inscription saved a poem that nobody else thought worth
transcribing, and the clerk who burned the estate papers destroyed a century of
the ordinary decisions that held a district together. We inherit a filtered
sample and call it the period. The same is true of any large collection of
facts assembled for a practical purpose: the schema records what the clerk
believed would be asked, and the questions nobody thought to ask leave no trace
at all, which is why a careful reader learns to distrust a complete record
rather more than a fragmentary one.
"""


def warmup_text_ids(tokenizer, vocab_size: int) -> list[int]:
    """Real token ids in reading order, with anything this vocabulary lacks cut.

    An empty or near-empty result is an error rather than a fallback: ids from
    nowhere would return the profile forward to the all-zero step this replaces.
    """
    ids = [int(i) for i in tokenizer.encode(WARMUP_TEXT, add_special_tokens=False)]
    ids = [i for i in ids if 0 <= i < vocab_size]
    if len(ids) < 32:
        raise ValueError(
            f"the warmup text yielded {len(ids)} ids for a {vocab_size}-token "
            f"vocabulary; the profile step needs a real sequence"
        )
    return ids


def warmup_input_ids(tokenizer, vocab_size: int, count: int) -> torch.Tensor:
    """``count`` ids to read: the text first, then a sweep of the vocabulary.

    Prose alone cannot fill the widest step, and tiling it would read the same few
    hundred embedding rows over and over, which routes like a shorter step. The
    rest walks the table at an even stride, so every region of it -- and so every
    router direction -- is offered to the step. The stride is what is left of the
    vocabulary divided by the tokens still wanted: nothing to tune, nothing to
    keep in step with a model.
    """
    if count <= 0:
        raise ValueError(f"a profile step cannot have {count} tokens")
    if vocab_size <= 0:
        raise ValueError(f"a vocabulary of {vocab_size} tokens cannot be walked")
    ids = warmup_text_ids(tokenizer, vocab_size)
    if count <= len(ids):
        return torch.tensor(ids[:count], dtype=torch.int64)
    rest = count - len(ids)
    stride = max(1, vocab_size // rest)
    swept = torch.remainder(
        torch.arange(rest, dtype=torch.int64) * stride, vocab_size
    )
    return torch.cat([torch.tensor(ids, dtype=torch.int64), swept])
