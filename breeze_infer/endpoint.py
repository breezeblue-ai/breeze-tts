"""Optional end-of-speech control for single-request Breeze-TTS-2 generation."""

from contextlib import ExitStack, contextmanager
from functools import partial

import numpy as np
import torch
from torch.nn import functional as F
from transformers import LogitsProcessor, LogitsProcessorList

# Conditional backbone heads calibrated for the Breeze-TTS-2 checkpoint.
HEADS = ((7, 13), (9, 11), (9, 2), (8, 10), (8, 0))
DELAY_FRAMES = 2
TERMINAL_FRAMES = 5
SILENCE_THRESHOLD = 0.55


@torch.inference_mode()
def silence_table(codec, size):
    """Cosines for the first semantic codebook, calculated once per loaded codec."""
    quant = codec.model.decoder.quantizer
    if quant.n_q_semantic != 1:
        raise ValueError("Expected one semantic codebook")
    rate = codec.get_input_sample_rate()
    zero = codec.encode(np.zeros(rate * 3, dtype=np.float32), sr=rate)
    ids = zero["audio_codes"][0][6:-6, 0].long()
    if not ids.numel():
        raise ValueError("Too few encoded silence frames")
    indices = torch.arange(size, device=codec.device).view(1, 1, -1)
    vectors = quant.rvq_first.decode(indices)[0].T.float().cpu()
    reference = vectors[ids.cpu()].mean(0)
    return F.cosine_similarity(vectors, reference).tolist()


def target_tokens(tokenizer, inputs, text):
    ids = inputs["input_ids"]
    if ids.shape[0] != 1 or inputs.get("cfg_uncond_prompt_ids") is not None:
        raise ValueError("Only one request with ordinary CFG is supported")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    if not offsets or ids[0, -len(offsets) :].tolist() != encoded["input_ids"]:
        raise ValueError("Expected unpadded target text at end of prompt")
    return ids.shape[1] - len(offsets), [text[a:b] for a, b in offsets]


class Endpoint(LogitsProcessor):
    """Use a fresh processor per request. All frame counts refer to emitted frames."""

    def __init__(self, model, tokenizer, inputs, text, table):
        self.model = model
        self.eos = model.backbone_eos_token_id
        if len(table) != model.config.codec_config.codebook_size:
            raise ValueError("Expected one score per semantic code")
        keep = [score >= SILENCE_THRESHOLD for score in table]
        if not any(keep):
            raise ValueError("An empty silence set would force EOS")
        self.allowed = torch.tensor(
            keep + [False] * (self.eos - len(keep)) + [True],
            device=inputs["input_ids"].device,
        )
        self.forced = None
        self.start, self.labels = target_tokens(tokenizer, inputs, text)
        self.last = next(
            (
                i
                for i in reversed(range(len(self.labels)))
                if any(c.isalnum() for c in self.labels[i])
            ),
            None,
        )
        self.positions = []
        self.pending = {}
        self.start_frame = None

    def _observe(self, layer, module, args, output):
        # The conditional forward runs first. Ignore the subsequent CFG
        # negative forward until the logits processor consumes this step.
        if layer in self.pending:
            return
        weights = output[1]
        if weights is None:
            raise ValueError("Endpoint tracking requires eager attention")
        heads = [h for l, h in HEADS if l == layer]
        self.pending[layer] = weights[
            0, heads, -1, self.start : self.start + len(self.labels)
        ].float()

    @contextmanager
    def track(self):
        """Scope hooks to one non-concurrent request, including exceptional exits."""
        with ExitStack() as stack:
            for layer in sorted({l for l, _ in HEADS}):
                attention = self.model.backbone_model.layers[layer].self_attn
                handle = attention.register_forward_hook(partial(self._observe, layer))
                stack.callback(handle.remove)
            yield LogitsProcessorList([self])

    def __call__(self, input_ids, scores):
        if input_ids.ndim == 2:  # Prompt prefill has no generated frame yet.
            self.pending.clear()
            return scores
        if input_ids.shape[0] != 1 or not self.pending:
            raise RuntimeError("Expected one sequence with active attention hooks")
        weights = torch.cat(list(self.pending.values()))
        self.pending.clear()
        if (
            weights.shape[0] != len(HEADS)
            or input_ids.shape[1] != len(self.positions) + 1
        ):
            raise RuntimeError("Attention and generated frames are out of sync")
        pointer = F.normalize(weights, p=1, dim=-1).mean(0).argmax().item()
        self.positions.append(pointer)
        n = len(self.positions)
        terminal = len(self.labels) - 1
        if self.start_frame is None:
            if (
                self.labels[-1] not in ("。", "！", "？", ".", "!", "?")
                or pointer != terminal
                or self.last not in self.positions[:-1]
            ):
                return scores
            # The pointer can lead the final vowel. Preserve two full draws.
            self.start_frame = n + DELAY_FRAMES
        if n < self.start_frame:
            return scores

        # A silence-biased draw alone cannot establish that speech has ended.
        # Require sustained punctuation attention and two quiet semantic codes.
        if (
            self.positions[-TERMINAL_FRAMES:] == [terminal] * TERMINAL_FRAMES
            and self.allowed[input_ids[0, -2:, 0]].all()
            and torch.isfinite(scores[0, self.eos])
        ):
            self.forced = n
            result = torch.full_like(scores, -torch.inf)
            result[:, self.eos] = 0
            return result
        filtered = scores.masked_fill(~self.allowed, -torch.inf)
        # Respect constraints from other processors, including minimum length.
        return filtered if torch.isfinite(filtered).any() else scores
