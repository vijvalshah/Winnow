"""LLMLingua-2 baseline (DESIGN.md §4.1, §13.2).

Wraps the published `llmlingua` package's PromptCompressor in LLMLingua-2
mode. This is the standard-compression baseline every ablation compares
against, and reproducing its published numbers on MeetingBank is the M0
gate (§14): "LLMLingua-2 numbers reproduce on MeetingBank. Fix before
proceeding" — do not proceed to M1 until compress_and_score's output on a
MeetingBank sample matches the published BLEU/rate figures within a
reasonable margin.
"""

from __future__ import annotations

from dataclasses import dataclass


def _default_device_map() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class LLMLingua2Result:
    compressed_prompt: str
    origin_tokens: int
    compressed_tokens: int
    compression_ratio: float


class LLMLingua2Baseline:
    def __init__(
        self,
        model_name: str = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
        device_map: str | None = None,
    ):
        try:
            from llmlingua import PromptCompressor
        except ImportError as e:
            raise ImportError(
                "compiler.eval.baselines.llmlingua2 requires the `llmlingua` package: "
                "pip install llmlingua"
            ) from e

        # llmlingua's PromptCompressor defaults to device_map="cuda", which
        # raises on any machine without CUDA (e.g. Apple Silicon) — default
        # to the same MPS/CPU fallback used elsewhere in this project instead
        # of inheriting that CUDA-only default.
        self.compressor = PromptCompressor(
            model_name=model_name,
            device_map=device_map or _default_device_map(),
            use_llmlingua2=True,
        )

    def compress(self, text: str, rate: float = 0.5) -> LLMLingua2Result:
        """rate is the TARGET COMPRESSED FRACTION (rho in this project's
        notation) — llmlingua's `rate` param means "keep this fraction",
        matching our rho convention directly.
        """
        out = self.compressor.compress_prompt(
            text,
            rate=rate,
            force_tokens=["\n", "."],
        )
        return LLMLingua2Result(
            compressed_prompt=out["compressed_prompt"],
            origin_tokens=out["origin_tokens"],
            compressed_tokens=out["compressed_tokens"],
            compression_ratio=out["origin_tokens"] / max(1, out["compressed_tokens"]),
        )
