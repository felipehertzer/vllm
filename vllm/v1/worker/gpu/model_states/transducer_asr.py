# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import time
from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


def _profile_enabled(*env_names: str) -> bool:
    return any(
        os.getenv(env_name, "").lower() in {"1", "true", "yes", "on"}
        for env_name in env_names
    )


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.accelerator.synchronize(device)


class TransducerASRModelState(DefaultModelState):
    profile_env_names: tuple[str, ...] = ("TRANSDUCER_ASR_PROFILE",)
    profile_label = "Transducer ASR"
    decode_metric_name = "transducer_decode_ms"
    uses_prompt_ids = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.encoder_outputs: list[torch.Tensor] = []
        self.encoder_output_req_ids: list[str] = []
        self.forced_decoder_sequences: dict[str, list[int]] = {}
        self.forced_decoder_ids = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.long,
            device=device,
        )
        self._last_encoder_ms = 0.0
        self.prompt_ids_by_req_id: dict[str, int] = {}

    def get_supported_generation_tasks(self):
        return ("transcription",)

    def remove_request(self, req_id: str) -> None:
        self.forced_decoder_sequences.pop(req_id, None)
        self.prompt_ids_by_req_id.pop(req_id, None)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        if not self.uses_prompt_ids:
            return
        sampling_params = new_req_data.sampling_params
        extra_args = getattr(sampling_params, "extra_args", None) or {}
        prompt_id = extra_args.get("transducer_asr_prompt_id")
        if prompt_id is not None:
            self.prompt_ids_by_req_id[new_req_data.req_id] = int(prompt_id)

    def _ordered_encoder_inputs(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
    ) -> tuple[dict[str, list[int]], list[str]]:
        encoder_inputs: dict[str, list[int]] = {}
        encoder_req_ids: list[str] = []

        for req_id in input_batch.req_ids:
            req_encoder_inputs = scheduled_encoder_inputs.get(req_id, [])
            if not req_encoder_inputs:
                continue

            encoder_inputs[req_id] = req_encoder_inputs
            mm_features = self.encoder_cache.mm_features[req_id]
            for mm_input_id in req_encoder_inputs:
                mm_feature = mm_features[mm_input_id]
                if mm_feature.data is None:
                    continue
                encoder_req_ids.append(req_id)

        return encoder_inputs, encoder_req_ids

    def dummy_inputs_embeds(
        self, num_tokens: int, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        # The joint is fed decoder token ids (forward needs input_ids), never
        # embeddings, so dummy runs keep input_ids as well.
        return None

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor | None:
        # Runs the encoder only: its outputs are greedy-decoded in
        # prepare_inputs, and the model takes input_ids rather than embeddings.
        encoder_inputs, encoder_req_ids = self._ordered_encoder_inputs(
            scheduled_encoder_inputs, input_batch
        )
        _, mm_kwargs = self.encoder_runner.prepare_mm_inputs(encoder_inputs)
        if mm_kwargs:
            profile = _profile_enabled(*self.profile_env_names)
            if profile:
                _sync_if_cuda(self.device)
                started_at = time.perf_counter()
            with self.encoder_runner.timed_encoder_operation(encoder_inputs.keys()):
                self.encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
            if profile:
                _sync_if_cuda(self.device)
                self._last_encoder_ms = (time.perf_counter() - started_at) * 1000
            self.encoder_output_req_ids = encoder_req_ids
        else:
            self.encoder_outputs = []
            self.encoder_output_req_ids = []
            self._last_encoder_ms = 0.0
        return None

    def _decode_encoder_outputs(self) -> None:
        if not self.encoder_outputs:
            return
        if len(self.encoder_outputs) != len(self.encoder_output_req_ids):
            raise ValueError(
                f"{self.profile_label} encoder output count does not match "
                "scheduled request count: "
                f"{len(self.encoder_outputs)} != {len(self.encoder_output_req_ids)}."
            )

        profile = _profile_enabled(*self.profile_env_names)
        if profile:
            _sync_if_cuda(self.device)
            started_at = time.perf_counter()
        if self.uses_prompt_ids:
            hf_config = self.model_config.hf_config
            default_prompt_id = int(hf_config.prompt_id_for_language(None))
            prompt_ids = torch.tensor(
                [
                    self.prompt_ids_by_req_id.get(req_id, default_prompt_id)
                    for req_id in self.encoder_output_req_ids
                ],
                dtype=torch.long,
                device=self.device,
            )
            sequences = self.model.model.greedy_decode_batch(
                self.encoder_outputs,
                prompt_ids=prompt_ids,
            )
        else:
            sequences = self.model.model.greedy_decode_batch(self.encoder_outputs)
        if profile:
            _sync_if_cuda(self.device)
            decode_ms = (time.perf_counter() - started_at) * 1000
            output_tokens = sum(len(sequence) for sequence in sequences)
            logger.info(
                "%s profile encoder_ms=%.2f %s=%.2f chunks=%d output_tokens=%d",
                self.profile_label,
                self._last_encoder_ms,
                self.decode_metric_name,
                decode_ms,
                len(self.encoder_outputs),
                output_tokens,
            )
        for req_id, sequence in zip(
            self.encoder_output_req_ids,
            sequences,
            strict=True,
        ):
            self.forced_decoder_sequences[req_id] = sequence

        self.encoder_outputs = []
        self.encoder_output_req_ids = []

    def _build_forced_decoder_ids(
        self,
        req_ids: list[str],
        num_scheduled_tokens: torch.Tensor | Any,
        output_token_counts: torch.Tensor | Any,
        num_tokens: int,
    ) -> torch.Tensor:
        eos_token_id = int(self.model_config.hf_config.eos_token_id)
        forced_decoder_ids: list[int] = []

        for req_index, req_id in enumerate(req_ids):
            num_scheduled = int(num_scheduled_tokens[req_index])
            start_pos = int(output_token_counts[req_index])
            sequence = self.forced_decoder_sequences.get(req_id, ())
            for position in range(start_pos, start_pos + num_scheduled):
                if 0 <= position < len(sequence):
                    forced_decoder_ids.append(sequence[position])
                else:
                    forced_decoder_ids.append(eos_token_id)

        if len(forced_decoder_ids) < num_tokens:
            pad_token_id = (
                forced_decoder_ids[-1] if forced_decoder_ids else eos_token_id
            )
            forced_decoder_ids.extend(
                [pad_token_id] * (num_tokens - len(forced_decoder_ids))
            )

        self.forced_decoder_ids[:num_tokens].copy_(
            torch.tensor(
                forced_decoder_ids[:num_tokens],
                dtype=torch.long,
                device=self.device,
            )
        )
        return self.forced_decoder_ids[:num_tokens]

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor]:
        self._decode_encoder_outputs()
        # Tokens generated before this step: the forced sequence is indexed by
        # output position (total length minus the decoder prompt).
        output_token_counts = (
            input_batch.num_computed_tokens_np
            + input_batch.num_scheduled_tokens
            - input_batch.prefill_len_np
        )
        return {
            "forced_decoder_ids": self._build_forced_decoder_ids(
                input_batch.req_ids,
                input_batch.num_scheduled_tokens,
                output_token_counts,
                input_batch.num_tokens_after_padding,
            )
        }

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        del num_reqs
        eos_token_id = int(self.model_config.hf_config.eos_token_id)
        self.forced_decoder_ids[:num_tokens].fill_(eos_token_id)
        return {"forced_decoder_ids": self.forced_decoder_ids[:num_tokens]}
