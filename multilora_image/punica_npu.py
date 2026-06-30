# SPDX-License-Identifier: Apache-2.0

import os
from collections.abc import Callable

import torch
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

from vllm_ascend.lora.utils import refresh_all_lora_classes
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class
class PunicaWrapperNPU(PunicaWrapperBase):
    """
    PunicaWrapperNPU is designed to manage and provide metadata for the punica
    kernel. The main function is to maintain the state information for
    Multi-LoRA, and to provide the interface for the pytorch punica ops.
    """

    def __init__(self, max_num_batched_tokens: int, max_batches: int, device: torch.device | str, **kwargs):
        PunicaWrapperBase.__init__(self, max_num_batched_tokens, max_batches, device)
        refresh_all_lora_classes()
        self.lora_config = kwargs.get("lora_config")
        if get_ascend_device_type() == AscendDeviceType._310P or (
            self.lora_config is not None and self.lora_config.max_lora_rank >= 128
        ):
            from vllm.lora.ops.torch_ops import (
                bgmv_expand,
                bgmv_expand_slice,
                bgmv_shrink,
                sgmv_expand,
                sgmv_expand_slice,
                sgmv_shrink,
            )
        else:
            from vllm_ascend.lora.lora_ops import (
                bgmv_expand,
                bgmv_expand_slice,
                bgmv_shrink,
                sgmv_expand,
                sgmv_expand_slice,
                sgmv_shrink,
            )
        self.bgmv_expand = bgmv_expand
        self.bgmv_expand_slice = bgmv_expand_slice
        self.bgmv_shrink = bgmv_shrink
        self.sgmv_expand = sgmv_expand
        self.sgmv_expand_slice = sgmv_expand_slice
        self.sgmv_shrink = sgmv_shrink
        self._enable_lora_matmul_fastpath = os.getenv(
            "VLLM_ASCEND_LORA_MATMUL_FASTPATH", "1"
        ) == "1"
        self._single_lora_index_tensor = torch.tensor(
            [-1], dtype=torch.long, device="cpu"
        )
        self._lora_token_indices_sorted = torch.empty(
            max_num_batched_tokens, dtype=torch.long, device=device
        )
        # These metadata tensors are intentionally kept on CPU. The custom op
        # uses them only for loop bounds and LoRA slot ids, while token
        # positions stay on device for gather/scatter.
        self._active_lora_ids_tensor = torch.empty(
            max_batches + 1, dtype=torch.long, device="cpu"
        )
        self._lora_token_start_locs_tensor = torch.empty(
            max_batches + 2, dtype=torch.long, device="cpu"
        )
        self._num_active_loras_tensor = torch.tensor(
            [0], dtype=torch.long, device="cpu"
        )
        self._mapped_token_count = 0
        self._mapped_request_count = 0

    def update_metadata(
        self,
        mapping,
        lora_index_to_id: list[int | None],
        max_loras: int,
        vocab_size: int,
        **kwargs,
    ):
        super().update_metadata(
            mapping,
            lora_index_to_id,
            max_loras,
            vocab_size,
            **kwargs,
        )

        self._single_lora_index_tensor.fill_(-2)
        self._num_active_loras_tensor.fill_(0)
        self._mapped_token_count = 0
        self._mapped_request_count = 0
        if not self._enable_lora_matmul_fastpath:
            return

        token_lora_indices = self.token_lora_indices
        self._mapped_token_count = token_lora_indices.size(0)
        self._mapped_request_count = len(mapping.prompt_mapping)
        padding_limit = min(
            self._token_lora_indices.size(0), self._mapped_token_count + 64
        )
        if padding_limit > self._mapped_token_count:
            self._token_lora_indices[
                self._mapped_token_count : padding_limit
            ].fill_(-1)

        token_lora_indices_cpu = token_lora_indices.detach().cpu().tolist()

        active_positions_by_index: dict[int, list[int]] = {}
        has_base_tokens = False
        for token_index, lora_index in enumerate(token_lora_indices_cpu):
            if lora_index < 0:
                has_base_tokens = True
                continue
            active_positions_by_index.setdefault(lora_index, []).append(token_index)

        active_indices = sorted(active_positions_by_index)
        if not active_indices:
            return

        if self._mapped_token_count <= self._mapped_request_count:
            # Decode runs under FULL_DECODE_ONLY graph capture on Ascend. Keep
            # CPU grouped metadata out of that path; graph replay can otherwise
            # consume stale host-side grouping and crash the NPU stream.
            if len(active_indices) == 1 and not has_base_tokens:
                self._single_lora_index_tensor.fill_(active_indices[0])
            else:
                self._single_lora_index_tensor.fill_(-1)
            self._num_active_loras_tensor.fill_(-1)
            return

        self._num_active_loras_tensor.fill_(len(active_indices))

        flat_token_indices: list[int] = []
        start_locs: list[int] = [0]
        for lora_index in active_indices:
            flat_token_indices.extend(active_positions_by_index[lora_index])
            start_locs.append(len(flat_token_indices))

        self._active_lora_ids_tensor[: len(active_indices)].copy_(
            torch.tensor(active_indices, dtype=torch.long, device="cpu")
        )
        self._lora_token_start_locs_tensor[: len(start_locs)].copy_(
            torch.tensor(start_locs, dtype=torch.long, device="cpu")
        )
        self._lora_token_indices_sorted[: len(flat_token_indices)].copy_(
            torch.tensor(flat_token_indices, dtype=torch.long, device=self.device),
            non_blocking=True,
        )
        if len(active_indices) == 1 and not has_base_tokens:
            self._single_lora_index_tensor.fill_(active_indices[0])
        else:
            self._single_lora_index_tensor.fill_(-1)

    def _shrink_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_shrink(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            scale,
        )

    def _shrink_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        self.bgmv_shrink(x, w_t_all, y, self._get_token_lora_indices(x), scale)

    def _expand_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            add_inputs,
        )

    def _expand_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        self.bgmv_expand(x, w_t_all, y, self._get_token_lora_indices(x), add_inputs)

    def _expand_slice_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand_slice(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _expand_slice_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        self.bgmv_expand_slice(
            x,
            w_t_all,
            y,
            self._get_token_lora_indices(x),
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _get_token_lora_indices(self, x: torch.Tensor) -> torch.Tensor:
        return torch.narrow(self._token_lora_indices, 0, 0, x.size(0))

    def _apply_expand(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool = True,
    ):
        """
        Perform the ` y[:,y_offset:y_offset+y_slice_size]+=x@w_t_all`
        computation, which is suitable for the
        GEMM of lora'b.
        """

        expand_slice_fun: Callable = self._expand_slice_prefill if self.is_prefill else self._expand_slice_decode
        expand_slice_fun(y, x, w_t_all, y_offset, y_slice_size, add_inputs)

    def _apply_shrink(self, y: torch.Tensor, x: torch.Tensor, w_t_all: torch.Tensor, scale: float):
        """
        Perform the ` y+=x@w_t_all` computation, which is suitable for the
        GEMM of lora'a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        shrink_fun: Callable = self._shrink_prefill if self.is_prefill else self._shrink_decode
        shrink_fun(y, x, w_t_all, scale)
        y = y.view_as(y_org)

    def add_shrink(
        self,
        y: tuple[torch.Tensor, ...] | torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        scale: float,
        **kwargs,
    ):
        """
        Performs GEMM  for multiple slices of lora_a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.

        Semantics:
        for i in range(len(lora_a_stacked)):
            y[i] += (x @ lora_a_stacked[i]) * scale

        Args:
            y (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Output tensors
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weights
            scale (float): Scaling factor for the operation
        """

        x = x.view(-1, x.shape[-1])
        # TODO fuse these kernels
        for slice_idx in range(len(lora_a_stacked)):
            self._apply_shrink(y[slice_idx], x, lora_a_stacked[slice_idx], scale)

    def add_expand(
        self,
        y: torch.Tensor,
        x: tuple[torch.Tensor, ...] | torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        output_slices: tuple[int, ...],
        offset_start: int = 0,
        add_inputs=True,
        **kwargs,
    ) -> None:
        """
        Performs GEMM and bias addition for multiple slices of lora_b.

        Semantics:
            for i in range(len(lora_b_stacked)):
                slice = output_slices[i]
                y[:, offset:offset+slice] += x[i] @ lora_b_stacked[i]
                offset += slice

        Args:
            y (torch.Tensor): Output tensor.
            x (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Input tensors
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight
            output_slices (Tuple[int, ...]): Every slice's size
            offset_start (int): The starting position of y, defaults to 0
            add_inputs (bool):  Defaults to True.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        offset_left = offset_start
        for slice_idx in range(len(lora_b_stacked)):
            self._apply_expand(
                y,
                x[slice_idx],
                lora_b_stacked[slice_idx],
                offset_left,
                output_slices[slice_idx],
                add_inputs=add_inputs,
            )
            offset_left += output_slices[slice_idx]
        y = y.view_as(y_org)

    def add_lora_embedding(
        self, y: torch.Tensor, x: torch.Tensor, lora_b_stacked: torch.Tensor, add_inputs: bool = True, **kwargs
    ) -> None:
        """
        Applies lora  specifically for VocabParallelEmbeddingWithLoRA.

        Semantics:
            y += x @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_b_stacked (torch.Tensor): lora_b's weights.
            add_inputs (bool): Default to True.
        """

        # Embedding layer only need expand op
        expand_fun: Callable = self._expand_prefill if self.is_prefill else self._expand_decode
        x = x.to(torch.float32)
        expand_fun(y, x, lora_b_stacked, add_inputs)

    def add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        *,
        buffer: tuple[torch.Tensor, ...] | None = None,
        **kwargs,
    ) -> None:
        """
        Applicable to linear-related lora.

        Semantics:
            for i in range(len(lora_a_stacked)):
                y[i] += (
                    x[i].unsqueeze(0) @ lora_a_stacked[
                    indices[i], layer_idx, :, :] @ lora_b_stacked[
                    indices[i], layer_idx, :, :]
                    * scale
                    ).squeeze(0)+lora_bias_stacked[i]

        Args:
            y (torch.Tensor): Output tensor. Will be changed in-place.
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weight.
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight.
            lora_bias_stacked (Optional[Tuple[torch.Tensor, ...]]): lora's bias.
            scale (float): Scaling factor.
            output_slices (Tuple[int, ...]): Every slice's size.
            buffer (Optional[Tuple[torch.Tensor, ...]]): Defaults to None.
        """

        assert len(lora_a_stacked) == len(lora_b_stacked) == len(output_slices)

        x = x.view(-1, x.shape[-1])
        y_org = y
        y = y.view(-1, y.shape[-1])
        add_inputs = kwargs.pop("add_inputs", True)
        shrink_indices = kwargs.pop("shrink_indices", None)
        if shrink_indices is None:
            shrink_indices = tuple(range(len(output_slices)))

        if self._enable_lora_matmul_fastpath:
            torch.ops._C_ascend.lora_linear_matmul(
                y,
                x,
                list(lora_a_stacked),
                list(lora_b_stacked),
                self._get_token_lora_indices(x),
                self._single_lora_index_tensor,
                torch.narrow(self._lora_token_indices_sorted, 0, 0, x.size(0)),
                self._active_lora_ids_tensor,
                self._lora_token_start_locs_tensor,
                self._num_active_loras_tensor,
                list(output_slices),
                list(shrink_indices),
                float(scale),
                add_inputs,
            )
            y = y.view_as(y_org)
            return

        if buffer is None:
            r = lora_b_stacked[0].size(-1)
            num_shrink_buffers = max(shrink_indices) + 1
            # We set the buffer to be float32 by default, consistent with the
            # triton op
            buffer = tuple(
                torch.zeros((x.size(0), r), dtype=torch.float32, device=x.device)
                for _ in range(num_shrink_buffers)
            )
        shrink_lora_a_stacked = tuple(
            lora_a_stacked[shrink_indices.index(i)]
            for i in range(max(shrink_indices) + 1)
        )
        self.add_shrink(buffer, x, shrink_lora_a_stacked, scale, **kwargs)
        expand_buffers = tuple(
            buffer[shrink_indices[i]] for i in range(len(output_slices))
        )
        self.add_expand(
            y,
            expand_buffers,
            lora_b_stacked,
            output_slices,
            add_inputs=add_inputs,
            **kwargs,
        )
        y = y.view_as(y_org)

    def add_lora_logits(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale,
        *,
        buffer: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """
        Applies lora  specifically for LogitsProcessorWithLoRA.

        Semantics:
            buffer = (x @ lora_a_stacked) * scale
            y += buffer @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_a_stacked (torch.Tensor): lora_a's weights.
            lora_b_stacked (torch.Tensor):lora_b's weights.
            scale (float): Scaling factor.
            buffer (Optional[torch.Tensor]):Default to None.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        x = x.view(-1, x.shape[-1])
        r = lora_b_stacked.size(-1)

        if buffer is None:
            buffer = torch.zeros((x.size(0), r), dtype=torch.float32, device=x.device)

        indices = torch.narrow(self._sampler_indices, 0, 0, x.size(0))

        self.bgmv_shrink(x, lora_a_stacked, buffer, indices, scale)
        self.bgmv_expand(buffer, lora_b_stacked, y, indices, add_inputs=True)

        y = y.view_as(y_org)
