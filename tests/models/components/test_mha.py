# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import pytest
from unittest.mock import patch
from src.models.components import mha
from src.models.components.mha import MultiHeadAttention

@pytest.fixture
def mha_module():
    return MultiHeadAttention(embed_dim=128, num_heads=8, dropout=0.1)

@pytest.fixture
def attention_call():
    if hasattr(mha, "scaled_dot_product_attention"):
        with patch.object(mha, "scaled_dot_product_attention", wraps=mha.scaled_dot_product_attention) as call:
            yield call
    else:
        # The stock xFormers kernel needs CUDA. Its callers can still be inspected on CPU.
        with patch.object(mha.xops, "memory_efficient_attention", side_effect=lambda query, **kwargs: query) as call:
            yield call


class TestMultiHeadAttention:
    def test_init(self, mha_module):
        assert mha_module.num_heads == 8
        assert mha_module.dropout_rate == 0.1
        assert isinstance(mha_module.query, torch.nn.Linear)
        assert mha_module.rotary_emb.inv_freq.shape == (8,) # 128 / 8 / 2 = 8

    def test_forward_pass_shape(self, attention_call, mha_module):
        batch_size, seq_len, embed_dim = 2, 16, 128
        heads = mha_module.num_heads
        x = torch.randn(batch_size, seq_len, embed_dim)
        attention_mask = torch.ones(batch_size, 1, 1, seq_len, dtype=torch.bool)

        assert mha_module(x, attention_mask).shape == x.shape
        attention_call.assert_called_once()
        args, kwargs = attention_call.call_args
        if hasattr(mha, "scaled_dot_product_attention"):
            qkv = args
            expected_shape = (batch_size, heads, seq_len, embed_dim // heads)
            assert kwargs["attn_mask"].shape == attention_mask.shape
        else:
            qkv = [kwargs[name] for name in ("query", "key", "value")]
            expected_shape = (batch_size, seq_len, heads, embed_dim // heads)
            assert kwargs["attn_bias"].shape == (batch_size, heads, seq_len, seq_len)
        assert len(qkv) == 3 and all(t.shape == expected_shape for t in qkv)

    def test_assertion_errors(self, mha_module):
        # embed_dim not divisible by num_heads
        with pytest.raises(AssertionError):
            MultiHeadAttention(embed_dim=128, num_heads=10)

        # attention_mask shape
        x = torch.randn(2, 16, 128)
        attention_mask = torch.ones(2, 1, 1, 15) # not divisible by 8
        if hasattr(mha, "scaled_dot_product_attention"):
            with pytest.raises(RuntimeError, match="size"):
                mha_module(x, attention_mask)
            # SDPA accepts a matching input and mask with an unaligned sequence length.
            assert mha_module(x[:, :15], attention_mask).shape == (2, 15, 128)
        else:
            with pytest.raises(AssertionError, match="must be divisible by 8"):
                mha_module(x, attention_mask)

    @patch('src.models.components.mha.apply_rotary_pos_emb')
    def test_rotary_embedding_application(self, mock_apply_rope, attention_call, mha_module):
        batch_size = 2
        seq_len = 16
        embed_dim = 128
        x = torch.randn(batch_size, seq_len, embed_dim)
        attention_mask = torch.ones(batch_size, 1, 1, seq_len, dtype=torch.bool)

        # The mock should return the tensor passed to it to not break the chain
        mock_apply_rope.side_effect = lambda t, cos, sin: t

        mha_module(x, attention_mask)
        attention_call.assert_called_once()

        # Check that apply_rotary_pos_emb was called twice (for q and k)
        assert mock_apply_rope.call_count == 2

        # Check the inputs to the first call (query)
        q_call_args = mock_apply_rope.call_args_list[0][0]
        assert q_call_args[0].shape == (batch_size, seq_len, mha_module.num_heads, embed_dim // mha_module.num_heads)

        # Check the inputs to the second call (key)
        k_call_args = mock_apply_rope.call_args_list[1][0]
        assert k_call_args[0].shape == (batch_size, seq_len, mha_module.num_heads, embed_dim // mha_module.num_heads)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="xformers requires CUDA")
    def test_forward_pass_end_to_end(self):
        """
        Test the forward pass of the MultiHeadAttention module end-to-end on a GPU.
        This test is skipped if CUDA is not available.
        """
        batch_size = 2
        seq_len = 16
        embed_dim = 128
        num_heads = 8
        device = torch.device("cuda")

        mha_module = MultiHeadAttention(embed_dim, num_heads).to(device)

        x = torch.randn(batch_size, seq_len, embed_dim).to(device)
        attention_mask = torch.ones(batch_size, 1, 1, seq_len, dtype=torch.bool).to(device)

        output = mha_module(x, attention_mask)

        assert output.shape == (batch_size, seq_len, embed_dim)