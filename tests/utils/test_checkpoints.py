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

from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from lightning.pytorch.strategies import FSDPStrategy
from transformers.tokenization_python import Trie

from src.config import create_strategy_from_config
from src.models.encodon_pl import EncodonPL
import src.utils.checkpoints as checkpoints


def test_load_trusted_checkpoint_supports_lightning_hyperparameters(tmp_path):
    checkpoint_path = tmp_path / "model.ckpt"
    optimizer = partial(torch.optim.Adam, lr=1e-3)
    torch.save({"hyper_parameters": {"optimizer": optimizer}}, checkpoint_path)

    checkpoint = checkpoints.load_trusted_checkpoint(checkpoint_path)

    loaded_optimizer = checkpoint["hyper_parameters"]["optimizer"]
    assert loaded_optimizer.func is torch.optim.Adam
    assert loaded_optimizer.keywords == {"lr": 1e-3}


def test_install_legacy_checkpoint_aliases(monkeypatch):
    legacy_module = SimpleNamespace()
    monkeypatch.setattr(
        checkpoints,
        "import_module",
        lambda module_name: legacy_module,
    )

    checkpoints.install_legacy_checkpoint_aliases()

    assert legacy_module.Trie is Trie


@pytest.mark.parametrize("weights_only", [None, False, True])
def test_fsdp_restore_preserves_trust_policy(monkeypatch, weights_only):
    install_aliases = MagicMock()
    restore = MagicMock(return_value={"global_step": 2})
    monkeypatch.setattr(checkpoints, "install_legacy_checkpoint_aliases", install_aliases)
    monkeypatch.setattr(FSDPStrategy, "load_checkpoint", restore)
    strategy = checkpoints.TrustedFSDPStrategy()

    assert strategy.load_checkpoint("last.ckpt", weights_only=weights_only) == {"global_step": 2}

    expected = False if weights_only is None else weights_only
    restore.assert_called_once_with("last.ckpt", weights_only=expected)
    assert install_aliases.call_count == (0 if expected else 1)


@pytest.mark.parametrize("state_dict_type", ["sharded", "full"])
def test_fsdp_config_uses_trusted_checkpoint_strategy(state_dict_type):
    config = create_strategy_from_config({
        "_strategy_type": "fsdp",
        "_fsdp_config": {"transformer_layer_cls_names": ["EncoderLayer"],
                         "state_dict_type": state_dict_type},
    })

    assert isinstance(config["strategy"], checkpoints.TrustedFSDPStrategy)
    assert config["strategy"]._state_dict_type == state_dict_type


def test_fsdp_subclass_keeps_model_gradient_clipping(monkeypatch):
    model = EncodonPL(optimizer=MagicMock(), scheduler=None)
    model.model = torch.nn.Linear(2, 2)
    model._trainer = SimpleNamespace(strategy=checkpoints.TrustedFSDPStrategy())
    clip_norm = MagicMock()
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip_norm)
    model.clip_gradients = MagicMock()

    model.configure_gradient_clipping(MagicMock(), 1.0, "norm")

    clip_norm.assert_called_once()
    assert list(clip_norm.call_args.args[0]) == list(model.model.parameters())
    assert clip_norm.call_args.args[1] == 1.0
    model.clip_gradients.assert_not_called()
