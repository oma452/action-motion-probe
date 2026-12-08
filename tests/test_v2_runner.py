import torch

from action_probe.v2.runner import _top_predictions


def test_top_predictions_returns_scalar_top1_and_topk_list():
    top1, topk = _top_predictions(torch.tensor([0.1, 0.8, 0.3, 0.2, 0.4, 0.5]))
    assert top1 == 1
    assert topk == [1, 5, 4, 2, 3]
