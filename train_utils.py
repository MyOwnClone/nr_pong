import torch
from torchmetrics.functional import structural_similarity_index_measure


def SSIM_loss_fn(ground_truth, predicted)->torch.Tensor:
    return torch.sub(1, structural_similarity_index_measure(preds=predicted, target=ground_truth))