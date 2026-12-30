import torch
from monai.losses import DiceLoss

Dicefn = DiceLoss(
    sigmoid=True,
)


def loss(pred_mask, gt_mask, text_loss):
    if pred_mask == None or gt_mask == None:
        return text_loss, torch.tensor(0.0), torch.tensor(0.0), text_loss
    BCE = torch.nn.functional.binary_cross_entropy_with_logits(  # Binary Cross Entropy loss
        pred_mask,
        gt_mask,
    )
    pred_mask = pred_mask.unsqueeze(1)
    gt_mask = gt_mask.unsqueeze(1)

    Dice = Dicefn(pred_mask, gt_mask)
    BCE = BCE.float()
    Dice = Dice.float()
    return text_loss, BCE, Dice, text_loss + 2.0 * BCE + 0.5 * Dice
