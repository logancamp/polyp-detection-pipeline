# standard libraries
import lightning as L
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

# my modules
from baseline.data import ImageSet


# U-Net initialized
# Uses an ImageNet-pretrained ResNet-34 encoder
# Trained with Dice + BCE loss and AdamW.
class SegModel(L.LightningModule):
    def __init__(self, lr, epochs, pretrained=True, in_channels=3, weight_decay=1e-4, dice_w=1.0, bce_w=1.0):
        super().__init__()
        self.unet = smp.Unet(
            "resnet34", 
            encoder_weights="imagenet" if pretrained else None, 
            classes=1,
            in_channels=in_channels # v2 uses 4 with --depth
        )
        
        self.dice_loss = smp.losses.DiceLoss(mode="binary")
        self.bce_loss = smp.losses.SoftBCEWithLogitsLoss()
        self.lr, self.epochs = lr, epochs
        self.weight_decay, self.dice_w, self.bce_w = weight_decay, dice_w, bce_w # v2's hyperparameters

    def training_step(self, batch, _):
        x, y = batch
        logits = self.unet(x)
        loss = self.dice_w * self.dice_loss(logits, y) + self.bce_w * self.bce_loss(logits, y)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        return [opt], [torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)]


@torch.no_grad()
def predict(unet, images, ids=None, batch=16):
    # used by the loop and by the test evaluation
    was_training = unet.training # so training isn't left in eval mode
    unet.eval()
    ids = list(range(len(images))) if ids is None else list(ids)
    device = next(unet.parameters()).device
    loader = DataLoader(ImageSet(images, ids), batch_size=batch)
    probs = torch.cat([torch.sigmoid(unet(x.to(device)))[:, 0].float().cpu() for x in loader]).numpy()
    unet.train(was_training)
    return dict(zip(ids, probs))
