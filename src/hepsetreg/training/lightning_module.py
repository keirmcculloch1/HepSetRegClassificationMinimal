"""
LightningModule wiring a backbone+head model into a training loop: a plain
pointwise regression loss (MSE by default, via `losses.RegressionLoss`)
against EventDataset5's (already z-scored) "target".

Model-agnostic: works with `EventRegressor` (backbone.py + head.py) as-is,
or any `nn.Module` whose `forward(batch) -> (B, output_dim)` matches that
shape.
"""

from __future__ import annotations

import pytorch_lightning as pl
import torch

from hepsetreg.losses.losses import RegressionLoss

import torch.nn as nn

import numpy as np

import torch.nn.functional as F

#Causes circular import issue atm - therefore defined again in this file
#Should put these functions in a seperate file at some point

#Average rank of the target amongst the prediction logits
#Divided by the number of classes
def normalised_average_target_rank(targets,prediction_logits):

    #Total number of classes
    num_classes = len(prediction_logits[0])

    #Unsqueeze turns targets from shape N_events to N_events x 1
    #Gather gets the logit corresponding to the true target
    #Resulting in an N_events x 1 array of the logit value of the target classes
    target_logits = torch.gather(prediction_logits, 1, targets.unsqueeze(1))

    #Pytorch broadcasts target_logits from N_events x 1 to N_events x N_classes, filling each row with the same value
    #The number of prediction logits greater than the logit corresponding to the target gives the ranking of the target
    #Eg. if 2 logits are larger than the target logit then the target is ranked #3 (hence the +1)
    ranks = (prediction_logits > target_logits).sum(dim=1) + 1

    #Take average of the ranks of the targets
    mean_rank = ranks.float().mean()

    #Divide by the number of classes
    return mean_rank / num_classes

class EventRegressionModule(pl.LightningModule):
    def __init__(self, model, learning_rate=1e-3, weight_decay=0.0, loss_kind="mse", scheduler_fn=None):
        super().__init__()
        self.model = model
        self.loss_fn = RegressionLoss(kind=loss_kind)
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.scheduler_fn = scheduler_fn  # optimizer -> LR scheduler, or None for a constant LR
        self.save_hyperparameters(ignore=["model", "scheduler_fn"])

    def forward(self, batch):
        return self.model(batch)

    def _shared_step(self, batch, stage):
        pred = self.model(batch)
        loss = self.loss_fn(pred, batch["target"])
        self.log(
            f"{stage}_loss", loss,
            on_step=(stage == "train"), on_epoch=True, prog_bar=True,
            batch_size=batch["target"].shape[0],
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def predict_step(self, batch, batch_idx):
        """Returns the (still z-scored) prediction and target for one batch,
        moved to CPU. The run_*.py predict() functions concatenate these
        across all batches from Trainer.predict()'s returned list, then
        unscale once at the end -- Trainer.predict() already handles model
        eval-mode, no_grad, and per-batch device transfer, so there's no
        manual loop or .to(device) needed on the caller's side."""
        pred = self.model(batch)
        return {"pred": pred.cpu(), "target": batch["target"].cpu()}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay,
                                      fused=True)  # Requires PyTorch 2.0+ and CUDA)
        if self.scheduler_fn is None:
            return optimizer
        scheduler = self.scheduler_fn(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}

class EventClassificationModule(pl.LightningModule):
    def __init__(self, model, learning_rate=1e-3, weight_decay=0.0, scheduler_fn=None):
        super().__init__()
        self.model = model

        #Loss function is cross entropy loss only
        self.loss_fn = nn.CrossEntropyLoss()

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.scheduler_fn = scheduler_fn  # optimizer -> LR scheduler, or None for a constant LR
        self.save_hyperparameters(ignore=["model", "scheduler_fn"])

    def forward(self, batch):
        return self.model(batch)

    def _shared_step(self, batch, stage):
        preds = self.model(batch)

        total_loss = 0

        for i, feature in enumerate(preds):
            total_loss += self.loss_fn(feature, batch["target"][i])

        loss = total_loss
        
        self.log(
            f"{stage}_loss", loss,
            on_step=(stage == "train"), on_epoch=True, prog_bar=True,
            batch_size=batch["target"].shape[0],
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def predict_step(self, batch, batch_idx):
        """Returns the (still z-scored) prediction and target for one batch,
        moved to CPU. The run_*.py predict() functions concatenate these
        across all batches from Trainer.predict()'s returned list, then
        unscale once at the end -- Trainer.predict() already handles model
        eval-mode, no_grad, and per-batch device transfer, so there's no
        manual loop or .to(device) needed on the caller's side."""
        preds = self.model(batch)
        #Preds is a tuple so iterate through each sub-tensor to apply .cpu()
        return {"pred": [pred.cpu() for pred in preds], "target": batch["target"].cpu()}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay,
                                      fused=True)  # Requires PyTorch 2.0+ and CUDA)
        if self.scheduler_fn is None:
            return optimizer
        scheduler = self.scheduler_fn(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}

class MultiDimensionalEventClassificationModule(pl.LightningModule):
    def __init__(self, model, token_shape, learning_rate=1e-3, weight_decay=0.0, scheduler_fn=None):
        super().__init__()
        self.model = model

        #Loss function is cross entropy loss only
        self.loss_fn = nn.CrossEntropyLoss()

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.scheduler_fn = scheduler_fn  # optimizer -> LR scheduler, or None for a constant LR
        self.save_hyperparameters(ignore=["model", "scheduler_fn"])

        #Save token shape as a tensor
        shape_tensor = torch.tensor(token_shape, dtype=torch.long)

        #Strides: the numbers you have to floor divide by to get the distance along each dimension/feature
        strides = torch.empty(len(token_shape), dtype=torch.long)

        #Calculate strides
        strides[-1] = 1
        strides[:-1] = torch.cumprod(shape_tensor.flip(0)[:-1],dim=0).flip(0)

        token_ids = torch.arange(torch.prod(shape_tensor),dtype=torch.long)

        #Mapping from token to bins
        coords_table = ((token_ids[:, None] // strides)% shape_tensor)

        #Save the coordinate table in a way that will mean lightning moves it to the correct device
        self.register_buffer("coords_table", coords_table)

    def forward(self, batch):
        return self.model(batch)

    def _shared_step(self, batch, stage):
        preds = self.model(batch)

        loss = self.loss_fn(preds, batch["target"])
        
        self.log(
            f"{stage}_loss", loss,
            on_step=(stage == "train"), on_epoch=True, prog_bar=True,
            batch_size=batch["target"].shape[0],
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def predict_step(self, batch, batch_idx):
        """Returns the (still z-scored) prediction and target for one batch,
        moved to CPU. The run_*.py predict() functions concatenate these
        across all batches from Trainer.predict()'s returned list, then
        unscale once at the end -- Trainer.predict() already handles model
        eval-mode, no_grad, and per-batch device transfer, so there's no
        manual loop or .to(device) needed on the caller's side."""
        #Get token logits
        logits = self.model(batch)

        #Find predicted token
        tokens = torch.argmax(logits, dim=-1)

        #Convert to bin space / coords
        ###pred = ((tokens[..., None] // self.strides) % self.token_shape).T
        pred = (self.coords_table[tokens]).T

        #Return the bin values instead of the (massive) logit tensor as the logits aren't needed in predict()
        #This saves huge amounts of memory and allows pl.Trainer to be used
        return {"pred": pred.cpu(), "target": batch["target"].cpu()}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay,
                                      fused=True)  # Requires PyTorch 2.0+ and CUDA)
        if self.scheduler_fn is None:
            return optimizer
        scheduler = self.scheduler_fn(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}

class MultiDimensionalOLLEventClassificationModule(pl.LightningModule):
    def __init__(self, model, token_shape, k=1, learning_rate=1e-3, weight_decay=0.0, scheduler_fn=None):
        super().__init__()
        self.model = model

        #Loss function is cross entropy loss only
        self.loss_fn = nn.CrossEntropyLoss()

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.scheduler_fn = scheduler_fn  # optimizer -> LR scheduler, or None for a constant LR
        self.save_hyperparameters(ignore=["model", "scheduler_fn"])

        #Save token shape as a tensor
        shape_tensor = torch.tensor(token_shape, dtype=torch.long)

        #Strides: the numbers you have to floor divide by to get the distance along each dimension/feature
        strides = torch.empty(len(token_shape), dtype=torch.long)

        #Calculate strides
        strides[-1] = 1
        strides[:-1] = torch.cumprod(shape_tensor.flip(0)[:-1],dim=0).flip(0)

        token_ids = torch.arange(torch.prod(shape_tensor),dtype=torch.long)

        #Mapping from token to bins
        coords_table = ((token_ids[:, None] // strides)% shape_tensor)

        #Save the coordinate table in a way that will mean lightning moves it to the correct device
        self.register_buffer("coords_table", coords_table)

        self.k = k

    def forward(self, batch):
        return self.model(batch)

    def multidimensional_oll(self,logits,targets):

        #Find the top k predictions for each event
        topk_logits, topk_indices = torch.topk(logits, k=self.k, dim=-1)

        #Convert logits to probabilities
        topk_probs = F.softmax(topk_logits, dim=-1)

        #Convert the prediction tokens to their coordinates in the bin space
        ###pred_coords = (topk_indices[..., None] // self.strides) % self.token_shape
        pred_coords = self.coords_table[topk_indices]

        #Transpose the targets to be event-led
        target_coords = targets.T

        #Difference between predicted and target bin coords
        diff = pred_coords - target_coords[:, None, :]

        #Calculate the distance squared (square root adds complexity for little gain)
        weights = weights = diff.float().square().sum(dim=-1)

        #One minus the probability
        one_minus_prob = torch.clamp(1.0 - topk_probs,min=1e-7)

        #Calculate loss for each event
        losses = -(torch.log(one_minus_prob) * weights).mean(dim=-1)

        #Average losses over all events
        return losses.mean()

    def _shared_step(self, batch, stage):
        preds = self.model(batch)

        loss = self.loss_fn(preds, batch["target"])

        #Add multidimensional OLL to overall loss
        loss += self.multidimensional_oll(preds,batch["binned_target"])
        
        self.log(
            f"{stage}_loss", loss,
            on_step=(stage == "train"), on_epoch=True, prog_bar=True,
            batch_size=batch["target"].shape[0],
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def predict_step(self, batch, batch_idx):
        """Returns the (still z-scored) prediction and target for one batch,
        moved to CPU. The run_*.py predict() functions concatenate these
        across all batches from Trainer.predict()'s returned list, then
        unscale once at the end -- Trainer.predict() already handles model
        eval-mode, no_grad, and per-batch device transfer, so there's no
        manual loop or .to(device) needed on the caller's side."""
        #Get token logits
        logits = self.model(batch)

        #Find predicted token
        tokens = torch.argmax(logits, dim=-1)

        #Convert to bin space / coords
        ###pred = ((tokens[..., None] // self.strides) % self.token_shape).T
        pred = (self.coords_table[tokens]).T

        #Return the bin values instead of the (massive) logit tensor as the logits aren't needed in predict()
        #This saves huge amounts of memory and allows pl.Trainer to be used
        return {"pred": pred.cpu(), "target": batch["target"].cpu()}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay,
                                      fused=True)  # Requires PyTorch 2.0+ and CUDA)
        if self.scheduler_fn is None:
            return optimizer
        scheduler = self.scheduler_fn(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}

class EventClusteringModule(pl.LightningModule):
    def __init__(self, model, learning_rate=1e-3, weight_decay=0.0, scheduler_fn=None):
        super().__init__()
        self.model = model

        #Loss function is cross entropy loss only
        self.loss_fn = nn.CrossEntropyLoss()

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.scheduler_fn = scheduler_fn  # optimizer -> LR scheduler, or None for a constant LR
        self.save_hyperparameters(ignore=["model", "scheduler_fn"])

    def forward(self, batch):
        return self.model(batch)

    def _shared_step(self, batch, stage):
        preds = self.model(batch)

        loss = self.loss_fn(preds, batch["target"])
        
        self.log(
            f"{stage}_loss", loss,
            on_step=(stage == "train"), on_epoch=True, prog_bar=True,
            batch_size=batch["target"].shape[0],
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def predict_step(self, batch, batch_idx):
        """Returns the (still z-scored) prediction and target for one batch,
        moved to CPU. The run_*.py predict() functions concatenate these
        across all batches from Trainer.predict()'s returned list, then
        unscale once at the end -- Trainer.predict() already handles model
        eval-mode, no_grad, and per-batch device transfer, so there's no
        manual loop or .to(device) needed on the caller's side."""
        pred = self.model(batch)
        return {"pred": pred.cpu(), "target": batch["target"].cpu()}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay,
                                      fused=True)  # Requires PyTorch 2.0+ and CUDA)
        if self.scheduler_fn is None:
            return optimizer
        scheduler = self.scheduler_fn(optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}