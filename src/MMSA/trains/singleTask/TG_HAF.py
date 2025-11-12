import logging
from typing import Dict

import torch
import torch.nn as nn
import numpy as np
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from ...utils import MetricsTop, dict_to_str

logger = logging.getLogger('MMSA')

__all__ = ["TG_HAF"]


class TG_HAF:
    """Trainer for the text-guided hierarchical adaptive fusion model."""

    def __init__(self, args) -> None:
        self.args = args
        self.criterion = (
            nn.CrossEntropyLoss()
            if args.train_mode == "classification"
            else nn.L1Loss()
        )
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)

    def _total_loss(self, outputs: Dict[str, torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
        loss = self.criterion(outputs["M"], labels)
        if "align_loss" in outputs:
            loss = loss + self.args.align_weight * outputs["align_loss"]
        return loss

    def do_train(self, model, dataloader, return_epoch_results: bool = False):
        optimizer = optim.Adam(model.parameters(), lr=self.args.learning_rate, weight_decay=self.args.weight_decay)
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.1,
            patience=self.args.patience,
            verbose=True,
        )

        epochs, best_epoch = 0, 0
        if return_epoch_results:
            epoch_results = {"train": [], "valid": [], "test": []}

        min_or_max = "min" if self.args.KeyEval in ["Loss"] else "max"
        best_valid = 1e8 if min_or_max == "min" else -1e8

        while True:
            epochs += 1
            model.train()
            y_pred, y_true = [], []
            train_loss = 0.0
            left_epochs = self.args.update_epochs
            with tqdm(dataloader["train"]) as td:
                for batch_data in td:
                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()
                    left_epochs -= 1

                    vision = batch_data["vision"].to(self.args.device)
                    audio = batch_data["audio"].to(self.args.device)
                    text = batch_data["text"].to(self.args.device)
                    labels = batch_data["labels"]["M"].to(self.args.device)
                    if self.args.train_mode == "classification":
                        labels = labels.view(-1).long()
                    else:
                        labels = labels.view(-1, 1)

                    outputs = model(text, audio, vision)
                    loss = self._total_loss(outputs, labels)
                    loss.backward()

                    if self.args.grad_clip != -1.0:
                        nn.utils.clip_grad_value_(
                            [param for param in model.parameters() if param.requires_grad],
                            self.args.grad_clip,
                        )

                    train_loss += loss.item()
                    y_pred.append(outputs["M"].detach().cpu())
                    y_true.append(labels.detach().cpu())

                    if not left_epochs:
                        optimizer.step()
                        left_epochs = self.args.update_epochs
                if not left_epochs:
                    optimizer.step()

            train_loss = train_loss / len(dataloader["train"])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)
            train_results["Loss"] = round(train_loss, 4)
            logger.info(
                f"TRAIN-({self.args.model_name}) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] >> "
                f"loss: {round(train_loss, 4)} {dict_to_str(train_results)}"
            )

            val_results = self.do_test(model, dataloader["valid"], mode="VAL")
            cur_valid = val_results[self.args.KeyEval]
            scheduler.step(val_results["Loss"])

            is_better = (
                cur_valid <= (best_valid - 1e-6)
                if min_or_max == "min"
                else cur_valid >= (best_valid + 1e-6)
            )
            if is_better:
                best_valid, best_epoch = cur_valid, epochs
                torch.save(model.cpu().state_dict(), self.args.model_save_path)
                model.to(self.args.device)

            if return_epoch_results:
                epoch_results["train"].append(train_results)
                epoch_results["valid"].append(val_results)
                test_results = self.do_test(model, dataloader["test"], mode="TEST")
                epoch_results["test"].append(test_results)

            if epochs - best_epoch >= self.args.early_stop:
                return epoch_results if return_epoch_results else None

    def do_test(
        self,
        model,
        dataloader,
        mode: str = "VAL",
        return_sample_results: bool = False,
    ):
        model.eval()
        y_pred, y_true = [], []
        eval_loss = 0.0
        if return_sample_results:
            ids, sample_results = [], []
            all_labels = []
            features = {
                "Feature_t": [],
                "Feature_a": [],
                "Feature_v": [],
                "Feature_f": [],
            }

        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    vision = batch_data["vision"].to(self.args.device)
                    audio = batch_data["audio"].to(self.args.device)
                    text = batch_data["text"].to(self.args.device)
                    labels = batch_data["labels"]["M"].to(self.args.device)
                    if self.args.train_mode == "classification":
                        labels = labels.view(-1).long()
                    else:
                        labels = labels.view(-1, 1)

                    outputs = model(text, audio, vision)
                    loss = self._total_loss(outputs, labels)
                    eval_loss += loss.item()

                    if return_sample_results:
                        ids.extend(batch_data["id"])
                        for item in features.keys():
                            features[item].append(outputs[item].cpu().detach().numpy())
                        all_labels.extend(labels.cpu().detach().tolist())
                        preds = outputs["M"].cpu().detach().numpy()
                        sample_results.extend(preds.squeeze())

                    y_pred.append(outputs["M"].cpu())
                    y_true.append(labels.cpu())

        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)
        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results["Features"] = features
            eval_results["Labels"] = all_labels

        return eval_results
