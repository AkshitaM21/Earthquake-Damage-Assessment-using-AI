"""Train and evaluate the two Siamese study workflows."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from siamese_model import SiameseUNet
from xbdmodel import DamageUNet, PixelMetrics, decode, masked_loss


def synthetic(task, split):
    """Deterministic image pairs for execution checks only."""
    rng = np.random.default_rng({"train": 2026, "validation": 2027}[split])
    for i in range(32 if split == "train" else 16):
        pre = rng.uniform(.05, .20, (3, 32, 32)).astype(np.float32)
        post = pre.copy()
        row, col = rng.integers(5, 17, 2)
        patch = np.s_[row:row + 10, col:col + 10]
        valid = np.ones((32, 32), dtype=bool)
        result = {}
        if task == "building":
            severity = i % 4 + 1
            pre[:, patch[0], patch[1]] += .5
            post[severity % 3, patch[0], patch[1]] += .22 + severity * .12
            damage = np.zeros((32, 32), dtype=np.int64)
            damage[patch] = severity
            result.update(damage=damage, building=damage > 0, damage_valid=valid,
                          joint_valid=valid, localization_valid=valid)
        else:
            indicators = np.zeros((3, 32, 32), dtype=bool)
            positive = i % 4 != 0
            if positive:
                indicators[i % 3][patch] = True
                post[i % 3][patch] += .65
            if i % 7 == 0:
                valid[:, :24] = False
                pre[:, :, :24] = 0
                post[:, :, :24] = 0
            result.update(indicators=indicators, observable=valid,
                          segment_mask=np.ones_like(valid), positive=positive)
        result["image"] = np.concatenate([pre, post])
        yield {key: torch.as_tensor(value) for key, value in result.items()}


class CorridorDataset:
    """A validated split of aligned segment windows and independent labels."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            required = ("image", "indicators", "observable", "segment_mask", "positive",
                        "group", "segment_id")
            self.data = {key: data[key] for key in required}
        image = self.data["image"]
        if image.ndim != 4 or image.shape[1] != 6 or min(image.shape[2:]) < 16 or not len(image):
            raise ValueError("Expected nonempty Nx6xHxW images of at least 16 pixels per side")
        if image.dtype != np.uint8:
            raise ValueError("Corridor image array must be uint8 RGB")
        n, _, h, w = image.shape
        for key, expected in {
            "indicators": (n, 3, h, w), "observable": (n, h, w),
            "segment_mask": (n, h, w), "positive": (n,),
        }.items():
            value = self.data[key]
            if value.shape != expected or not np.isin(value, [0, 1]).all():
                raise ValueError(f"{key} must be binary with shape {expected}")
        for key in ("group", "segment_id"):
            values = self.data[key]
            if values.shape != (n,) or values.dtype.kind != "U" or any(not v.strip() for v in values):
                raise ValueError(f"{key} must identify every segment")
        if len(set(self.data["segment_id"])) != n:
            raise ValueError("segment_id must be unique")
        if not self.data["segment_mask"].reshape(n, -1).any(axis=1).all():
            raise ValueError("Every segment must have a nonempty mask")

    def __len__(self):
        return len(self.data["image"])

    def __getitem__(self, index):
        row = {
            key: torch.as_tensor(value[index]).bool()
            for key, value in self.data.items() if key not in {"group", "segment_id", "image"}
        }
        row["image"] = torch.from_numpy(self.data["image"][index]).float() / 255
        return row


def corridor_loss(outputs, batch):
    observed = batch["observable"]
    observation = F.binary_cross_entropy_with_logits(outputs["localization_logits"][:, 0], observed.float())
    indicator = F.binary_cross_entropy_with_logits(
        outputs["damage_logits"], batch["indicators"].float(), reduction="none"
    )
    indicator_mask = observed[:, None].expand_as(indicator)
    return observation + indicator[indicator_mask].sum() / indicator_mask.sum().clamp_min(1)


def component_scores(prediction, truth, valid):
    """Connected-footprint proxy for synthetic rasters whose objects never touch."""
    valid = valid.numpy()
    pred, truth = prediction.numpy(), truth.numpy()
    pred_ids, n_pred = label((pred > 0) & valid)
    truth_ids, n_truth = label((truth > 0) & valid)
    pred_area = np.bincount(pred_ids.ravel(), minlength=n_pred + 1)
    truth_area = np.bincount(truth_ids.ravel(), minlength=n_truth + 1)
    overlap = (pred_ids > 0) & (truth_ids > 0)
    pairs, counts = np.unique(np.column_stack((pred_ids[overlap], truth_ids[overlap])),
                              axis=0, return_counts=True)
    matches = []
    for (pred_id, truth_id), count in zip(pairs, counts):
        iou = count / (pred_area[pred_id] + truth_area[truth_id] - count)
        if iou >= .5:
            matches.append((iou, pred_id, truth_id))
    used_pred, used_truth = set(), set()
    correct = 0
    for _, pred_id, truth_id in sorted(matches, reverse=True):
        if pred_id in used_pred or truth_id in used_truth:
            continue
        used_pred.add(pred_id)
        used_truth.add(truth_id)
        pred_class = np.bincount(pred[pred_ids == pred_id]).argmax()
        truth_class = np.bincount(truth[truth_ids == truth_id]).argmax()
        correct += int(pred_class == truth_class)
    return n_truth, n_pred, len(used_truth), correct


@torch.no_grad()
def score_small(model, data, task, budget, device):
    metrics = PixelMetrics()
    ranked = []
    counts = np.zeros(4, dtype=int)
    model.eval()
    for i, cpu_batch in enumerate(DataLoader(data, batch_size=1)):
        batch = {key: value.to(device) for key, value in cpu_batch.items()}
        image = batch["image"]
        outputs = model(image[:, 3:] if model.mode == "post" else image)
        if task == "building":
            prediction = decode(outputs).cpu()
            metrics.update(prediction, cpu_batch)
            counts += component_scores(prediction[0], cpu_batch["damage"][0],
                                       cpu_batch["joint_valid"][0])
        else:
            observed = (outputs["localization_logits"][0, 0].sigmoid() >= .5)
            segment = batch["segment_mask"][0]
            visible = observed & segment
            coverage = float(visible.sum() / segment.sum())
            risk = float(outputs["damage_logits"][0].sigmoid()[:, visible].mean(dim=1).max()) if coverage >= .5 else None
            segment_id = data.data["segment_id"][i] if isinstance(data, CorridorDataset) else f"{i:06d}"
            ranked.append((risk, segment_id, bool(batch["positive"][0])))
    if task == "building":
        scores = metrics.compute()
        return dict(scenes=len(data), localization_f1=scores["localization_building"]["f1"],
                    severity_macro_f1=scores["damage_macro_f1_four_classes"],
                    reference_components=int(counts[0]), predicted_components=int(counts[1]),
                    matched_components=int(counts[2]), class_correct_components=int(counts[3]))
    eligible = sorted((entry for entry in ranked if entry[0] is not None),
                      key=lambda entry: (-entry[0], entry[1]))
    selected = eligible[:budget]
    positives = sum(entry[2] for entry in ranked)
    hits = sum(entry[2] for entry in selected)
    return dict(segments=len(data), verified_positive=positives, review_budget=budget,
                reviewed=len(selected), true_positive=hits, false_alerts=len(selected) - hits,
                abstained=len(ranked) - len(eligible),
                recall_at_budget=hits / positives if positives else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("building", "corridor"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--xbd-index", type=Path)
    source.add_argument("--corridor-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--review-budget", type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1 or args.review_budget < 1:
        parser.error("epochs and review budget must be positive")
    if (args.xbd_index and args.task != "building") or (args.corridor_dir and args.task != "corridor"):
        parser.error("Select the dataset required for the task")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch.use_deterministic_algorithms(args.device == "cpu")
    device = torch.device(args.device)
    train_raw = None
    if args.synthetic:
        train = list(synthetic(args.task, "train"))
        validation = list(synthetic(args.task, "validation"))
        dataset = "synthetic_procedural_fixture"
    elif args.xbd_index:
        from xbddata import ParentGroupedSampler, PatchDataset, TorchPatchDataset
        train_raw = PatchDataset(args.xbd_index, "train", mode="paired", augment=True, seed=2026)
        train = TorchPatchDataset(train_raw)
        dataset = "xbd_development"
    else:
        train = CorridorDataset(args.corridor_dir / "train.npz")
        validation = CorridorDataset(args.corridor_dir / "validation.npz")
        for key in ("group", "segment_id"):
            if set(train.data[key]) & set(validation.data[key]):
                raise ValueError(f"Training and validation overlap on {key}")
        dataset = "corridor_development"
    args.out.mkdir(parents=True, exist_ok=False)
    learning_rate = .003 if args.synthetic else .0001
    report = dict(dataset=dataset, task=args.task, seed=2026, epochs=args.epochs,
                  training_examples=len(train), learning_rate=learning_rate,
                  training_batch_size=4 if args.synthetic else 1,
                  device=args.device, torch=str(torch.__version__), models={})
    architectures = ("post_only", "early_fusion", "siamese")
    for name in architectures:
        torch.manual_seed(2026)
        width = 4 if args.synthetic else 16
        classes = 4 if args.task == "building" else 3
        mode = "post" if name == "post_only" else "paired"
        if name == "siamese":
            model = SiameseUNet(width, classes)
        else:
            model = DamageUNet(mode, width)
            if classes != 4:
                model.damage = torch.nn.Conv2d(width, classes, 1)
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        losses = []
        for epoch in range(args.epochs):
            if train_raw is not None:
                train_raw.set_epoch(epoch)
            model.train()
            sampler = ParentGroupedSampler(train_raw, shuffle=True) if train_raw is not None else None
            loader = DataLoader(train, batch_size=4 if args.synthetic else 1, shuffle=sampler is None,
                                sampler=sampler,
                                generator=torch.Generator().manual_seed(2026 + epoch))
            total = count = 0
            for batch in loader:
                batch = {key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)}
                image = batch["image"]
                outputs = model(image[:, 3:] if mode == "post" else image)
                if args.task == "building":
                    loss = masked_loss(outputs, batch)
                    if not loss["has_supervision"]:
                        continue
                    loss = loss["total"]
                else:
                    loss = corridor_loss(outputs, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach())
                count += 1
            if not count:
                raise ValueError("No supervised training batches")
            losses.append(total / count)
        if train_raw is not None:
            from xbdtrain import validate
            valid_mode = PatchDataset(args.xbd_index, "validation", mode=mode)
            scores = validate(model, valid_mode, device, .5, False)
        else:
            scores = score_small(model, validation, args.task, args.review_budget, device)
        report["models"][name] = dict(parameters=sum(p.numel() for p in model.parameters()),
                                      epoch_loss=losses, validation=scores)
        torch.save(model.state_dict(), args.out / f"{name}.pt")
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
