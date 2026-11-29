"""Train CRG-3: best validation when enabled; valid_ratio=0 uses train/test and best test."""
import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict, fields
from math import isfinite
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler

from CRG3.config import (ModelConfig, GRAPH_UPDATE_MODES, FUSION_MODES,
                         ATTENTION_HISTORY_SCOPES, ATTENTION_RELATION_GROUPINGS, ATTENTION_ROLE_ORDERS,
                         INPUT_MODALITY_MODES, model_config_from_dict)
from CRG3.data_loader import (Collator, GraphSmileDataset, NUM_CLASSES, to_device,
                       split_train_validation, session_id)
from CRG3.model import CRG3, build_model


_CHECKPOINT_ONLY_FIELDS = ("modality_loss_weight", "speaker_embedding_count",
                           "speaker_position_embeddings", "legacy_relational_update")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="CRG-3 on GraphSmile textf0 features")
    parser.add_argument("--data_path", required=True, help="GraphSmile dataset pickle")
    parser.add_argument("--dataset", choices=NUM_CLASSES, default="IEMOCAP")
    parser.add_argument("--out_dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--loss_type", choices=("ce", "focal"), default="ce",
                        help="Training objective for the emotion classifier. Evaluation reports CE.")
    parser.add_argument("--focal_gamma", type=float, default=2.0,
                        help="Focusing exponent for focal loss. Zero recovers cross-entropy.")
    parser.add_argument("--class_weighting", choices=["none", "inverse_sqrt"], default="none",
                        help="Training class weights computed only from the selected train dialogues")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--limit_dialogs", type=int, default=0, help="First N dialogues per split for a smoke run")
    parser.add_argument("--valid_ratio", type=float, default=0.1,
                        help="Fraction of official train dialogues reserved for validation; 0 disables validation")
    parser.add_argument("--validation_split", choices=("ratio", "session", "native"), default="ratio",
                        help="ratio: hold out train dialogue IDs; session: IEMOCAP session; native: official MELD dev")
    parser.add_argument("--validation_session", type=int, choices=(1, 2, 3, 4), default=1,
                        help="Held-out IEMOCAP session, used only with --validation_split session")
    parser.add_argument("--patience", type=int, default=0,
                        help="Stop after this many epochs without validation weighted-F1 improvement; 0 disables")
    parser.add_argument("--min_epochs", type=int, default=1)
    parser.add_argument("--lr_patience", type=int, default=0,
                        help="Reduce LR after this many stagnant validation epochs; 0 disables")
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--amp", action="store_true", help="Use bfloat16 autocast on supported CUDA GPUs")
    parser.add_argument("--multi_gpu", action="store_true", help="Use all visible CUDA GPUs with DataParallel")
    for field in fields(ModelConfig):
        name = field.name
        if name in _CHECKPOINT_ONLY_FIELDS:
            continue  # Checkpoint metadata, not a training argument.
        options = {}
        if name == "graph_update_mode":
            options.update(choices=GRAPH_UPDATE_MODES,
                           help="Use the CRG role scan or a causal R-GCN/R-GAT encoder")
        if name == "no_selective_scan":
            options["help"] = "Replace SSM with mean pooling of valid GMU role outputs; retain target residual"
        if name == "fusion_mode":
            options.update(choices=FUSION_MODES, help=argparse.SUPPRESS)
        if name == "speaker_embeddings":
            options["help"] = "Add a trainable dialogue-local speaker vector to each projected modality"
        if name == "modalities":
            options.update(choices=INPUT_MODALITY_MODES,
                           help="Select which of Text, Audio and Visual enter the graph and classifier")
        if name == "attention_adjacent_source":
            options["choices"] = ("input", "updated")
        if name == "attention_pool_reduction":
            options["choices"] = ("sum", "mean", "modality_mean")
        if name == "attention_score":
            options["choices"] = ("dot_product", "gat")
        if name == "attention_history_scope":
            options.update(choices=ATTENTION_HISTORY_SCOPES,
                           help="Read joint or intra-modality history. The R-GCN/R-GAT baselines use intra.")
        if name == "attention_relation_grouping":
            options.update(choices=ATTENTION_RELATION_GROUPINGS,
                           help="Pool Same and Diff separately or pool their union into one History role")
        if name == "attention_role_order":
            options.update(choices=ATTENTION_ROLE_ORDERS,
                           help="Order of the separate role tokens entering the local mixer and forward scan")
        if name == "joint_ssm_fusion":
            options.update(choices=(field.default,), help=argparse.SUPPRESS)
        if name == "role_scan_mode":
            options.update(choices=(field.default,), help=argparse.SUPPRESS)
        if name == "joint_local_mixer":
            options["choices"] = ("gmu_tanh_no_uz",)
        if name == "joint_gate_normalization":
            options["choices"] = ("sigmoid",)
        if name == "graph_gate":
            options.update(choices=("on", "off"),
                           help="Role-scan context update gate. Defaults to on for role scan, off for R-GCN/R-GAT.")
        if name == "joint_local_kernel":
            options["choices"] = ("off",)
        if name in ("model_type", "message_mode", "graph_rmsnorm"):
            options["choices"] = (field.default,)
        if isinstance(field.default, bool):
            parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=field.default, **options)
        else:
            parser.add_argument(f"--{name}", type=str if field.default is None else type(field.default),
                                default=field.default, **options)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.hidden < 1 or args.graph_layers < 1:
        parser.error("epochs, batch_size, hidden and graph_layers must be positive")
    if args.local_window < 0:
        parser.error("local_window must be nonnegative")
    if not isfinite(args.focal_gamma) or args.focal_gamma < 0:
        parser.error("focal_gamma must be finite and nonnegative")
    if args.message_mode not in ("projection", "embedding"):
        parser.error("message_mode must be 'projection' or 'embedding'")
    if args.graph_rmsnorm not in ("on", "off"):
        parser.error("graph_rmsnorm must be 'on' or 'off'")
    try:
        cfg = config_from_args(args)
        args.attention_history_scope = cfg.attention_history_scope
        args.attention_adjacent_source = cfg.attention_adjacent_source
        args.graph_gate = cfg.graph_gate
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= args.valid_ratio < 1:
        parser.error("valid_ratio must be in [0, 1)")
    if args.validation_split == "session" and args.dataset not in ("IEMOCAP", "IEMOCAP4"):
        parser.error("session validation is only supported for IEMOCAP")
    if args.validation_split == "native" and args.dataset != "MELD":
        parser.error("native validation is only supported for MELD")
    if args.patience < 0 or args.min_epochs < 1:
        parser.error("patience must be nonnegative and min_epochs positive")
    if args.lr_patience < 0 or not 0 < args.lr_factor < 1 or args.min_lr <= 0:
        parser.error("lr_patience must be nonnegative, lr_factor in (0,1), min_lr positive")
    return args


def config_from_args(args, *, train_loader=None):
    config = {field.name: getattr(args, field.name) for field in fields(ModelConfig)
              if field.name not in _CHECKPOINT_ONLY_FIELDS}
    if args.speaker_embeddings and train_loader is not None:
        config["speaker_embedding_count"] = max(
            max(train_loader.dataset[index]["speaker"]) for index in train_loader.sampler.indices
        ) + 1
    return ModelConfig(**config)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_train_valid_sampler(trainset, valid=0.1, dataset="IEMOCAP", limit_dialogs=0,
                            validation_session=1, validation_split="ratio"):
    train, val = split_train_validation(trainset, dataset, valid, validation_session, limit_dialogs,
                                        validation_split)
    return SubsetRandomSampler(train), SubsetRandomSampler(val) if val else None


def get_IEMOCAP_loaders(batch_size=32, valid=0.1, num_workers=0, pin_memory=False,
                        data_path=None, local_window=20, limit_dialogs=0,
                        dataset="IEMOCAP", validation_session=1, validation_split="ratio",
                        *, modalities="tav"):
    trainset = GraphSmileDataset(data_path, dataset, "train", modalities=modalities)
    testset = GraphSmileDataset(data_path, dataset, "test", modalities=modalities)
    if trainset.feature_dims != testset.feature_dims:
        raise ValueError("Train/test feature dimensions differ")
    if set(trainset.keys) & set(testset.keys):
        raise ValueError("Official train/test dialogue IDs overlap")
    if dataset in ("IEMOCAP", "IEMOCAP4") and any(session_id(k) != 5 for k in testset.keys):
        raise ValueError("IEMOCAP test must contain only session 5")
    train_indices, val_indices = split_train_validation(
        trainset, dataset, valid, validation_session, limit_dialogs, validation_split)
    kwargs = dict(batch_size=batch_size, collate_fn=Collator(local_window, modalities=modalities),
                  num_workers=num_workers, pin_memory=pin_memory)
    train_loader = DataLoader(trainset, sampler=SubsetRandomSampler(train_indices), **kwargs)
    # Sequential validation batches make checkpoint verification deterministic.
    valid_loader = DataLoader(Subset(trainset, val_indices), **kwargs) if val_indices else None
    if limit_dialogs:
        testset = Subset(testset, range(min(limit_dialogs, len(testset))))
    return train_loader, valid_loader, DataLoader(testset, **kwargs)


def get_MELD_loaders(batch_size=32, valid=0.1, num_workers=0, pin_memory=False,
                     data_path=None, local_window=20, limit_dialogs=0, validation_session=1,
                     validation_split="ratio", *, modalities="tav"):
    if validation_split == "native":
        return get_MELD_native_loaders(batch_size, valid, num_workers, pin_memory,
                                      data_path, local_window, limit_dialogs, modalities=modalities)
    return get_IEMOCAP_loaders(batch_size, valid, num_workers, pin_memory,
                              data_path, local_window, limit_dialogs, "MELD", validation_session,
                              validation_split, modalities=modalities)


def get_MELD_native_loaders(batch_size=16, valid=0.1, num_workers=0, pin_memory=False,
                            data_path=None, local_window=10, limit_dialogs=0, *, modalities="tav"):
    """Official MELD train/dev/test. valid=0 merges train+dev and disables dev."""
    if not 0 <= valid < 1:
        raise ValueError("valid must be in [0,1)")
    native = json.loads((Path(__file__).parent / 'meld_native_split.json').read_text())
    digest = hashlib.sha256()
    with Path(data_path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != native['dataset_sha256']:
        raise ValueError("Native MELD manifest does not match this feature pickle")
    trainset = GraphSmileDataset(data_path, 'MELD', 'train', modalities=modalities)
    testset = GraphSmileDataset(data_path, 'MELD', 'test', modalities=modalities)
    groups = {phase: list(map(str, native[source]['ids']))
              for phase, source in [('train', 'train'), ('validation', 'dev'), ('test', 'test')]}
    if set(groups['train']) & set(groups['validation']) or (set(groups['train']) | set(groups['validation'])) & set(groups['test']):
        raise ValueError('Native MELD partitions overlap')
    if set(map(str, trainset.keys)) != set(groups['train']) | set(groups['validation']) or set(map(str, testset.keys)) != set(groups['test']):
        raise ValueError('Native MELD dialogue IDs differ from the feature pickle')
    if trainset.feature_dims != testset.feature_dims:
        raise ValueError('MELD train/test feature dimensions differ')
    if valid == 0:
        groups['train'] = sorted(groups['train'] + groups['validation'], key=int)
        groups['validation'] = []
    lookup = {str(k): i for i, k in enumerate(trainset.keys)}
    test_lookup = {str(k): i for i, k in enumerate(testset.keys)}
    train_ids = [lookup[k] for k in groups['train']]
    val_ids = [lookup[k] for k in groups['validation']]
    test_ids = [test_lookup[k] for k in groups['test']]
    if limit_dialogs:
        train_ids, val_ids, test_ids = (ids[:limit_dialogs] for ids in (train_ids, val_ids, test_ids))
    options = dict(batch_size=batch_size, collate_fn=Collator(local_window, modalities=modalities),
                   num_workers=num_workers, pin_memory=pin_memory)
    return (DataLoader(trainset, sampler=SubsetRandomSampler(train_ids), **options),
            DataLoader(Subset(trainset, val_ids), **options) if val_ids else None,
            DataLoader(Subset(testset, test_ids), **options))


def get_class_weights(train_loader, num_classes, device, weighting="none"):
    """Count labels from the train sampler only; never inspect validation or test."""
    trainset = train_loader.dataset
    labels = np.concatenate([trainset.records[i]["label"] for i in train_loader.sampler.indices])
    counts = np.bincount(labels, minlength=num_classes)
    if weighting == "none":
        return None, counts.tolist()
    if weighting != "inverse_sqrt":
        raise ValueError(f"Unknown class weighting: {weighting}")
    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float64)
    weights[present] = 1.0 / np.sqrt(counts[present])
    weights[present] /= weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32, device=device), counts.tolist()


class FocalLoss(torch.nn.Module):
    """Multiclass focal loss from logits and ground-truth class indices."""

    def __init__(self, gamma, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits, targets):
        if self.gamma == 0:
            return F.cross_entropy(logits, targets, weight=self.weight)
        cross_entropy = F.cross_entropy(logits, targets, reduction="none")
        # Compute 1 - p_true before applying optional class weights.
        error_probability = (-torch.expm1(-cross_entropy)).clamp_min(torch.finfo(cross_entropy.dtype).tiny)
        losses = error_probability.pow(self.gamma) * cross_entropy
        if self.weight is None:
            return losses.mean()
        weights = self.weight[targets]
        return (losses * weights).sum() / weights.sum()


def build_train_loss(args, class_weights):
    if args.loss_type == "focal":
        return FocalLoss(args.focal_gamma, weight=class_weights)
    if class_weights is not None:
        return torch.nn.CrossEntropyLoss(weight=class_weights)
    return F.cross_entropy


def train_or_eval_graph_model(model, loss_function, dataloader, epoch, device,
                              autocast, optimizer=None, train=False, max_grad_norm=1.0):
    """One CRG-3 pass; report utterance-level emotion metrics."""
    if train and optimizer is None:
        raise ValueError("Training requires an optimizer")
    if train:
        model.train()
    else:
        model.eval()
    classification_sum, loss_denominator, modality_sum, n_utterances = 0.0, 0.0, 0.0, 0
    core = model.module if isinstance(model, torch.nn.DataParallel) else model
    use_aux = train and core.modality_heads is not None
    labels, preds = [], []

    with torch.set_grad_enabled(train):
        for data in dataloader:
            batch = to_device(data, device)
            if train:
                optimizer.zero_grad(set_to_none=True)

            with autocast():
                output = model(batch, return_aux=True) if use_aux else {"logits": model(batch)}
                logits = output["logits"]
                mask = batch["mask"]
                losses = core.classification_losses(output, batch["label"], mask, loss_function)
                loss = losses["loss"]

            labels.extend(batch["label"][mask].detach().cpu().tolist())
            preds.extend(logits[mask].detach().argmax(-1).cpu().tolist())
            count = int(mask.sum())
            class_weights = getattr(loss_function, "weight", None)
            batch_denominator = (float(class_weights[batch["label"][mask]].sum().item())
                                 if class_weights is not None else count)
            classification_sum += float(losses["classification_loss"].item()) * batch_denominator
            loss_denominator += batch_denominator
            if use_aux:
                modality_sum += float(losses["modality_loss"].item()) * batch_denominator
            n_utterances += count

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

    if n_utterances == 0:
        raise ValueError("Empty dataloader")
    classification_mean = classification_sum / loss_denominator
    metrics = {"loss": classification_mean,
            "accuracy": 100 * accuracy_score(labels, preds),
            "weighted_f1": 100 * f1_score(labels, preds, average="weighted", zero_division=0),
            "macro_f1": 100 * f1_score(labels, preds, average="macro", zero_division=0),
            "n_utterances": n_utterances}
    if use_aux:
        modality_mean = modality_sum / loss_denominator
        metrics.update(loss=classification_mean + core.cfg.modality_loss_weight * modality_mean,
                       classification_loss=classification_mean, modality_loss=modality_mean)
    return metrics


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if (args.device == "cuda" or
                                    args.device == "auto" and torch.cuda.is_available()) else "cpu")
    use_amp = args.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.amp and not use_amp:
        print("bfloat16 AMP unavailable; using float32", flush=True)

    def autocast():
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp)

    loader_kwargs = dict(batch_size=args.batch_size, valid=args.valid_ratio,
                         num_workers=args.num_workers, pin_memory=False,
                         data_path=args.data_path, local_window=args.local_window,
                         limit_dialogs=args.limit_dialogs, validation_session=args.validation_session,
                         validation_split=args.validation_split, modalities=args.modalities)
    if args.dataset == "IEMOCAP":
        train_loader, valid_loader, test_loader = get_IEMOCAP_loaders(**loader_kwargs)
    elif args.dataset == "MELD":
        train_loader, valid_loader, test_loader = get_MELD_loaders(**loader_kwargs)
    else:
        train_loader, valid_loader, test_loader = get_IEMOCAP_loaders(**loader_kwargs, dataset=args.dataset)
    train_data = train_loader.dataset
    has_validation = valid_loader is not None
    split_sizes = (len(train_loader.sampler),
                   len(valid_loader.dataset) if has_validation else 0,
                   len(test_loader.dataset))
    class_weights, class_counts = get_class_weights(
        train_loader, train_data.num_classes, device, args.class_weighting)
    train_loss_function = build_train_loss(args, class_weights)
    cfg = config_from_args(args, train_loader=train_loader)
    model = build_model(cfg, train_data.feature_dims, train_data.num_classes).to(device)
    if args.multi_gpu:
        if device.type != "cuda" or torch.cuda.device_count() < 2:
            raise RuntimeError("--multi_gpu requires at least two visible CUDA GPUs")
        model = torch.nn.DataParallel(model)
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=args.lr_factor, patience=args.lr_patience,
        min_lr=args.min_lr) if args.lr_patience and has_validation else None)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("best_val.pt", "best_test.pt", "results.json")):
        raise ValueError("Choose a new out_dir; a completed or interrupted run already exists here")
    history, best, stale = [], None, 0
    split_ids = {"train": [str(train_data.keys[i]) for i in train_loader.sampler.indices],
                 "validation": ([str(train_data.keys[i]) for i in valid_loader.dataset.indices]
                                if has_validation else [])}
    test_data = test_loader.dataset
    test_indices = test_data.indices if isinstance(test_data, Subset) else range(len(test_data))
    test_base = test_data.dataset if isinstance(test_data, Subset) else test_data
    split_ids["test"] = [str(test_base.keys[i]) for i in test_indices]
    selection = "best validation weighted F1" if has_validation else "best test weighted F1"
    checkpoint_name = "best_val.pt" if has_validation else "best_test.pt"
    phase = "validation" if has_validation else "test"
    report = {"name": "CRG-3", "selection": selection, "dataset": args.dataset,
              "text_feature": "textf0" if "t" in cfg.modalities else None,
              "config": vars(args), "model_config": asdict(cfg),
              "feature_dims": train_data.feature_dims, "train_class_counts": class_counts,
              "split_dialogue_ids": split_ids,
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "class_weights": class_weights.tolist() if class_weights is not None else None,
              "validation_enabled": has_validation,
              "lr_scheduler_active": scheduler is not None,
              "early_stopping_active": bool(args.patience and has_validation),
              "epochs": history}
    objective = f"focal(gamma={args.focal_gamma:g})" if args.loss_type == "focal" else "ce"
    scan_backend = "PyTorch" if cfg.graph_update_mode == "attention_joint" else "none"
    print(f"CRG3 | {args.dataset} | {cfg.graph_update_mode} | fusion={cfg.fusion_mode} | loss={objective} | device={device} | "
          f"scan={scan_backend} | "
          f"train={split_sizes[0]} val={split_sizes[1]} test={split_sizes[2]} | selection={selection}", flush=True)
    def synchronize():
        if device.type == "cuda":
            for index in range(torch.cuda.device_count() if args.multi_gpu else 1):
                torch.cuda.synchronize(index)

    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        synchronize()
        tick = time.perf_counter()
        epoch_lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_or_eval_graph_model(
            model, train_loss_function, train_loader, epoch, device, autocast,
            optimizer=optimizer, train=True, max_grad_norm=args.max_grad_norm)
        synchronize()
        train_seconds = time.perf_counter() - tick
        eval_start = time.perf_counter()
        eval_metrics = train_or_eval_graph_model(
            model, F.cross_entropy, valid_loader if has_validation else test_loader, epoch, device, autocast)
        synchronize()
        evaluation_seconds = time.perf_counter() - eval_start
        if scheduler is not None:
            scheduler.step(eval_metrics["weighted_f1"])
        record = {"epoch": epoch, "train": train_metrics, phase: eval_metrics,
                  "lr": epoch_lr, "next_lr": optimizer.param_groups[0]["lr"],
                  "train_seconds": train_seconds, "evaluation_seconds": evaluation_seconds}
        history.append(record)
        save_start = time.perf_counter()
        if best is None or eval_metrics["weighted_f1"] > best["weighted_f1"]:
            best = {"epoch": epoch, **eval_metrics}
            stale = 0
            state = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
            torch.save({"model": state, "model_config": asdict(cfg),
                        "feature_dims": train_data.feature_dims, "num_classes": train_data.num_classes,
                        "dataset": args.dataset, "epoch": epoch, "selection": selection,
                        phase + "_metrics": eval_metrics, "split_dialogue_ids": split_ids,
                        "training_config": vars(args)}, out / checkpoint_name)
        else:
            stale += 1
        record["checkpoint_seconds"] = time.perf_counter() - save_start
        record["epoch_seconds"] = time.perf_counter() - tick
        report["best_validation"] = best if has_validation else None
        if not has_validation:
            report["best_test"] = best
        (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"epoch {epoch:03d} train_loss={train_metrics['loss']:.4f} "
              f"train_acc={train_metrics['accuracy']:.2f} train_wF1={train_metrics['weighted_f1']:.2f} "
              f"train_macroF1={train_metrics['macro_f1']:.2f} "
              f"{phase}_acc={eval_metrics['accuracy']:.2f} {phase}_wF1={eval_metrics['weighted_f1']:.2f} "
              f"lr={epoch_lr:.2e} best_epoch={best['epoch']} "
              f"train_seconds={train_seconds:.2f} seconds={record['epoch_seconds']:.2f}", flush=True)
        if has_validation and args.patience and epoch >= args.min_epochs and stale >= args.patience:
            break
    report["training_evaluation_seconds"] = time.perf_counter() - started
    # With validation, test is evaluated only after restoring the selected checkpoint.
    saved = torch.load(out / checkpoint_name, map_location=device, weights_only=False)
    core = model.module if isinstance(model, torch.nn.DataParallel) else model
    core.load_state_dict(saved["model"], strict=True)
    test_metrics = train_or_eval_graph_model(model, F.cross_entropy, test_loader, best["epoch"], device, autocast)
    report["test_at_best_validation" if has_validation else "test_at_best_test"] = {
        "epoch": best["epoch"], **test_metrics}
    report["test_evaluations_during_training"] = 0 if has_validation else len(history)
    report["test_evaluations_after_selection"] = 1
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selection={selection} | epoch={best['epoch']} | selected_wF1={best['weighted_f1']:.2f} | "
          f"test_wF1={test_metrics['weighted_f1']:.2f}", flush=True)


if __name__ == "__main__":
    main()
