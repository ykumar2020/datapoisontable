"""Fit small fixed baselines for a controlled training-data integrity audit."""

import os
from time import perf_counter

import numpy as np


def get_device(mode):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if mode == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was required and no CUDA device is allocated")
    device = torch.device("cuda:0" if torch.cuda.is_available() and mode != "cpu" else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    return torch, device


def features(dataset, train, dev):
    """Return fit-ready features without using held-out labels or fitted vocabulary."""
    if dataset == "sentiment":
        from sklearn.feature_extraction.text import HashingVectorizer

        vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2048,
                                       alternate_sign=False, dtype=np.float32, norm="l2")
        return tuple(vectorizer.transform(text.tolist()).toarray() for text in (train, dev))
    if dataset == "fashion_mnist":
        if any(block.ndim != 3 or block.shape[1:] != (28, 28) or block.dtype != np.uint8
               for block in (train, dev)):
            raise ValueError("Fashion-MNIST requires uint8 N × 28 × 28 arrays")
        return tuple(block[:, None].astype(np.float32) / 255.0 for block in (train, dev))
    if dataset == "har":
        if any(block.ndim != 3 or block.shape[1:] != (128, 9) for block in (train, dev)):
            raise ValueError("HAR requires N × 128 × 9 windows")
        return tuple(np.ascontiguousarray(block.transpose(0, 2, 1), dtype=np.float32)
                     for block in (train, dev))
    if any(block.ndim != 2 or block.shape[1] != 16 for block in (train, dev)):
        raise ValueError("Dry Bean requires N × 16 numeric records")
    return tuple(block.astype(np.float32, copy=False) for block in (train, dev))


def model(torch, dataset, architecture, train, classes):
    nn = torch.nn
    inputs = train[0].numel()
    if architecture == "linear":
        return nn.Sequential(nn.Flatten(), nn.Linear(inputs, classes))
    if dataset == "fashion_mnist":
        return nn.Sequential(nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ReLU(),
                             nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
                             nn.Flatten(), nn.Linear(24 * 7 * 7, classes))
    if dataset == "har":
        return nn.Sequential(nn.Conv1d(9, 24, 5, stride=2, padding=2), nn.ReLU(),
                             nn.Conv1d(24, 32, 5, stride=2, padding=2), nn.ReLU(),
                             nn.Flatten(), nn.Linear(32 * 32, classes))
    return nn.Sequential(nn.Flatten(), nn.Linear(inputs, 96), nn.ReLU(), nn.Linear(96, classes))


def fit(torch, device, dataset, architecture, train, labels, evaluate, classes, seed, epochs, batch_size):
    torch.manual_seed(seed)
    shuffle = torch.Generator(device=device).manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    if dataset in ("dry_bean", "har"):
        dims = (0, 2) if dataset == "har" else (0,)
        scale = train.std(dim=dims, correction=0, keepdim=True).clamp_min(1e-6)
        mean = train.mean(dim=dims, keepdim=True)
        train = (train - mean) / scale
        evaluate = (evaluate - mean) / scale
    network = model(torch, dataset, architecture, train, classes).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.003, weight_decay=0.0001)
    network.train()
    for _ in range(epochs):
        for ids in torch.randperm(len(labels), generator=shuffle, device=device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            output = network(train[ids])
            loss = torch.nn.functional.cross_entropy(output, labels[ids])
            loss.backward()
            optimizer.step()
    network.eval()
    with torch.inference_mode():
        logits = torch.cat([network(part) for part in evaluate.split(batch_size)]).cpu().numpy()
    if not np.isfinite(logits).all():
        raise ValueError("Model produced a non-finite output")
    return logits, perf_counter() - start
