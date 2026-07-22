import math

import numpy as np
import pandas as pd
import torch


DEFAULT_TAIL_BINS = "0-5,5-10,10-15,15-20,20-30,30-40"


def build_catalog_item_ids(item_num, padding_item_id=None):







    item_num = int(item_num)
    padding_item_id = item_num if padding_item_id is None else int(padding_item_id)
    if item_num <= 0:
        return np.asarray([], dtype=np.int64)

    if padding_item_id == 0:
        return np.arange(1, item_num + 1, dtype=np.int64)
    if padding_item_id == item_num:
        return np.arange(0, item_num, dtype=np.int64)

    if 0 <= padding_item_id <= item_num:
        candidate_ids = np.arange(0, item_num + 1, dtype=np.int64)
        return candidate_ids[candidate_ids != padding_item_id]
    return np.arange(0, item_num, dtype=np.int64)


def _safe_float(value):
    if isinstance(value, np.generic):
        return float(value)
    return value


def parse_tail_bins(spec=None):
    spec = spec or DEFAULT_TAIL_BINS
    bins = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low_text, high_text = part.split("-", 1)
        elif "_" in part:
            low_text, high_text = part.split("_", 1)
        else:
            raise ValueError(f"Invalid tail bin spec: {part!r}")
        low = float(low_text)
        high = float(high_text)
        if low < 0 or high > 100 or low >= high:
            raise ValueError(f"Invalid tail bin range: {part!r}")
        bins.append((low, high, f"p{int(low):02d}_{int(high):02d}"))
    return bins


def count_train_item_frequency(train_data, item_num, padding_item_id=None):






    padding_item_id = int(item_num if padding_item_id is None else padding_item_id)
    catalog_item_ids = build_catalog_item_ids(item_num, padding_item_id)
    max_catalog_id = int(catalog_item_ids.max()) if catalog_item_ids.size else -1
    freq_size = max(int(item_num) + 1, padding_item_id + 1, max_catalog_id + 1, 1)
    freq = np.zeros(freq_size, dtype=np.int64)
    catalog_mask = np.zeros(freq_size, dtype=bool)
    catalog_mask[catalog_item_ids] = True

    for seq in train_data["seq"].values:
        for item in seq:
            item = int(item)
            if 0 <= item < freq_size and catalog_mask[item]:
                freq[item] += 1

    for item in train_data["next"].values:
        item = int(item)
        if 0 <= item < freq_size and catalog_mask[item]:
            freq[item] += 1
    return freq


def build_long_tail_buckets(train_freq, tail_bin_spec=None, catalog_item_ids=None):
    bins = parse_tail_bins(tail_bin_spec)
    if catalog_item_ids is None:
        catalog_item_ids = np.arange(len(train_freq), dtype=np.int64)
    else:
        catalog_item_ids = np.asarray(catalog_item_ids, dtype=np.int64)
    if catalog_item_ids.size and int(catalog_item_ids.max()) >= len(train_freq):
        train_freq = np.pad(train_freq, (0, int(catalog_item_ids.max()) + 1 - len(train_freq)))
    item_num = int(len(catalog_item_ids))
    order = catalog_item_ids[np.lexsort((catalog_item_ids, train_freq[catalog_item_ids]))]
    buckets = {}
    item_to_bucket = {}

    for low, high, name in bins:
        start = int(math.floor(item_num * low / 100.0))
        end = int(math.floor(item_num * high / 100.0))
        bucket_items = order[start:end].astype(np.int64)
        bucket_set = set(int(x) for x in bucket_items.tolist())
        buckets[name] = {
            "name": name,
            "low": low,
            "high": high,
            "items": bucket_items,
            "item_set": bucket_set,
            "size": int(len(bucket_items)),
            "freq_min": int(train_freq[bucket_items].min()) if len(bucket_items) else 0,
            "freq_max": int(train_freq[bucket_items].max()) if len(bucket_items) else 0,
        }
        for item in bucket_set:
            item_to_bucket[item] = name
    return buckets, item_to_bucket


def build_eval_context(train_data, item_num, topk, padding_item_id=None, tail_bin_spec=None, mask_padding=True):
    padding_item_id = int(item_num if padding_item_id is None else padding_item_id)
    catalog_item_ids = build_catalog_item_ids(item_num, padding_item_id)
    train_freq = count_train_item_frequency(train_data, int(item_num), padding_item_id)
    tail_buckets, item_to_bucket = build_long_tail_buckets(
        train_freq,
        tail_bin_spec,
        catalog_item_ids=catalog_item_ids,
    )
    total_freq = int(train_freq.sum())
    return {
        "item_num": int(item_num),
        "catalog_size": int(len(catalog_item_ids)),
        "catalog_item_ids": catalog_item_ids,
        "topk": list(topk),
        "padding_item_id": padding_item_id,
        "mask_padding": bool(mask_padding),
        "train_freq": train_freq,
        "tail_buckets": tail_buckets,
        "item_to_bucket": item_to_bucket,
        "total_freq": total_freq,
    }


def mask_eval_scores(prediction, eval_context):
    if not eval_context or not eval_context.get("mask_padding", True):
        return prediction
    padding_item_id = eval_context.get("padding_item_id")
    if padding_item_id is None:
        return prediction
    if 0 <= int(padding_item_id) < prediction.size(1):
        prediction[:, int(padding_item_id)] = -torch.inf
    return prediction


def compute_hr_ndcg(topk_items, targets, topk):
    targets = np.asarray(targets, dtype=np.int64)
    hr_list = []
    ndcg_list = []
    total = len(targets)
    for k in topk:
        hits = 0.0
        ndcg = 0.0
        rec_k = topk_items[:, : min(k, topk_items.shape[1])]
        for row, target in zip(rec_k, targets):
            pos = np.where(row == target)[0]
            if pos.size:
                rank = int(pos[0]) + 1
                hits += 1.0
                ndcg += 1.0 / np.log2(rank + 1)
        hr_list.append(hits / total if total else 0.0)
        ndcg_list.append(ndcg / total if total else 0.0)
    return hr_list, ndcg_list


def gini_from_counts(counts):
    counts = np.asarray(counts, dtype=np.float64)
    if counts.size == 0 or counts.sum() <= 0:
        return 0.0
    counts = np.sort(counts)
    n = counts.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2 * index - n - 1) * counts) / (n * counts.sum()))


def _valid_recommendations(rec_lists, catalog_size, catalog_item_ids=None):
    arr = np.asarray(rec_lists, dtype=np.int64)
    if catalog_item_ids is None:
        return arr[(arr >= 0) & (arr < catalog_size)]
    catalog_item_ids = np.asarray(catalog_item_ids, dtype=np.int64)
    if catalog_item_ids.size == 0:
        return np.asarray([], dtype=np.int64)
    mask_size = max(int(catalog_item_ids.max()) + 1, int(arr.max()) + 1 if arr.size else 0, 1)
    catalog_mask = np.zeros(mask_size, dtype=bool)
    catalog_mask[catalog_item_ids] = True
    in_range = (arr >= 0) & (arr < mask_size)
    values = arr[in_range]
    return values[catalog_mask[values]]


def _mean_pairwise_distance(rec_lists, embeddings, metric="euclidean"):
    rec_lists = np.asarray(rec_lists, dtype=np.int64)
    if rec_lists.size == 0 or rec_lists.shape[1] < 2:
        return 0.0
    embeddings = np.asarray(embeddings, dtype=np.float32)
    k = rec_lists.shape[1]
    tri = np.triu_indices(k, 1)
    chunk_size = 64 if embeddings.shape[1] >= 512 else 512
    total = 0.0
    count = 0

    if metric == "cosine":
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = embeddings / norms

    for start in range(0, rec_lists.shape[0], chunk_size):
        batch = rec_lists[start : start + chunk_size]
        batch = np.clip(batch, 0, embeddings.shape[0] - 1)
        x = embeddings[batch]
        if metric == "euclidean":
            norm2 = np.sum(x * x, axis=2, keepdims=True)
            dist2 = norm2 + np.swapaxes(norm2, 1, 2) - 2.0 * np.matmul(x, np.swapaxes(x, 1, 2))
            dist = np.sqrt(np.maximum(dist2, 0.0))
        elif metric == "cosine":
            sim = np.matmul(x, np.swapaxes(x, 1, 2))
            dist = 1.0 - np.clip(sim, -1.0, 1.0)
        else:
            raise ValueError(f"Unknown distance metric: {metric}")
        values = dist[:, tri[0], tri[1]]
        total += float(values.sum())
        count += int(values.size)
    return total / count if count else 0.0


def _inter_list_diversity(rec_lists, catalog_item_ids):

    rec_lists = np.asarray(rec_lists, dtype=np.int64)
    if rec_lists.ndim != 2 or rec_lists.shape[0] < 2 or rec_lists.shape[1] == 0:
        return 0.0

    catalog_item_ids = np.asarray(catalog_item_ids, dtype=np.int64)
    if catalog_item_ids.size == 0:
        return 0.0
    mask_size = max(int(catalog_item_ids.max()) + 1, int(rec_lists.max()) + 1 if rec_lists.size else 0, 1)
    catalog_mask = np.zeros(mask_size, dtype=bool)
    catalog_mask[catalog_item_ids] = True

    arr = rec_lists[(rec_lists >= 0) & (rec_lists < mask_size)]
    arr = arr[catalog_mask[arr]]
    if arr.size == 0:
        return 0.0

    counts = np.bincount(arr, minlength=mask_size).astype(np.float64)
    shared_pairs = float(np.sum(counts * (counts - 1.0) / 2.0))
    user_pairs = float(rec_lists.shape[0] * (rec_lists.shape[0] - 1) / 2.0)
    max_shared = user_pairs * float(rec_lists.shape[1])
    if max_shared <= 0:
        return 0.0
    overlap_ratio = min(1.0, shared_pairs / max_shared)
    return float(1.0 - overlap_ratio)


def _rank_weighted_mean(rec_lists, values_by_item, catalog_item_ids):
    rec_lists = np.asarray(rec_lists, dtype=np.int64)
    if rec_lists.ndim != 2 or rec_lists.size == 0:
        return 0.0

    values_by_item = np.asarray(values_by_item, dtype=np.float64)
    catalog_item_ids = np.asarray(catalog_item_ids, dtype=np.int64)
    if catalog_item_ids.size == 0:
        return 0.0
    mask_size = max(
        int(catalog_item_ids.max()) + 1,
        int(rec_lists.max()) + 1 if rec_lists.size else 0,
        values_by_item.shape[0],
        1,
    )
    if values_by_item.shape[0] < mask_size:
        values_by_item = np.pad(values_by_item, (0, mask_size - values_by_item.shape[0]))

    catalog_mask = np.zeros(mask_size, dtype=bool)
    catalog_mask[catalog_item_ids] = True
    in_range = (rec_lists >= 0) & (rec_lists < mask_size)
    valid = np.zeros_like(rec_lists, dtype=bool)
    valid[in_range] = catalog_mask[rec_lists[in_range]]
    if not valid.any():
        return 0.0

    discounts = 1.0 / np.log2(np.arange(2, rec_lists.shape[1] + 2, dtype=np.float64))
    weights = valid.astype(np.float64) * discounts.reshape(1, -1)
    item_values = np.zeros_like(rec_lists, dtype=np.float64)
    item_values[valid] = values_by_item[rec_lists[valid]]
    denom = float(weights.sum())
    return float((item_values * weights).sum() / denom) if denom > 0 else 0.0


def _coverage_ratio(valid_items, item_set):
    if not item_set:
        return 0.0
    valid_items = np.asarray(valid_items, dtype=np.int64)
    if valid_items.size == 0:
        return 0.0
    return float(len(set(int(x) for x in valid_items.tolist()) & item_set) / len(item_set))


def compute_diversity_metrics(
    recommendations,
    item_embeddings,
    train_freq,
    topk,
    catalog_size,
    tail_buckets=None,
    catalog_item_ids=None,
):
    item_embeddings = np.asarray(item_embeddings, dtype=np.float32)
    train_freq = np.asarray(train_freq, dtype=np.int64)
    if catalog_item_ids is None:
        catalog_item_ids = np.arange(int(catalog_size), dtype=np.int64)
    else:
        catalog_item_ids = np.asarray(catalog_item_ids, dtype=np.int64)
        catalog_size = int(len(catalog_item_ids))

    max_catalog_id = int(catalog_item_ids.max()) if catalog_item_ids.size else -1
    index_size = max(max_catalog_id + 1, train_freq.shape[0], item_embeddings.shape[0], 1)
    if train_freq.shape[0] < index_size:
        train_freq = np.pad(train_freq, (0, index_size - train_freq.shape[0]))
    catalog_mask = np.zeros(index_size, dtype=bool)
    if catalog_item_ids.size:
        catalog_mask[catalog_item_ids] = True

    total_freq = int(train_freq.sum())
    metrics = {}
    bottom_20 = set()
    bottom_40 = set()
    if tail_buckets:
        for name, bucket in tail_buckets.items():
            high = float(bucket["high"])
            if high <= 20:
                bottom_20.update(bucket["item_set"])
            if high <= 40:
                bottom_40.update(bucket["item_set"])

    head_20 = set()
    popularity_percentile_by_item = np.zeros(index_size, dtype=np.float64)
    popularity_complement_by_item = np.zeros(index_size, dtype=np.float64)
    if catalog_item_ids.size:
        catalog_freq = train_freq[catalog_item_ids]
        popularity_order = catalog_item_ids[np.lexsort((catalog_item_ids, catalog_freq))]
        if catalog_size > 1:
            percentiles = np.arange(catalog_size, dtype=np.float64) / float(catalog_size - 1)
        else:
            percentiles = np.zeros(catalog_size, dtype=np.float64)
        popularity_percentile_by_item[popularity_order] = percentiles
        popularity_complement_by_item[popularity_order] = 1.0 - percentiles
        head_start = int(math.floor(catalog_size * 0.8))
        head_20 = set(int(x) for x in popularity_order[head_start:].tolist())

    for k in topk:
        rec_k = np.asarray(recommendations[:, : min(k, recommendations.shape[1])], dtype=np.int64)
        valid_flat = _valid_recommendations(
            rec_k,
            catalog_size,
            catalog_item_ids=catalog_item_ids,
        )
        counts = np.zeros(index_size, dtype=np.float64)
        if valid_flat.size:
            np.add.at(counts, valid_flat, 1.0)
        catalog_counts = counts[catalog_item_ids] if catalog_item_ids.size else np.asarray([], dtype=np.float64)
        total_recs = float(catalog_counts.sum())
        probs = catalog_counts[catalog_counts > 0] / total_recs if total_recs > 0 else np.array([], dtype=np.float64)

        if valid_flat.size:
            avg_pop = float(np.mean(np.log1p(train_freq[valid_flat])))
            novelty_prob = (train_freq[valid_flat].astype(np.float64) + 1.0) / (total_freq + catalog_size)
            novelty = float(np.mean(-np.log2(novelty_prob)))
            tail20_ratio = float(np.mean(np.isin(valid_flat, list(bottom_20)))) if bottom_20 else 0.0
            tail40_ratio = float(np.mean(np.isin(valid_flat, list(bottom_40)))) if bottom_40 else 0.0
        else:
            avg_pop = 0.0
            novelty = 0.0
            tail20_ratio = 0.0
            tail40_ratio = 0.0

        entropy = float(-(probs * np.log(probs)).sum() / np.log(catalog_size)) if probs.size and catalog_size > 1 else 0.0
        entropy_nats = float(-(probs * np.log(probs)).sum()) if probs.size else 0.0
        effective_catalog_size = float(np.exp(entropy_nats)) if probs.size else 0.0
        effective_catalog_ratio = float(effective_catalog_size / catalog_size) if catalog_size else 0.0
        hhi = float(np.sum(probs * probs)) if probs.size else 0.0
        novelty_by_item = np.zeros(index_size, dtype=np.float64)
        if total_freq + catalog_size > 0:
            novelty_by_item = -np.log2((train_freq.astype(np.float64) + 1.0) / (total_freq + catalog_size))
        tail20_by_item = np.zeros(index_size, dtype=np.float64)
        if bottom_20:
            tail20_ids = np.asarray(list(bottom_20), dtype=np.int64)
            tail20_ids = tail20_ids[(tail20_ids >= 0) & (tail20_ids < index_size)]
            tail20_by_item[tail20_ids] = 1.0
        tail40_by_item = np.zeros(index_size, dtype=np.float64)
        if bottom_40:
            tail40_ids = np.asarray(list(bottom_40), dtype=np.int64)
            tail40_ids = tail40_ids[(tail40_ids >= 0) & (tail40_ids < index_size)]
            tail40_by_item[tail40_ids] = 1.0
        head20_by_item = np.zeros(index_size, dtype=np.float64)
        if head_20:
            head20_ids = np.asarray(list(head_20), dtype=np.int64)
            head20_ids = head20_ids[(head20_ids >= 0) & (head20_ids < index_size)]
            head20_by_item[head20_ids] = 1.0

        metrics[k] = {
            "ILD-E": _mean_pairwise_distance(rec_k, item_embeddings, metric="euclidean"),
            "ILD-Cos": _mean_pairwise_distance(rec_k, item_embeddings, metric="cosine"),
            "Gini": gini_from_counts(catalog_counts),
            "UniqueCount": int(np.count_nonzero(catalog_counts)),
            "Coverage": float(np.count_nonzero(catalog_counts) / catalog_size) if catalog_size else 0.0,
            "UniqueRatio": float(np.count_nonzero(catalog_counts) / total_recs) if total_recs > 0 else 0.0,
            "Entropy": entropy,
            "EffectiveCatalogSize": effective_catalog_size,
            "EffectiveCatalogRatio": effective_catalog_ratio,
            "HHI": hhi,
            "Simpson": float(1.0 - hhi),
            "InterListDiversity": _inter_list_diversity(rec_k, catalog_item_ids),
            "AvgLogPopularity": avg_pop,
            "AvgPopularityPercentile": float(np.mean(popularity_percentile_by_item[valid_flat])) if valid_flat.size else 0.0,
            "PopularityComplement": float(np.mean(popularity_complement_by_item[valid_flat])) if valid_flat.size else 0.0,
            "RankedPopularityComplement": _rank_weighted_mean(rec_k, popularity_complement_by_item, catalog_item_ids),
            "Novelty": novelty,
            "RankedNovelty": _rank_weighted_mean(rec_k, novelty_by_item, catalog_item_ids),
            "Tail20Exposure": tail20_ratio,
            "Tail40Exposure": tail40_ratio,
            "Tail20CatalogCoverage": _coverage_ratio(valid_flat, bottom_20),
            "Tail40CatalogCoverage": _coverage_ratio(valid_flat, bottom_40),
            "Head20Exposure": float(np.mean(np.isin(valid_flat, list(head_20)))) if valid_flat.size and head_20 else 0.0,
            "Head20CatalogCoverage": _coverage_ratio(valid_flat, head_20),
            "RankedTail20Exposure": _rank_weighted_mean(rec_k, tail20_by_item, catalog_item_ids),
            "RankedTail40Exposure": _rank_weighted_mean(rec_k, tail40_by_item, catalog_item_ids),
            "RankedHead20Exposure": _rank_weighted_mean(rec_k, head20_by_item, catalog_item_ids),
        }
    return metrics


def compute_long_tail_metrics(recommendations, targets, topk, item_to_bucket, bucket_names):
    targets = np.asarray(targets, dtype=np.int64)
    metrics = {
        name: {
            "count": 0,
            "hr": [0.0 for _ in topk],
            "ndcg": [0.0 for _ in topk],
        }
        for name in bucket_names
    }

    for row, target in zip(recommendations, targets):
        bucket_name = item_to_bucket.get(int(target))
        if bucket_name not in metrics:
            continue
        bucket = metrics[bucket_name]
        bucket["count"] += 1
        for idx, k in enumerate(topk):
            rec_k = row[: min(k, len(row))]
            pos = np.where(rec_k == target)[0]
            if pos.size:
                rank = int(pos[0]) + 1
                bucket["hr"][idx] += 1.0
                bucket["ndcg"][idx] += 1.0 / np.log2(rank + 1)

    for bucket in metrics.values():
        count = bucket["count"]
        if count > 0:
            bucket["hr"] = [value / count for value in bucket["hr"]]
            bucket["ndcg"] = [value / count for value in bucket["ndcg"]]
    return metrics


def flatten_eval_metrics(diversity_metrics=None, long_tail_metrics=None, topk=None):
    flat = {}
    topk = list(topk or [])
    if diversity_metrics:
        for k, metric_values in diversity_metrics.items():
            for name, value in metric_values.items():
                flat[f"Diversity_{name}@{k}"] = _safe_float(value)
    if long_tail_metrics:
        for bucket_name, bucket in long_tail_metrics.items():
            flat[f"LongTail_{bucket_name}_Count"] = int(bucket["count"])
            for idx, k in enumerate(topk):
                flat[f"LongTail_{bucket_name}_HR@{k}"] = float(bucket["hr"][idx])
                flat[f"LongTail_{bucket_name}_NDCG@{k}"] = float(bucket["ndcg"][idx])
    return flat


def log_scalar(writer, tag, value, step):
    if writer is not None:
        writer.add_scalar(tag=tag, scalar_value=float(value), global_step=step)


def print_accuracy_table(topk, hr_list, ndcg_list):
    header = []
    values = []
    for k, hr, ndcg in zip(topk, hr_list, ndcg_list):
        header.extend([f"HR@{k}", f"NDCG@{k}"])
        values.extend([hr, ndcg])
    print(" ".join(f"{name:<10s}" for name in header))
    print(" ".join(f"{value:<10.6f}" for value in values))


def print_diversity_metrics(metrics, topk):
    print("Diversity Metrics:")
    for k in topk:
        values = metrics[k]
        print(
            f"Top@{k}: "
            f"ILD-E={values['ILD-E']:.6f}, "
            f"ILD-Cos={values['ILD-Cos']:.6f}, "
            f"Gini={values['Gini']:.6f}, "
            f"Coverage={values['Coverage']:.6f}, "
            f"UniqueCount={values['UniqueCount']:.0f}, "
            f"UniqueRatio={values['UniqueRatio']:.6f}, "
            f"Entropy={values['Entropy']:.6f}, "
            f"EffectiveCatalogSize={values['EffectiveCatalogSize']:.6f}, "
            f"EffectiveCatalogRatio={values['EffectiveCatalogRatio']:.6f}, "
            f"HHI={values['HHI']:.6f}, "
            f"Simpson={values['Simpson']:.6f}, "
            f"InterListDiversity={values['InterListDiversity']:.6f}, "
            f"AvgLogPopularity={values['AvgLogPopularity']:.6f}, "
            f"AvgPopularityPercentile={values['AvgPopularityPercentile']:.6f}, "
            f"PopularityComplement={values['PopularityComplement']:.6f}, "
            f"RankedPopularityComplement={values['RankedPopularityComplement']:.6f}, "
            f"Novelty={values['Novelty']:.6f}, "
            f"RankedNovelty={values['RankedNovelty']:.6f}, "
            f"Tail20Exposure={values['Tail20Exposure']:.6f}, "
            f"Tail40Exposure={values['Tail40Exposure']:.6f}, "
            f"Tail20CatalogCoverage={values['Tail20CatalogCoverage']:.6f}, "
            f"Tail40CatalogCoverage={values['Tail40CatalogCoverage']:.6f}, "
            f"Head20Exposure={values['Head20Exposure']:.6f}, "
            f"Head20CatalogCoverage={values['Head20CatalogCoverage']:.6f}, "
            f"RankedTail20Exposure={values['RankedTail20Exposure']:.6f}, "
            f"RankedTail40Exposure={values['RankedTail40Exposure']:.6f}, "
            f"RankedHead20Exposure={values['RankedHead20Exposure']:.6f}"
        )


def print_long_tail_metrics(metrics, topk):
    print("Long-tail Target Metrics:")
    for bucket_name, bucket in metrics.items():
        row = [f"{bucket_name}", f"count={bucket['count']}"]
        for idx, k in enumerate(topk):
            row.append(f"HR@{k}={bucket['hr'][idx]:.6f}")
            row.append(f"NDCG@{k}={bucket['ndcg'][idx]:.6f}")
        print("  " + ", ".join(row))


def log_eval_metrics(writer, is_val, itr, topk, hr_list, ndcg_list, diversity_metrics=None, long_tail_metrics=None):
    prefix = "Evaluation" if is_val else "Test"
    for k, hr, ndcg in zip(topk, hr_list, ndcg_list):
        log_scalar(writer, f"{prefix}/HR@{k}", hr, itr)
        log_scalar(writer, f"{prefix}/NDCG@{k}", ndcg, itr)

        log_scalar(writer, f"{prefix}/hr_list{k}", hr, itr)
        log_scalar(writer, f"{prefix}/ndcg_list{k}", ndcg, itr)

    if not is_val and diversity_metrics:
        for k, metric_values in diversity_metrics.items():
            for name, value in metric_values.items():
                log_scalar(writer, f"Test/Diversity/{name}@{k}", value, itr)

    if not is_val and long_tail_metrics:
        for bucket_name, bucket in long_tail_metrics.items():
            log_scalar(writer, f"Test/LongTail/{bucket_name}/Count", bucket["count"], itr)
            for idx, k in enumerate(topk):
                log_scalar(writer, f"Test/LongTail/{bucket_name}/HR@{k}", bucket["hr"][idx], itr)
                log_scalar(writer, f"Test/LongTail/{bucket_name}/NDCG@{k}", bucket["ndcg"][idx], itr)


def evaluate_recommendations(model, eval_data_path, diff, device, writer, is_val, itr, args, topk, eval_context):
    eval_data = pd.read_pickle(eval_data_path)
    model.eval()
    batch_size = int(getattr(args, "eval_batch_size", getattr(args, "batch_size", 100)))
    max_k = max(topk)

    seq = list(eval_data["seq"].values)
    len_seq = list(eval_data["len_seq"].values)
    targets = [int(x) for x in eval_data["next"].values]
    num_total = len(seq)

    all_recommendations = []
    test_item_emb = model.item_embeddings.weight

    with torch.no_grad():
        for start in range(0, num_total, batch_size):
            end = min(start + batch_size, num_total)
            seq_b = seq[start:end]
            len_seq_b = len_seq[start:end]
            if not seq_b:
                continue

            states = torch.LongTensor(np.asarray(seq_b)).to(device)
            prediction, test_item_emb = model.predict(states, np.asarray(len_seq_b), diff)
            prediction = mask_eval_scores(prediction, eval_context)
            _, top_items = prediction.topk(min(max_k, prediction.size(1)), dim=1, largest=True, sorted=True)
            all_recommendations.append(top_items.cpu().numpy().astype(np.int64))

    if all_recommendations:
        recommendations = np.vstack(all_recommendations)
    else:
        recommendations = np.zeros((0, max_k), dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)

    hr_list, ndcg_list = compute_hr_ndcg(recommendations, targets, topk)
    print_accuracy_table(topk, hr_list, ndcg_list)

    diversity_metrics = None
    long_tail_metrics = None
    extra_metrics = {}

    if not is_val:
        item_embeddings = test_item_emb.detach().cpu().numpy()
        diversity_metrics = compute_diversity_metrics(
            recommendations=recommendations,
            item_embeddings=item_embeddings,
            train_freq=eval_context["train_freq"],
            topk=topk,
            catalog_size=eval_context.get("catalog_size", eval_context["item_num"]),
            tail_buckets=eval_context["tail_buckets"],
            catalog_item_ids=eval_context.get("catalog_item_ids"),
        )
        long_tail_metrics = compute_long_tail_metrics(
            recommendations=recommendations,
            targets=targets,
            topk=topk,
            item_to_bucket=eval_context["item_to_bucket"],
            bucket_names=list(eval_context["tail_buckets"].keys()),
        )
        print_diversity_metrics(diversity_metrics, topk)
        print_long_tail_metrics(long_tail_metrics, topk)
        extra_metrics = flatten_eval_metrics(diversity_metrics, long_tail_metrics, topk)

    log_eval_metrics(writer, is_val, itr, topk, hr_list, ndcg_list, diversity_metrics, long_tail_metrics)
    model.train()
    return hr_list, ndcg_list, extra_metrics
