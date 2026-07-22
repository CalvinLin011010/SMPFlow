import numpy as np
import pandas as pd
import math
import random
import argparse
import os
import sys
import logging
import time as Time
import datetime
from metrics import calculate_hit, extract_axis_1, gini_coefficient
from evaluation import (
    build_eval_context,
    compute_diversity_metrics,
    compute_long_tail_metrics,
    flatten_eval_metrics,
    print_long_tail_metrics,
)
from layers import *
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import copy
from scipy import integrate
import torch.nn.functional as F

logging.getLogger().setLevel(logging.INFO)

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', 't', '1'):
        return True
    elif v.lower() in ('false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def parse_args():
    parser = argparse.ArgumentParser(description="SMPFlow")
    parser.add_argument('--model', '--Model', dest='model', type=str, default="SMPFlow",
                        help='model name ')
    parser.add_argument('--epoch', type=int, default=1000,
                        help='Number of max epochs.')
    parser.add_argument('--data', nargs='?', default='yoochoose',
                        help='dataset directory name under ./data ')
    parser.add_argument('--random_seed', type=int, default=100,
                        help='random seed ')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size ')
    parser.add_argument('--eval_batch_size', type=int, default=100,
                        help='Batch size for validation and test.')
    parser.add_argument('--hidden_size', type=int, default=64,
                        help='Number of hidden factors, i.e., embedding size.')
    parser.add_argument('--device', type=int, default=0,
                        help='cuda device ')
    parser.add_argument('--dropout_rate', type=float, default=0.1,
                        help='dropout ')
    parser.add_argument('--p', type=float, default=0.1,
                        help='')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate ')
    parser.add_argument('--sigma', type=float, default=0.2,
                        help='Noise intensity ')
    parser.add_argument("--z", default=3, type=int, help='Cutoff index of DFT')
    parser.add_argument('--eps_train', type=float, default=0.00001,
                        help='Time step for adding noise during training ')
    parser.add_argument('--eps_test', type=float, default=0.0001,
                        help='Time step for adding noise during sampling ')
    parser.add_argument('--rtol', type=float, default=0.0001,
                        help='Relative Tolerance ')
    parser.add_argument('--atol', type=float, default=0.00001,
                        help='Absolute Tolerance ')
    parser.add_argument('--diffuser_type', type=str, default='mlp1',
                        help='type of diffuser, mlp1, mlp2')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='')
    parser.add_argument('--num_head', type=int, default=1,
                        help='')
    parser.add_argument('--InfoNCE', type=str2bool, default=False,
                        help='contrast loss ')
    parser.add_argument('--alpha', type=float, default=0.9,
                        help='weight of loss ')
    parser.add_argument('--temperature', type=float, default=0.1,
                        help='temperature of contrast  ')

    parser.add_argument('--l2_decay', type=float, default=1e-8,
                        help='l2 loss reg coef ')
    parser.add_argument('--report_epoch', type=bool, default=True,
                        help='report frequency ')
    parser.add_argument('--optimizer', type=str, default='adamw',
                        help='type of optimizer.')
    parser.add_argument('--padding_value', type=int, default=None,
                        help='Padding token id. If omitted, infer it from train/val/test len_seq consistency.')
    parser.add_argument('--early_stop', type=str2bool, default=False,
                        help='Enable validation-based early stopping.')
    parser.add_argument('--early_stop_patience', type=int, default=300,
                        help='Number of epochs without HR@5/10/20/50 improvement before stopping.')
    parser.add_argument('--early_stop_metric', type=str, default='HR@20',
                        choices=['HR@5', 'HR@10', 'HR@20', 'HR@50', 'NDCG@5', 'NDCG@10', 'NDCG@20', 'NDCG@50'],
                        help='Kept for logging; early stopping resets when any HR@5/10/20/50 improves.')
    parser.add_argument('--early_stop_min_delta', type=float, default=0.0,
                        help='Minimum validation improvement required to reset early-stop patience.')

    parser.add_argument('--sampler', type=str, default='heun',
                        choices=['adaptive_rk45', 'euler', 'heun', 'rk4'],
                        help='Flow ODE integrator')
    parser.add_argument('--sampler_steps', type=int, default=20,
                        help='Number of fixed steps for Euler, Heun, or RK4')
    parser.add_argument('--freq_source', type=str, default='attn',
                        choices=['seq', 'attn'],
                        help='Use raw sequence embeddings or attention-refined embeddings for FFT decomposition.')
    parser.add_argument('--time_sampler', type=str, default='beta',
                        choices=['uniform', 'beta', 'logit_normal'],
                        help='Time sampling distribution for frequency-prior flow matching.')
    parser.add_argument('--time_beta_alpha', type=float, default=2.0,
                        help='Alpha of Beta time sampler.')
    parser.add_argument('--time_beta_beta', type=float, default=5.0,
                        help='Beta of Beta time sampler; > alpha puts more mass near data/refinement times.')
    parser.add_argument('--time_logit_mean', type=float, default=-1.0,
                        help='Mean of logit-normal time sampler.')
    parser.add_argument('--time_logit_std', type=float, default=1.0,
                        help='Std of logit-normal time sampler.')
    parser.add_argument('--flow_detach_prior', type=str2bool, default=True,
                        help='Detach frequency prior in the flow path and train it through auxiliary losses.')
    parser.add_argument('--flow_prior_mse_weight', type=float, default=0.05,
                        help='Auxiliary MSE weight that pulls frequency prior endpoint toward target embedding.')
    parser.add_argument('--flow_prior_rank_weight', type=float, default=0.05,
                        help='Auxiliary ranking weight for the frequency prior endpoint.')
    parser.add_argument('--flow_prior_noise_scale', type=float, default=0.05,
                        help='Training-time Gaussian jitter added to the frequency prior endpoint.')
    parser.add_argument('--flow_eval_prior_noise_scale', type=float, default=0.0,
                        help='Validation/test Gaussian jitter added to the frequency prior endpoint.')
    parser.add_argument('--flow_k_candidates', type=int, default=4,
                        help='Number of multi-intent frequency-prior endpoints. Use 1 to recover the single-endpoint model.')
    parser.add_argument('--flow_k_scale', type=float, default=0.12,
                        help='Scale of residual-driven candidate directions around the frequency-prior base endpoint.')
    parser.add_argument('--flow_k_include_base', type=str2bool, default=True,
                        help='Keep the first candidate as the deterministic frequency-prior base endpoint.')
    parser.add_argument('--flow_k_train_strategy', type=str, default='min',
                        choices=['min', 'softmin', 'all'],
                        help='How K endpoints supervise the Flow Matching path during training.')
    parser.add_argument('--flow_k_softmin_temperature', type=float, default=0.10,
                        help='Temperature for softmin endpoint assignment when flow_k_train_strategy=softmin.')
    parser.add_argument('--flow_k_aggregate', type=str, default='max',
                        choices=['max', 'mean', 'logsumexp'],
                        help='How to aggregate K candidate logits during validation/test and prior-rank training.')
    parser.add_argument('--flow_k_div_weight', type=float, default=0.005,
                        help='Auxiliary diversity weight that discourages candidate direction collapse.')
    parser.add_argument('--loss_log_interval', type=int, default=1,
                        help='Print training loss components every N epochs. Set <=0 to disable component logging.')
    parser.add_argument('--logdir', type=str, default=None,
                        help='Optional run log directory. Defaults to ./logs/... based on run hyperparameters.')
    parser.add_argument('--save_checkpoint', type=str2bool, default=True,
                        help='Save best and final model checkpoints under logdir/checkpoints.')
    parser.add_argument('--save_best_metrics', type=str, default='HR@5,HR@10,HR@20,HR@50',
                        help='Comma-separated validation HR metrics that trigger best checkpoint saves. Set empty to save only final.')
    parser.add_argument('--save_interval', type=int, default=40,
                        help='Save periodic checkpoints every N epochs under logdir/checkpoints; <=0 disables periodic saving.')
    parser.add_argument('--tail_bins', type=str, default='0-5,5-10,10-15,15-20,20-30,30-40',
                        help='Comma-separated train-frequency percentile bins for long-tail test metrics.')
    parser.add_argument('--mask_padding', type=str2bool, default=True,
                        help='Keep padding excluded from candidate/diversity/long-tail evaluation.')

    return parser.parse_args()

args = parse_args()
LAST_TEST_DIVERSITY_METRICS = {}
LAST_TEST_EXTRA_METRICS = {}


def _score_padding_candidate(candidate, split_arrays):
    rows = 0
    pad_count = 0
    strict_matches = 0
    relaxed_matches = 0
    for seqs, len_seq in split_arrays:
        pad_mask = seqs == candidate
        effective_len = (~pad_mask).sum(axis=1)
        strict = effective_len == len_seq


        relaxed = strict | ((len_seq == 1) & (effective_len == 0))
        rows += len(len_seq)
        pad_count += int(pad_mask.sum())
        strict_matches += int(strict.sum())
        relaxed_matches += int(relaxed.sum())

    if rows == 0:
        return {
            "candidate": int(candidate),
            "pad_count": 0,
            "strict_len_match": 0.0,
            "relaxed_len_match": 0.0,
        }
    return {
        "candidate": int(candidate),
        "pad_count": pad_count,
        "strict_len_match": strict_matches / rows,
        "relaxed_len_match": relaxed_matches / rows,
    }


def infer_padding_value(data_directory, item_num):

    split_arrays = []
    train_seqs = None
    for file_name in ["train_data.df", "val_data.df", "test_data.df"]:
        path = os.path.join(data_directory, file_name)
        if not os.path.exists(path):
            continue
        df = pd.read_pickle(path)
        seqs = np.asarray(df["seq"].tolist())
        len_seq = df["len_seq"].to_numpy(dtype=np.int64)
        split_arrays.append((seqs, len_seq))
        if file_name == "train_data.df":
            train_seqs = seqs

    candidates = {0, int(item_num)}
    if train_seqs is not None and train_seqs.size:
        values, counts = np.unique(train_seqs, return_counts=True)
        order = np.argsort(counts)[::-1][:5]
        candidates.update(int(values[i]) for i in order)

    scores = [_score_padding_candidate(candidate, split_arrays) for candidate in candidates]
    scores = sorted(
        scores,
        key=lambda row: (row["relaxed_len_match"], row["strict_len_match"], row["pad_count"]),
        reverse=True,
    )
    return int(scores[0]["candidate"]), scores[:5]


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def setup_run_logging(logdir):
    os.makedirs(logdir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = os.path.join(logdir, f"run_output_{timestamp}.txt")
    log_file = open(log_path, "a", buffering=1)
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print(f"Run output is being saved to {log_path}")
    print(str(args))
    return log_file


def parse_save_best_metrics(metrics_text):
    valid_metrics = {'HR@5', 'HR@10', 'HR@20', 'HR@50'}
    metrics = []
    for metric in str(metrics_text).split(','):
        metric = metric.strip()
        if not metric:
            continue
        metric = metric.upper()
        if metric not in valid_metrics:
            raise ValueError(f"Unsupported save_best_metrics value: {metric}. Valid values: {sorted(valid_metrics)}")
        metrics.append(metric)
    return set(metrics)


def save_model_checkpoint(
    path,
    model,
    args,
    epoch,
    hr=None,
    ndcg=None,
    target_metric=None,
    metric_value=None,
    extra_metrics=None,
):
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "args": vars(args),
    }
    if hr is not None:
        payload["hr"] = [float(x) for x in hr]
    if ndcg is not None:
        payload["ndcg"] = [float(x) for x in ndcg]
    if target_metric is not None:
        payload["target_metric"] = target_metric
    if metric_value is not None:
        payload["metric_value"] = float(metric_value)
    if extra_metrics is not None:
        payload["extra_metrics"] = {
            str(key): float(value) if isinstance(value, (int, float, np.integer, np.floating)) else value
            for key, value in extra_metrics.items()
        }

    torch.save(payload, path)
    print(f"[*] Checkpoint saved to {path}")


def _valid_catalog_mask(num_items, padding_value=None):
    valid_mask = np.ones(int(num_items), dtype=bool)
    if padding_value is not None:
        padding_value = int(padding_value)
        if 0 <= padding_value < valid_mask.shape[0]:
            valid_mask[padding_value] = False
    return valid_mask


def _recommendation_count_distribution(user_lists, num_items, padding_value=None):
    counts = np.zeros(int(num_items), dtype=np.float64)
    valid_catalog = _valid_catalog_mask(num_items, padding_value)
    if not user_lists:
        return counts, valid_catalog

    rec_array = np.asarray(user_lists, dtype=np.int64)
    if rec_array.size == 0:
        return counts, valid_catalog
    flat_recs = rec_array.reshape(-1)
    in_range = (flat_recs >= 0) & (flat_recs < num_items)
    valid_recs = flat_recs[in_range]
    valid_recs = valid_recs[valid_catalog[valid_recs]]
    if valid_recs.size > 0:
        np.add.at(counts, valid_recs, 1.0)
    return counts, valid_catalog


def _gini_from_counts(counts):
    counts = np.asarray(counts, dtype=np.float64)
    if counts.size == 0 or counts.sum() <= 0:
        return 0.0
    sorted_counts = np.sort(counts)
    n = sorted_counts.shape[0]
    index = np.arange(1, n + 1, dtype=np.float64)
    gini = np.sum((2 * index - n - 1) * sorted_counts) / (n * sorted_counts.sum())
    return float(max(gini, 0.0))


def embedding_intra_list_diversity(user_lists, item_embeddings, padding_value=None):

    if not user_lists:
        return 0.0, 0.0

    num_items = item_embeddings.shape[0]
    valid_catalog = _valid_catalog_mask(num_items, padding_value)
    ild_total, ils_total, user_count = 0.0, 0.0, 0

    for recs in user_lists:
        recs = np.asarray(recs, dtype=np.int64)
        in_range = (recs >= 0) & (recs < num_items)
        valid_recs = recs[in_range]
        valid_recs = valid_recs[valid_catalog[valid_recs]]
        list_size = valid_recs.shape[0]
        if list_size < 2:
            user_count += 1
            continue

        rec_emb = item_embeddings[valid_recs]
        sum_emb = rec_emb.sum(axis=0)
        avg_cosine_sim = (float(np.dot(sum_emb, sum_emb)) - list_size) / (list_size * (list_size - 1))
        avg_cosine_sim = float(np.clip(avg_cosine_sim, -1.0, 1.0))
        ils_total += avg_cosine_sim
        ild_total += 1.0 - avg_cosine_sim
        user_count += 1

    if user_count == 0:
        return 0.0, 0.0
    return ild_total / user_count, ils_total / user_count


def inter_list_diversity(user_lists, num_items, padding_value=None):

    if not user_lists or len(user_lists) < 2:
        return 0.0

    valid_catalog = _valid_catalog_mask(num_items, padding_value)
    item_user_counts = np.zeros(int(num_items), dtype=np.float64)
    list_lengths = []

    for recs in user_lists:
        recs = np.asarray(recs, dtype=np.int64)
        in_range = (recs >= 0) & (recs < num_items)
        valid_recs = recs[in_range]
        valid_recs = valid_recs[valid_catalog[valid_recs]]
        valid_recs = np.unique(valid_recs)
        list_lengths.append(valid_recs.shape[0])
        if valid_recs.size > 0:
            item_user_counts[valid_recs] += 1.0

    list_lengths = np.asarray(list_lengths, dtype=np.float64)
    if list_lengths.shape[0] < 2 or list_lengths.max() <= 0:
        return 0.0

    shared_item_pairs = float(np.sum(item_user_counts * (item_user_counts - 1.0) / 2.0))
    sorted_lengths = np.sort(list_lengths)
    pair_index = np.arange(sorted_lengths.shape[0], dtype=np.float64)
    max_possible_overlap = float(np.sum(sorted_lengths * (sorted_lengths.shape[0] - 1 - pair_index)))
    if max_possible_overlap <= 0:
        return 0.0

    avg_overlap_ratio = shared_item_pairs / max_possible_overlap
    return float(1.0 - np.clip(avg_overlap_ratio, 0.0, 1.0))


def aggregate_diversity_metrics(user_lists, num_items, padding_value=None):
    counts, valid_catalog = _recommendation_count_distribution(user_lists, num_items, padding_value)
    valid_counts = counts[valid_catalog]
    valid_item_count = int(valid_catalog.sum())
    total_recs = float(valid_counts.sum())
    if valid_item_count == 0 or total_recs <= 0:
        return {
            "Coverage": 0.0,
            "UniqueRatio": 0.0,
            "Entropy": 0.0,
            "NormEntropy": 0.0,
            "Simpson": 0.0,
            "GiniFull": 0.0,
            "InterListDiversity": 0.0,
        }

    nonzero_counts = valid_counts[valid_counts > 0]
    probs = nonzero_counts / total_recs
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    norm_entropy = entropy / math.log(valid_item_count) if valid_item_count > 1 else 0.0
    simpson = float(1.0 - np.sum(np.square(probs)))

    return {
        "Coverage": float(nonzero_counts.shape[0] / valid_item_count),
        "UniqueRatio": float(nonzero_counts.shape[0] / total_recs),
        "Entropy": entropy,
        "NormEntropy": float(norm_entropy),
        "Simpson": simpson,
        "GiniFull": _gini_from_counts(valid_counts),
        "InterListDiversity": inter_list_diversity(user_lists, num_items, padding_value=padding_value),
    }


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(args.random_seed)


def marginal_prob_std(t, sigma=args.sigma):









    return torch.sqrt((sigma ** (2 * t) - 1.) / 2. / np.log(sigma))


def diffusion_coeff(t, sigma=args.sigma):

    return (sigma ** t).clone().detach()


class FlowMatcher():
    def __init__(self, sigma=0.5, snr=0.16, score=None):
        self.sigma = sigma
        self.snr = snr
        self.score = score

    def sample_time(self, batch_size, device, eps=args.eps_train):
        if args.time_sampler == 'beta':
            alpha = torch.full((batch_size,), float(args.time_beta_alpha), device=device)
            beta = torch.full((batch_size,), float(args.time_beta_beta), device=device)
            t = torch.distributions.Beta(alpha, beta).sample()
        elif args.time_sampler == 'logit_normal':
            noise = torch.randn(batch_size, device=device) * float(args.time_logit_std) + float(args.time_logit_mean)
            t = torch.sigmoid(noise)
        else:
            t = torch.rand(batch_size, device=device)
        return t.clamp(min=float(eps), max=1.0 - float(eps))

    def flow_matching_loss(self, denoise_model, x_start, h, eps=args.eps_train):














        t = self.sample_time(x_start.shape[0], x_start.device, eps=eps)

        x1_all = denoise_model.frequency_prior_endpoints(
            h,
            noise_scale=float(args.flow_prior_noise_scale)
        )
        batch_size, k_candidates, hidden_size = x1_all.shape

        target_expand = x_start.detach()[:, None, :]
        candidate_distance = ((x1_all - target_expand) ** 2).mean(dim=-1)
        best_k = candidate_distance.argmin(dim=1)

        if args.flow_k_train_strategy in ['all', 'softmin']:
            t_expand = t[:, None].expand(batch_size, k_candidates).reshape(-1)
            h_expand = h[:, None, :].expand(batch_size, k_candidates, h.size(-1)).reshape(
                batch_size * k_candidates,
                h.size(-1)
            )
            x_start_path = x_start[:, None, :].expand(batch_size, k_candidates, hidden_size).reshape(
                batch_size * k_candidates,
                hidden_size
            )
            x1 = x1_all.reshape(batch_size * k_candidates, hidden_size)
            flow_weights = None
            if args.flow_k_train_strategy == 'softmin':
                flow_weights = torch.softmax(
                    -candidate_distance / max(float(args.flow_k_softmin_temperature), 1e-8),
                    dim=1
                ).reshape(-1)
                if args.flow_detach_prior:
                    flow_weights = flow_weights.detach()
        else:
            gather_index = best_k[:, None, None].expand(batch_size, 1, hidden_size)
            x1 = x1_all.gather(dim=1, index=gather_index).squeeze(1)
            t_expand = t
            h_expand = h
            x_start_path = x_start
            flow_weights = None


        x1_path = x1.detach() if args.flow_detach_prior else x1





        x_t = (1.0 - t_expand[:, None]) * x_start_path + t_expand[:, None] * x1_path

        target_v = x1_path - x_start_path

        pred_v = denoise_model(x_t, h_expand, t_expand)

        flow_loss_raw = ((pred_v - target_v) ** 2).mean(dim=1)
        if flow_weights is None:
            flow_loss = flow_loss_raw.mean()
        else:
            flow_loss = (flow_loss_raw * flow_weights).view(batch_size, k_candidates).sum(dim=1).mean()

        prior_mse = candidate_distance.min(dim=1).values.mean()
        target_ids = getattr(denoise_model, "_current_target_ids", None)
        if target_ids is None:
            prior_rank = x_start.new_tensor(0.0)
        else:
            prior_logits = torch.matmul(x1_all, denoise_model.item_embeddings.weight.transpose(0, 1))
            padding_idx = getattr(denoise_model, "padding_value", getattr(denoise_model, "item_num", None))
            if padding_idx is not None and 0 <= int(padding_idx) < prior_logits.size(-1):
                prior_logits[..., padding_idx] = -1e9
            prior_logits = denoise_model.aggregate_k_logits(prior_logits)
            prior_rank = F.cross_entropy(prior_logits, target_ids)

        candidate_direction = denoise_model.last_candidate_directions
        if candidate_direction is not None and candidate_direction.dim() == 3 and candidate_direction.size(1) > 1:
            direction_norm = F.normalize(candidate_direction, p=2, dim=-1, eps=1e-8)
            sim = torch.matmul(direction_norm, direction_norm.transpose(1, 2))
            eye = torch.eye(sim.size(1), device=sim.device).unsqueeze(0)
            div_loss = ((sim * (1.0 - eye)) ** 2).sum(dim=(1, 2))
            div_loss = (div_loss / max(sim.size(1) * (sim.size(1) - 1), 1)).mean()
        else:
            div_loss = x_start.new_tensor(0.0)

        loss = (
            flow_loss
            + args.flow_prior_mse_weight * prior_mse
            + args.flow_prior_rank_weight * prior_rank
            + args.flow_k_div_weight * div_loss
        )
        loss_stats = {
            "flow_loss": flow_loss.detach(),
            "prior_mse": prior_mse.detach(),
            "prior_rank": prior_rank.detach(),
            "k_div": div_loss.detach(),
            "best_endpoint_mse": candidate_distance.min(dim=1).values.mean().detach(),
            "mean_endpoint_mse": candidate_distance.mean().detach(),
            "best_k_mean": best_k.float().mean().detach(),
            "weighted_prior_mse": (args.flow_prior_mse_weight * prior_mse).detach(),
            "weighted_prior_rank": (args.flow_prior_rank_weight * prior_rank).detach(),
            "weighted_k_div": (args.flow_k_div_weight * div_loss).detach(),
            "flow_prior_mse_weight": float(args.flow_prior_mse_weight),
            "flow_prior_rank_weight": float(args.flow_prior_rank_weight),
            "flow_prior_noise_scale": float(args.flow_prior_noise_scale),
            "flow_k_candidates": int(args.flow_k_candidates),
            "flow_k_scale": float(args.flow_k_scale),
            "flow_k_div_weight": float(args.flow_k_div_weight),
            "flow_k_train_strategy": args.flow_k_train_strategy,
            "flow_k_aggregate": args.flow_k_aggregate,
        }
        return loss, pred_v, loss_stats

    def get_obj_denoise(self, x_start, x, score):
        target = (x_start - x) / self.sigma ** 2
        obj = (score - target) ** 2
        obj *= self.sigma ** 2
        return obj

    def velocity_eval(self, denoise_model, sample, h, time_steps):
        if not torch.is_tensor(time_steps):
            time_steps = torch.full(
                (sample.shape[0],),
                float(time_steps),
                device=sample.device,
                dtype=sample.dtype,
            )
        elif time_steps.ndim == 0:
            time_steps = time_steps.expand(sample.shape[0]).to(
                device=sample.device,
                dtype=sample.dtype,
            )
        else:
            time_steps = time_steps.to(device=sample.device, dtype=sample.dtype)
        with torch.no_grad():
            out = denoise_model(sample, h, time_steps)
        self.score = out.detach()
        return out

    def score_eval_wrapper(self, denoise_model, sample, h, time_steps, shape, device):
        sample = torch.tensor(sample, device=device, dtype=torch.float32).reshape(shape)
        time_steps = torch.tensor(time_steps, device=device, dtype=torch.float32).reshape((sample.shape[0],))
        out = self.velocity_eval(denoise_model, sample, h, time_steps)
        return out.detach().cpu().numpy().reshape((-1,))

    def ode_func(self, t, x, shape, device, denoise_model, h):

        time_steps = np.ones((shape[0],)) * t
        velocity = self.score_eval_wrapper(denoise_model, x, h, time_steps, shape, device)
        self.score = velocity
        return velocity

    def fixed_step_sample(self, x, h, denoise_model, eps, method):
        steps = int(args.sampler_steps)
        if steps <= 0:
            raise ValueError(f'sampler_steps must be positive, got {steps}')
        t = 1.0
        dt = (float(eps) - 1.0) / steps
        for _ in range(steps):
            if method == 'euler':
                k1 = self.velocity_eval(denoise_model, x, h, t)
                x = x + dt * k1
            elif method == 'heun':
                k1 = self.velocity_eval(denoise_model, x, h, t)
                predictor = x + dt * k1
                k2 = self.velocity_eval(denoise_model, predictor, h, t + dt)
                x = x + 0.5 * dt * (k1 + k2)
            elif method == 'rk4':
                k1 = self.velocity_eval(denoise_model, x, h, t)
                k2 = self.velocity_eval(denoise_model, x + 0.5 * dt * k1, h, t + 0.5 * dt)
                k3 = self.velocity_eval(denoise_model, x + 0.5 * dt * k2, h, t + 0.5 * dt)
                k4 = self.velocity_eval(denoise_model, x + dt * k3, h, t + dt)
                x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            else:
                raise ValueError(f'Unsupported fixed-step sampler: {method}')
            t += dt
        return x

    def sample_from_last(self, h, denoise_model, sampler="heun", eps=0.0001, loc=None):

        batch_size = h.size(0)
        device = h.device
        if loc is not None:
            x = loc
        elif hasattr(denoise_model, "frequency_prior_endpoint"):
            x = denoise_model.frequency_prior_endpoint(
                h,
                noise_scale=float(args.flow_eval_prior_noise_scale)
            )
        elif h.size(-1) > args.hidden_size:
            t = torch.ones(batch_size).to(device=device)
            std = marginal_prob_std(t).to(device=device)
            x = torch.randn(h.size(0), h.size(1) // 3, device=device)
            x = x * std[:, None]
        else:
            t = torch.ones(batch_size).to(device=device)
            std = marginal_prob_std(t).to(device=device)
            x = torch.randn_like(h)
            x = x * std[:, None]
        shape = x.shape
        if sampler == "adaptive_rk45":





            res = integrate.solve_ivp(
                self.ode_func,
                (1., eps),
                x.detach().reshape(-1).cpu().numpy(),
                args=(shape, device, denoise_model, h),
                rtol=args.rtol,
                atol=args.atol,
                method='RK45'
            )
            if not res.success:
                raise RuntimeError(f'adaptive_rk45 failed: {res.message}')
            x = torch.tensor(res.y[:, -1], device=device).reshape(shape)
        elif sampler in {'euler', 'heun', 'rk4'}:
            x = self.fixed_step_sample(x, h, denoise_model, eps, sampler)
        else:
            raise ValueError(f'Unsupported sampler: {sampler}')
        if not torch.isfinite(x).all().item():
            raise FloatingPointError(f'{sampler} produced NaN or Inf values')
        return x.float()

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class GaussianFourierProjection(nn.Module):


    def __init__(self, embed_dim, scale=30.):
        super().__init__()
        self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)

    def forward(self, x):
        x_proj = x[:, None] * self.W[None, :] * 2 * np.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

class SMPFlow(nn.Module):
    def __init__(self, hidden_size, item_num, state_size, dropout, diffuser_type, device, marginal_prob_std,
                 num_heads=1, z=3, num_layers=3, padding_value=None):
        super(SMPFlow, self).__init__()
        self.state_size = state_size
        self.hidden_size = hidden_size
        self.item_num = int(item_num)
        self.padding_value = self.item_num if padding_value is None else int(padding_value)
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        self.diffuser_type = diffuser_type
        self.device = device
        self.item_embeddings = nn.Embedding(
            num_embeddings=item_num + 1,
            embedding_dim=hidden_size,
        )
        nn.init.normal_(self.item_embeddings.weight, 0, 1)
        self.none_embedding = nn.Embedding(
            num_embeddings=1,
            embedding_dim=self.hidden_size * 3,
        )
        nn.init.normal_(self.none_embedding.weight, 0, 1)
        self.positional_embeddings = nn.Embedding(
            num_embeddings=state_size,
            embedding_dim=hidden_size
        )


        self.emb_dropout = nn.Dropout(dropout)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.ln_3 = nn.LayerNorm(hidden_size)

        self.ln_4 = nn.LayerNorm(hidden_size, eps=1e-12)
        self.ln_5 = nn.LayerNorm(hidden_size, eps=1e-12)
        self.z = z // 2 + 1
        self.sqrt_beta = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.alpha = 0.9

        self.mh_attn = MultiHeadAttention(hidden_size, hidden_size, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size, hidden_size, dropout)
        self.s_fc = nn.Linear(hidden_size, item_num + 1)
        self.time_dim = hidden_size
        if args.InfoNCE:

            self.proj_history1 = nn.Linear(self.hidden_size, self.hidden_size)
            self.proj_history2 = nn.Linear(self.hidden_size * 3, self.hidden_size)
            self.proj_target = nn.Linear(self.hidden_size, self.hidden_size)
        self.step_mlp = nn.Sequential(
            GaussianFourierProjection(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size * 2),
            nn.GELU(),
            nn.Linear(self.hidden_size * 2, self.hidden_size)
        )
        self.h_mlp = nn.Sequential(
            nn.Linear(self.hidden_size * 3, self.hidden_size * 2),
            nn.GELU(),
            nn.Linear(self.hidden_size * 2, self.hidden_size)
        )

        self.position_embeddings = nn.Sequential(
            SinusoidalPositionEmbeddings(self.hidden_size)
        )

        if self.diffuser_type == 'mlp1':
            self.diffuser = nn.Sequential(
                nn.Linear(self.hidden_size * 3, self.hidden_size)
            )
        elif self.diffuser_type == 'mlp2':
            self.diffuser = nn.Sequential(
                nn.Linear(self.hidden_size * 3, self.hidden_size * 2),
                nn.GELU(),
                nn.Linear(self.hidden_size * 2, self.hidden_size)
            )
        self.marginal_prob_std = marginal_prob_std
        self.diff_net = nn.Sequential(
            nn.Linear(self.hidden_size, 2 * self.hidden_size),
            nn.Tanh(),
            nn.Linear(2 * self.hidden_size, self.hidden_size * 3),
        )
        self.cond_all = nn.Sequential(
            nn.Linear(self.hidden_size * 3, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size)
        )
        self.cond_short = nn.ModuleList(
            [
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.Linear(self.hidden_size, self.hidden_size)
            ]
        )
        self.cond_long = nn.ModuleList(
            [
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.Linear(self.hidden_size, self.hidden_size)
            ]
        )

        self.cond_att = nn.ModuleList(
            [
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.Linear(self.hidden_size, self.hidden_size)
            ]
        )
        self.cond_t = nn.ModuleList(
            [
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.Linear(self.hidden_size, self.hidden_size)
            ]
        )
        self.linear_s = nn.Sequential(
            nn.Linear(self.hidden_size, 3)
        )
        self.linear_l = nn.Sequential(
            nn.Linear(self.hidden_size, 3)
        )
        self.linear_a = nn.Sequential(
            nn.Linear(self.hidden_size, 3)
        )
        self.freq_residual_proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size)
        )
        intent_bottleneck = max(self.hidden_size // 2, 64)
        self.freq_intent_mlp = nn.Sequential(
            nn.Linear(self.hidden_size, intent_bottleneck),
            nn.GELU(),
            nn.Linear(intent_bottleneck, self.hidden_size * max(int(args.flow_k_candidates), 1))
        )
        self.freq_prior_gate = nn.Sequential(
            nn.Linear(self.hidden_size * 3, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, 3)
        )
        self.linears_x = nn.ModuleList(
            [
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
                nn.Linear(self.hidden_size, self.hidden_size),
            ]
        )
        self.last_candidate_directions = None

    def split_frequency_history(self, h):

        if int(h.size(1)) > self.hidden_size:
            attn_h, low_h, high_h = torch.chunk(h, 3, dim=1)
            residual_h = high_h - low_h
        else:
            attn_h = h
            low_h = h
            residual_h = torch.zeros_like(h)
        residual_h = self.freq_residual_proj(residual_h)
        return attn_h, low_h, residual_h

    def frequency_prior_endpoint(self, h, noise_scale=0.0):






        attn_h, low_h, residual_h = self.split_frequency_history(h)
        gate = torch.softmax(self.freq_prior_gate(torch.cat([attn_h, low_h, residual_h], dim=1)), dim=1)
        attn_norm = F.normalize(attn_h, p=2, dim=1) * math.sqrt(self.hidden_size)
        low_norm = F.normalize(low_h, p=2, dim=1) * math.sqrt(self.hidden_size)
        residual_norm = F.normalize(residual_h, p=2, dim=1) * math.sqrt(self.hidden_size)
        x1 = gate[:, 0:1] * attn_norm + gate[:, 1:2] * low_norm + gate[:, 2:3] * residual_norm
        if float(noise_scale) > 0:
            x1 = x1 + torch.randn_like(x1) * float(noise_scale)
        return x1

    def aggregate_k_logits(self, logits):

        if logits.dim() == 2:
            return logits
        if args.flow_k_aggregate == 'mean':
            return logits.mean(dim=1)
        if args.flow_k_aggregate == 'logsumexp':
            return torch.logsumexp(logits, dim=1)
        return logits.max(dim=1).values

    def frequency_prior_endpoints(self, h, noise_scale=0.0):






        base = self.frequency_prior_endpoint(h, noise_scale=0.0)
        k_candidates = max(int(args.flow_k_candidates), 1)
        if k_candidates == 1:
            self.last_candidate_directions = None
            x1_all = base[:, None, :]
        else:
            _, _, residual_h = self.split_frequency_history(h)
            directions = self.freq_intent_mlp(residual_h).view(
                h.size(0),
                k_candidates,
                self.hidden_size
            )
            directions = F.normalize(directions, p=2, dim=-1, eps=1e-8) * math.sqrt(self.hidden_size)
            if args.flow_k_include_base:
                directions = directions.clone()
                directions[:, 0, :] = 0.0
            self.last_candidate_directions = directions
            x1_all = base[:, None, :] + float(args.flow_k_scale) * directions

        if float(noise_scale) > 0:
            x1_all = x1_all + torch.randn_like(x1_all) * float(noise_scale)
        return x1_all

    def forward(self, x, h, step):

        t = self.step_mlp(step)















        if self.diffuser_type == 'mlp1':
            if int(h.size(1)) > self.hidden_size:
                h = self.h_mlp(h)

            res = torch.cat((x, h, t), dim=1)

            res = self.diffuser(res)
            return res

        elif self.diffuser_type == 'mlp2':
            if int(h.size(1)) > self.hidden_size:
                h = self.h_mlp(h)
            res = self.diffuser(torch.cat((x, h, t), dim=1))
            return res

    def Emb_x(self, x):

        x = self.item_embeddings(x)
        return x

    def Frequency_Layer(self, input_tensor):
        batch, seq_len, hidden = input_tensor.shape
        x = torch.fft.rfft(input_tensor, dim=1, norm='ortho')
        low_pass = x.clone()
        low_pass[:, self.z:, :] = 0
        low_pass = torch.fft.irfft(low_pass, n=seq_len, dim=1, norm='ortho')
        high_pass = input_tensor - low_pass



        long_term_h = self.dropout(low_pass)
        short_term_h = self.dropout(high_pass)

        long_term_h = self.ln_4(long_term_h + input_tensor)
        short_term_h = self.ln_5(short_term_h + input_tensor)

        return torch.cat((long_term_h, short_term_h), dim=-1)

    def MultiH(self, states, len_states, p):
        inputs_emb = self.item_embeddings(states)
        inputs_emb += self.position_embeddings(torch.flip(torch.arange(self.state_size), dims=[0]).to(self.device))
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(states, self.padding_value).float().unsqueeze(-1).to(self.device)
        seq *= mask
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)

        freq_input = ff_out if args.freq_source == 'attn' else seq
        DFUI = self.Frequency_Layer(freq_input)
        DFUI *= mask

        mh_DFUI = torch.cat((ff_out, DFUI), dim=-1)
        state_hidden = extract_axis_1(mh_DFUI, len_states - 1)
        h = state_hidden.squeeze(1)

        B, D = h.shape[0], h.shape[1]









        mask1d = (torch.sign(torch.rand(B) - p) + 1) / 2



        maske1d = mask1d.view(B, 1)


        mask = torch.cat([maske1d] * D, dim=1)
        mask = mask.to(self.device)




        h = h * mask + self.none_embedding(torch.tensor([0]).to(self.device)) * (1 - mask)
        return h

    def predict(self, states, len_states, flow_matcher):
        inputs_emb = self.item_embeddings(states)
        inputs_emb += self.position_embeddings(torch.flip(torch.arange(self.state_size), dims=[0]).to(self.device))
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(states, self.padding_value).float().unsqueeze(-1).to(self.device)
        seq *= mask
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)

        freq_input = ff_out if args.freq_source == 'attn' else seq
        DFUI = self.Frequency_Layer(freq_input)
        DFUI *= mask
        mh_DFUI = torch.cat((ff_out, DFUI), dim=-1)

        state_hidden = extract_axis_1(mh_DFUI, len_states - 1)
        h = state_hidden.squeeze(1)

        test_item_emb = self.item_embeddings.weight
        loc = self.frequency_prior_endpoints(
            h,
            noise_scale=float(args.flow_eval_prior_noise_scale)
        )
        if loc.dim() == 3 and loc.size(1) > 1:
            batch_size, k_candidates, hidden_size = loc.shape
            h_expand = h[:, None, :].expand(batch_size, k_candidates, h.size(-1)).reshape(
                batch_size * k_candidates,
                h.size(-1)
            )
            x = flow_matcher.sample_from_last(h=h_expand,
                                            denoise_model=self,
                                            sampler=args.sampler,
                                            eps=args.eps_test,
                                            loc=loc.reshape(batch_size * k_candidates, hidden_size))
            logits = torch.matmul(x, test_item_emb.transpose(0, 1)).view(batch_size, k_candidates, -1)
            if 0 <= self.padding_value < logits.size(-1):
                logits[..., self.padding_value] = -1e9
            prob = self.aggregate_k_logits(logits)
        else:
            x = flow_matcher.sample_from_last(h=h,
                                            denoise_model=self,
                                            sampler=args.sampler,
                                            eps=args.eps_test,
                                            loc=loc.squeeze(1))
            prob = torch.matmul(x, test_item_emb.transpose(0, 1))
            if 0 <= self.padding_value < prob.size(1):
                prob[:, self.padding_value] = -1e9
        return prob,test_item_emb


def evaluate(model, test_data, flow_matcher, device, writer, VAL, itr, logdirtxt=None):
    global LAST_TEST_DIVERSITY_METRICS, LAST_TEST_EXTRA_METRICS

    eval_data = pd.read_pickle(os.path.join(data_directory, test_data))
    batch_size = int(getattr(args, "eval_batch_size", 100))
    total_purchase = 0.0
    hit_purchase = [0, 0, 0, 0]
    ndcg_purchase = [0, 0, 0, 0]
    seq, len_seq, target = list(eval_data['seq'].values), list(eval_data['len_seq'].values), list(
        eval_data['next'].values)
    num_total = len(seq)
    recommendations = {k: [] for k in topk}
    all_topk_rows = []
    all_targets = []
    for start in range(0, num_total, batch_size):
        end = min(start + batch_size, num_total)
        seq_b, len_seq_b, target_b = (seq[start:end],
                                      len_seq[start:end],
                                      target[start:end])
        current_batch_size = len(seq_b)
        if current_batch_size == 0:
            continue
        states = np.array(seq_b)
        states = torch.LongTensor(states)
        states = states.to(device)

        with torch.no_grad():
            prediction,test_item_emb = model.predict(states, np.array(len_seq_b), flow_matcher)
        eval_k = min(max(topk), prediction.size(1))
        _, topK = prediction.topk(eval_k, dim=1, largest=True, sorted=True)
        topK = topK.cpu().detach().numpy()
        all_topk_rows.append(topK[:, :eval_k].astype(np.int64))
        all_targets.extend([int(x) for x in target_b])
        sorted_list2 = np.flip(topK, axis=1)

        sorted_list2 = sorted_list2

        for k in topk:
            batch_recommendations = topK[:, :min(k, topK.shape[1])].tolist()
            recommendations[k].extend(batch_recommendations)

        calculate_hit(sorted_list2, topk, target_b, hit_purchase, ndcg_purchase)
        total_purchase += current_batch_size

    hr_list = []
    ndcg_list = []

    print('{:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s} {:<10s}'.format('HR@' + str(topk[0]),
                                                                                   'NDCG@' + str(topk[0]),
                                                                                   'HR@' + str(topk[1]),
                                                                                   'NDCG@' + str(topk[1]),
                                                                                   'HR@' + str(topk[2]),
                                                                                   'NDCG@' + str(topk[2]),
                                                                                   'HR@' + str(topk[3]),
                                                                                   'NDCG@' + str(topk[3])))
    for i in range(len(topk)):
        hr_purchase = hit_purchase[i] / total_purchase
        ng_purchase = ndcg_purchase[i] / total_purchase

        hr_list.append(hr_purchase)



        if isinstance(ng_purchase, np.ndarray) and ng_purchase.ndim > 0:
            ndcg_list.append(ng_purchase[0, 0] if ng_purchase.ndim == 2 else ng_purchase[0])
        elif isinstance(ng_purchase, list) and isinstance(ng_purchase[0], list):
            ndcg_list.append(ng_purchase[0][0])
        else:
            ndcg_list.append(ng_purchase)

        if i == 1:
            hr_20 = hr_purchase

    if VAL:
        writer.add_scalar(tag='Evaluation/hr_list5', scalar_value=hr_list[0], global_step=itr)
        writer.add_scalar(tag='Evaluation/ndcg_list5', scalar_value=(ndcg_list[0]), global_step=itr)
        writer.add_scalar(tag='Evaluation/hr_list10', scalar_value=hr_list[1], global_step=itr)
        writer.add_scalar(tag='Evaluation/ndcg_list10', scalar_value=(ndcg_list[1]), global_step=itr)
        writer.add_scalar(tag='Evaluation/hr_list20', scalar_value=hr_list[2], global_step=itr)
        writer.add_scalar(tag='Evaluation/ndcg_list20', scalar_value=(ndcg_list[2]), global_step=itr)
        writer.add_scalar(tag='Evaluation/hr_list50', scalar_value=hr_list[3], global_step=itr)
        writer.add_scalar(tag='Evaluation/ndcg_list50', scalar_value=(ndcg_list[3]), global_step=itr)
    else:
        LAST_TEST_EXTRA_METRICS = {}
        metrics = {}
        raw_embeddings = test_item_emb.detach().cpu().numpy()

        norm = np.linalg.norm(raw_embeddings, axis=1, keepdims=True)
        norm[norm == 0] = 1e-10
        item_embeddings = raw_embeddings / norm

        for k in topk:
            user_lists = recommendations[k]
            if not user_lists:
                continue
            gini = gini_coefficient(user_lists, item_embeddings.shape[0])
            ild_e, ils_e = embedding_intra_list_diversity(
                user_lists,
                item_embeddings,
                padding_value=getattr(model, "padding_value", None)
            )
            aggregate_metrics = aggregate_diversity_metrics(
                user_lists,
                item_embeddings.shape[0],
                padding_value=getattr(model, "padding_value", None)
            )

            metrics[k] = {
                'ILD-E': ild_e,
                'ILS-E': ils_e,
                'Coverage': aggregate_metrics['Coverage'],
                'UniqueRatio': aggregate_metrics['UniqueRatio'],
                'Entropy': aggregate_metrics['Entropy'],
                'NormEntropy': aggregate_metrics['NormEntropy'],
                'Simpson': aggregate_metrics['Simpson'],
                'InterListDiversity': aggregate_metrics['InterListDiversity'],
                'Gini': gini,
                'GiniFull': aggregate_metrics['GiniFull'],
            }
        LAST_TEST_DIVERSITY_METRICS = copy.deepcopy(metrics)

        print("Diversity Metrics:")

        for k in topk:
            if k not in metrics:
                continue
            print(
                f"@{k}: "
                f"ILD-E={metrics[k]['ILD-E']:.4f}, "
                f"ILS-E={metrics[k]['ILS-E']:.4f}, "
                f"Coverage={metrics[k]['Coverage']:.4f}, "
                f"UniqueRatio={metrics[k]['UniqueRatio']:.4f}, "
                f"Entropy={metrics[k]['Entropy']:.4f}, "
                f"NormEntropy={metrics[k]['NormEntropy']:.4f}, "
                f"Simpson={metrics[k]['Simpson']:.4f}, "
                f"InterListDiversity={metrics[k]['InterListDiversity']:.4f}, "
                f"Gini={metrics[k]['Gini']:.4f}, "
                f"GiniFull={metrics[k]['GiniFull']:.4f}"
            )
            writer.add_scalar(tag='Test/ild_e_{}'.format(k), scalar_value=metrics[k]['ILD-E'], global_step=itr)
            writer.add_scalar(tag='Test/ils_e_{}'.format(k), scalar_value=metrics[k]['ILS-E'], global_step=itr)
            writer.add_scalar(tag='Test/coverage_{}'.format(k), scalar_value=metrics[k]['Coverage'], global_step=itr)
            writer.add_scalar(tag='Test/unique_ratio_{}'.format(k), scalar_value=metrics[k]['UniqueRatio'], global_step=itr)
            writer.add_scalar(tag='Test/entropy_{}'.format(k), scalar_value=metrics[k]['Entropy'], global_step=itr)
            writer.add_scalar(tag='Test/norm_entropy_{}'.format(k), scalar_value=metrics[k]['NormEntropy'], global_step=itr)
            writer.add_scalar(tag='Test/simpson_{}'.format(k), scalar_value=metrics[k]['Simpson'], global_step=itr)
            writer.add_scalar(tag='Test/inter_list_diversity_{}'.format(k), scalar_value=metrics[k]['InterListDiversity'], global_step=itr)
            writer.add_scalar(tag='Test/gini_{}'.format(k), scalar_value=metrics[k]['Gini'], global_step=itr)
            writer.add_scalar(tag='Test/gini_full_{}'.format(k), scalar_value=metrics[k]['GiniFull'], global_step=itr)

        context = globals().get("eval_context")
        if context is not None and all_topk_rows:
            recommendations_array = np.vstack(all_topk_rows)
            targets_array = np.asarray(all_targets, dtype=np.int64)
            unified_diversity_metrics = compute_diversity_metrics(
                recommendations=recommendations_array,
                item_embeddings=raw_embeddings,
                train_freq=context["train_freq"],
                topk=topk,
                catalog_size=context.get("catalog_size", context["item_num"]),
                tail_buckets=context["tail_buckets"],
                catalog_item_ids=context.get("catalog_item_ids"),
            )
            long_tail_metrics = compute_long_tail_metrics(
                recommendations=recommendations_array,
                targets=targets_array,
                topk=topk,
                item_to_bucket=context["item_to_bucket"],
                bucket_names=list(context["tail_buckets"].keys()),
            )
            LAST_TEST_EXTRA_METRICS = flatten_eval_metrics(
                unified_diversity_metrics,
                long_tail_metrics,
                topk,
            )

            print("Additional Diversity Metrics (train-frequency aware):")
            for k in topk:
                if k not in unified_diversity_metrics:
                    continue
                values = unified_diversity_metrics[k]
                print(
                    f"@{k}: "
                    f"ILD-E={values['ILD-E']:.6f}, "
                    f"ILD-Cos={values['ILD-Cos']:.6f}, "
                    f"Gini={values['Gini']:.6f}, "
                    f"Coverage={values['Coverage']:.6f}, "
                    f"Entropy={values['Entropy']:.6f}, "
                    f"HHI={values['HHI']:.6f}, "
                    f"AvgLogPopularity={values['AvgLogPopularity']:.6f}, "
                    f"Novelty={values['Novelty']:.6f}, "
                    f"Tail20Exposure={values['Tail20Exposure']:.6f}, "
                    f"Tail40Exposure={values['Tail40Exposure']:.6f}"
                )
                for metric_name, metric_value in values.items():
                    writer.add_scalar(
                        tag=f"Test/Diversity/{metric_name}@{k}",
                        scalar_value=float(metric_value),
                        global_step=itr,
                    )

            print_long_tail_metrics(long_tail_metrics, topk)
            for bucket_name, bucket in long_tail_metrics.items():
                writer.add_scalar(
                    tag=f"Test/LongTail/{bucket_name}/Count",
                    scalar_value=float(bucket["count"]),
                    global_step=itr,
                )
                for idx, k in enumerate(topk):
                    writer.add_scalar(
                        tag=f"Test/LongTail/{bucket_name}/HR@{k}",
                        scalar_value=float(bucket["hr"][idx]),
                        global_step=itr,
                    )
                    writer.add_scalar(
                        tag=f"Test/LongTail/{bucket_name}/NDCG@{k}",
                        scalar_value=float(bucket["ndcg"][idx]),
                        global_step=itr,
                    )
        else:
            if context is None:
                print("[!] Long-tail metrics skipped: eval_context is not initialized.")

        writer.add_scalar(tag='Test/hr_list5', scalar_value=hr_list[0], global_step=itr)
        writer.add_scalar(tag='Test/ndcg_list5', scalar_value=(ndcg_list[0]), global_step=itr)
        writer.add_scalar(tag='Test/hr_list10', scalar_value=hr_list[1], global_step=itr)
        writer.add_scalar(tag='Test/ndcg_list10', scalar_value=(ndcg_list[1]), global_step=itr)
        writer.add_scalar(tag='Test/hr_list20', scalar_value=hr_list[2], global_step=itr)
        writer.add_scalar(tag='Test/ndcg_list20', scalar_value=(ndcg_list[2]), global_step=itr)
        writer.add_scalar(tag='Test/hr_list50', scalar_value=hr_list[3], global_step=itr)
        writer.add_scalar(tag='Test/ndcg_list50', scalar_value=(ndcg_list[3]), global_step=itr)

    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(hr_list[0],
                                                                                                   (ndcg_list[0]),
                                                                                                   hr_list[1],
                                                                                                   (ndcg_list[1]),
                                                                                                   hr_list[2],
                                                                                                   (ndcg_list[2]),
                                                                                                   hr_list[3],
                                                                                                   (ndcg_list[3])))


    return hr_list, ndcg_list


def print_best_summary(*best_results):
    print("[*] Best epoch full-metric summary:")
    any_result = False
    for result in best_results:
        if result is None:
            continue
        any_result = True
        metric = result["Target_Metric"][0]
        epoch = result["Epoch"][0]
        print(
            f"    {metric} epoch {epoch}: "
            f"HR@5={result['HR@5'][0]:.6f}, NDCG@5={result['NDCG@5'][0]:.6f}, "
            f"HR@10={result['HR@10'][0]:.6f}, NDCG@10={result['NDCG@10'][0]:.6f}, "
            f"HR@20={result['HR@20'][0]:.6f}, NDCG@20={result['NDCG@20'][0]:.6f}, "
            f"HR@50={result['HR@50'][0]:.6f}, NDCG@50={result['NDCG@50'][0]:.6f}"
        )
    if not any_result:
        print("    No test best result has been recorded yet.")


if __name__ == '__main__':


    if args.logdir:
        logdir = os.path.expanduser(args.logdir)
    else:
        logdir = "./logs/Model_{}_data_{}_batch_size_{}_lr_{}_sigma_{}_sampler_{}_rtol_{}_atol_{}_diffuser_type_{}_num_head_{}_InfoNCE_{}_alpha_{}_temperature_{}_c_{}_{}".format(
            args.model, args.data, args.batch_size, args.lr, args.sigma, args.sampler,
            args.rtol, args.atol, args.diffuser_type, args.num_head, args.InfoNCE, args.alpha, args.temperature, args.z,
            datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    logdir_pth = os.path.join(logdir, "checkpoints")
    saved_best_metrics = parse_save_best_metrics(args.save_best_metrics)

    os.makedirs(logdir, exist_ok=True)
    os.makedirs(logdir_pth, exist_ok=True)
    run_log_file = setup_run_logging(logdir)
    if args.save_checkpoint:
        print(f"[*] Model checkpoints will be saved under {logdir_pth}")
        if saved_best_metrics:
            print(f"[*] Best checkpoint trigger metrics: {', '.join(sorted(saved_best_metrics))}")
        else:
            print("[*] Best checkpoint saving is disabled; final checkpoint will still be saved.")
    else:
        print("[*] Checkpoint saving is disabled.")
    writer = SummaryWriter(log_dir=logdir, flush_secs=5)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)

    data_directory = './data/' + args.data
    data_statis = pd.read_pickle(
        os.path.join(data_directory, 'data_statis.df'))
    seq_size = data_statis['seq_size'][0]
    item_num = data_statis['item_num'][0]
    topk = [5, 10, 20, 50]
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if args.padding_value is None:
        args.padding_value, padding_scores = infer_padding_value(data_directory, item_num)
        print(f"[*] Inferred padding_value={args.padding_value} from len_seq consistency. Top candidates: {padding_scores}")
    else:
        args.padding_value = int(args.padding_value)
        print(f"[*] Using explicit padding_value={args.padding_value}")
    if args.padding_value != int(item_num):
        print(f"[*] padding_value ({args.padding_value}) differs from item_num ({int(item_num)}); masking real padding id.")

    model = SMPFlow(hidden_size=args.hidden_size,
                   item_num=item_num,
                   state_size=seq_size,
                   dropout=args.dropout_rate,
                   diffuser_type=args.diffuser_type,
                   device=device,
                   marginal_prob_std=marginal_prob_std,
                   num_heads=args.num_head,
                   z=args.z,
                   num_layers=args.num_layers,
                   padding_value=args.padding_value)

    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total number of parameters: {total_params}')

    flow_matcher = FlowMatcher(sigma=args.sigma,
                           snr=0.16)

    if args.optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=args.l2_decay)
    elif args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=args.l2_decay)
    elif args.optimizer == 'adagrad':
        optimizer = torch.optim.Adagrad(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=args.l2_decay)
    elif args.optimizer == 'rmsprop':
        optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=args.l2_decay)

    model.to(device)
    train_data = pd.read_pickle(os.path.join(data_directory, 'train_data.df'))
    eval_context = build_eval_context(
        train_data=train_data,
        item_num=item_num,
        topk=topk,
        padding_item_id=args.padding_value,
        tail_bin_spec=args.tail_bins,
        mask_padding=args.mask_padding,
    )
    print(f"[*] Long-tail bins: {', '.join(eval_context['tail_buckets'].keys())}")
    print(
        f"[*] Evaluation catalog_size={eval_context['catalog_size']}, "
        f"padding_item_id={eval_context['padding_item_id']}, "
        f"train_interactions={eval_context['total_freq']}"
    )

    num_rows = train_data.shape[0]
    num_batches = int(num_rows / args.batch_size)

    best_val_hr_5, best_val_hr_10, best_val_hr_20, best_val_hr_50 = 0.0, 0.0, 0.0, 0.0
    best_results_5, best_results_10, best_results_20, best_results_50 = None, None, None, None
    best_epoch_5, best_epoch_10, best_epoch_20, best_epoch_50 = -1, -1, -1, -1
    early_stop_best, early_stop_rounds = -float('inf'), 0
    early_stop_bests = {k: -float('inf') for k in ['HR@5', 'HR@10', 'HR@20', 'HR@50']}
    should_stop = False
    last_epoch = -1

    for i in range(args.epoch):
        last_epoch = i
        model.train()
        start_time = Time.time()
        for j in range(num_batches):
            batch = train_data.sample(n=args.batch_size).to_dict()
            seq = list(batch['seq'].values())
            len_seq = list(batch['len_seq'].values())
            target = list(batch['next'].values())
            optimizer.zero_grad()
            seq = torch.tensor(seq).long()
            len_seq = torch.tensor(len_seq).long()
            target = torch.tensor(target).long()

            seq = seq.to(device)
            target = target.to(device)
            len_seq = len_seq.to(device)
            x_start = model.Emb_x(target)
            h = model.MultiH(seq, len_seq, args.p)
            model._current_target_ids = target
            model_loss, _, loss_stats = flow_matcher.flow_matching_loss(model, x_start, h)
            contrast_loss = x_start.new_tensor(0.0)
            if args.InfoNCE:
                if int(h.size(0)) > args.hidden_size:
                    h_proj = F.normalize(model.proj_history2(h), dim=-1)
                else:
                    h_proj = F.normalize(model.proj_history1(h), dim=-1)
                t_proj = F.normalize(model.proj_target(x_start), dim=-1)
                sim_matrix = torch.mm(h_proj, t_proj.T)
                labels = torch.arange(args.batch_size, device=device)

                temperature = args.temperature
                contrast_loss = F.cross_entropy(
                    sim_matrix / temperature,
                    labels)

                total_loss = args.alpha * model_loss + (1 - args.alpha) * contrast_loss
            else:
                total_loss = model_loss
            total_loss.backward()
            optimizer.step()

        if args.save_checkpoint and args.save_interval > 0 and (i + 1) % args.save_interval == 0:
            model_save_path = os.path.join(logdir_pth, f"epoch_{i}.pth")
            save_model_checkpoint(model_save_path, model, args, i)


        if args.report_epoch:
            model.eval()
            if i % 1 == 0:
                print("Epoch {:03d}; ".format(i) + 'Train loss: {:.4f}; '.format(
                    total_loss) + "Time cost: " + Time.strftime(
                    "%H: %M: %S", Time.gmtime(Time.time() - start_time)))
                if int(args.loss_log_interval) > 0 and (i + 1) % int(args.loss_log_interval) == 0:
                    model_outer_weight = args.alpha if args.InfoNCE else 1.0
                    weighted_flow = model_outer_weight * loss_stats['flow_loss']
                    weighted_prior_mse = model_outer_weight * loss_stats['weighted_prior_mse']
                    weighted_prior_rank = model_outer_weight * loss_stats['weighted_prior_rank']
                    weighted_k_div = model_outer_weight * loss_stats['weighted_k_div']
                    weighted_contrast = (1 - args.alpha) * contrast_loss
                    print(
                        "[Loss Components] "
                        f"flow={loss_stats['flow_loss'].item():.6f} "
                        f"(outer_w={model_outer_weight:.6g}, weighted={weighted_flow.item():.6f}); "
                        f"contrast={contrast_loss.item():.6f} "
                        f"(w={(1 - args.alpha):.6g}, "
                        f"weighted={weighted_contrast.item():.6f}, enabled={args.InfoNCE}); "
                        f"prior_mse={loss_stats['prior_mse'].item():.6f} "
                        f"(local_w={loss_stats['flow_prior_mse_weight']:.6g}, "
                        f"outer_w={model_outer_weight:.6g}, weighted={weighted_prior_mse.item():.6f}); "
                        f"prior_rank={loss_stats['prior_rank'].item():.6f} "
                        f"(local_w={loss_stats['flow_prior_rank_weight']:.6g}, "
                        f"outer_w={model_outer_weight:.6g}, weighted={weighted_prior_rank.item():.6f}); "
                        f"k_div={loss_stats['k_div'].item():.6f} "
                        f"(local_w={loss_stats['flow_k_div_weight']:.6g}, "
                        f"outer_w={model_outer_weight:.6g}, weighted={weighted_k_div.item():.6f}); "
                        f"best_endpoint_mse={loss_stats['best_endpoint_mse'].item():.6f}; "
                        f"mean_endpoint_mse={loss_stats['mean_endpoint_mse'].item():.6f}; "
                        f"best_k_mean={loss_stats['best_k_mean'].item():.3f}; "
                        f"prior_noise_scale={loss_stats['flow_prior_noise_scale']:.6g}; "
                        f"k={loss_stats['flow_k_candidates']}; "
                        f"k_scale={loss_stats['flow_k_scale']:.6g}; "
                        f"k_strategy={loss_stats['flow_k_train_strategy']}; "
                        f"k_aggregate={loss_stats['flow_k_aggregate']}"
                    )
                    writer.add_scalar(tag='TrainLoss/total', scalar_value=total_loss.item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/flow', scalar_value=loss_stats['flow_loss'].item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/contrast', scalar_value=contrast_loss.item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/prior_mse', scalar_value=loss_stats['prior_mse'].item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/prior_rank', scalar_value=loss_stats['prior_rank'].item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/k_div', scalar_value=loss_stats['k_div'].item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/best_endpoint_mse', scalar_value=loss_stats['best_endpoint_mse'].item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/mean_endpoint_mse', scalar_value=loss_stats['mean_endpoint_mse'].item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/best_k_mean', scalar_value=loss_stats['best_k_mean'].item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/weighted_flow', scalar_value=weighted_flow.item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/weighted_contrast', scalar_value=weighted_contrast.item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/weighted_prior_mse', scalar_value=weighted_prior_mse.item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/weighted_prior_rank', scalar_value=weighted_prior_rank.item(), global_step=i)
                    writer.add_scalar(tag='TrainLoss/weighted_k_div', scalar_value=weighted_k_div.item(), global_step=i)
            if (i + 1) % 10 == 0:
                print('-------------------------- VAL PHRASE --------------------------')
                VAL = True
                val_hr, val_ndcg = evaluate(model, 'val_data.df', flow_matcher, device, writer, VAL, i)
                print('-------------------------- TEST PHRASE -------------------------')
                VAL = False
                eval_start = Time.time()
                print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Test evaluation started at epoch {i}")
                test_hr, test_ndcg = evaluate(model, 'test_data.df', flow_matcher, device, writer, VAL, i)
                print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Test evaluation finished at epoch {i}")
                print("Evalution cost: " + Time.strftime("%H: %M: %S", Time.gmtime(Time.time() - eval_start)))
                print('----------------------------------------------------------------')


                import datetime
                current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                def create_result_dict(epoch, selection_metric, selection_value):
                    result = {
                        "Time": [current_time],
                        "Target_Metric": [f"Validation_{selection_metric}"],
                        "Selection_Split": ["validation"],
                        "Selection_Metric": [selection_metric],
                        "Selection_Value": [selection_value],
                        "Epoch": [epoch],
                        "Dataset": [args.data],
                        "Val_HR@5": [val_hr[0]], "Val_NDCG@5": [val_ndcg[0]],
                        "Val_HR@10": [val_hr[1]], "Val_NDCG@10": [val_ndcg[1]],
                        "Val_HR@20": [val_hr[2]], "Val_NDCG@20": [val_ndcg[2]],
                        "Val_HR@50": [val_hr[3]], "Val_NDCG@50": [val_ndcg[3]],
                        "HR@5": [test_hr[0]], "NDCG@5": [test_ndcg[0]],
                        "HR@10": [test_hr[1]], "NDCG@10": [test_ndcg[1]],
                        "HR@20": [test_hr[2]], "NDCG@20": [test_ndcg[2]],
                        "HR@50": [test_hr[3]], "NDCG@50": [test_ndcg[3]],
                        "hidden_size": [args.hidden_size],
                        "lr": [args.lr],
                        "batch_size": [args.batch_size],
                        "random_seed": [args.random_seed],
                        "sigma": [args.sigma],
                        "diffuser_type": [args.diffuser_type],
                        "num_head": [args.num_head],
                        "z": [args.z],
                        "early_stop": [args.early_stop],
                        "early_stop_patience": [args.early_stop_patience],
                        "early_stop_metric": [args.early_stop_metric],
                        "early_stop_min_delta": [args.early_stop_min_delta],
                        "freq_source": [args.freq_source],
                        "time_sampler": [args.time_sampler],
                        "time_beta_alpha": [args.time_beta_alpha],
                        "time_beta_beta": [args.time_beta_beta],
                        "time_logit_mean": [args.time_logit_mean],
                        "time_logit_std": [args.time_logit_std],
                        "flow_detach_prior": [args.flow_detach_prior],
                        "flow_prior_mse_weight": [args.flow_prior_mse_weight],
                        "flow_prior_rank_weight": [args.flow_prior_rank_weight],
                        "flow_prior_noise_scale": [args.flow_prior_noise_scale],
                        "flow_eval_prior_noise_scale": [args.flow_eval_prior_noise_scale],
                        "flow_k_candidates": [args.flow_k_candidates],
                        "flow_k_scale": [args.flow_k_scale],
                        "flow_k_include_base": [args.flow_k_include_base],
                        "flow_k_train_strategy": [args.flow_k_train_strategy],
                        "flow_k_softmin_temperature": [args.flow_k_softmin_temperature],
                        "flow_k_aggregate": [args.flow_k_aggregate],
                        "flow_k_div_weight": [args.flow_k_div_weight],
                        "optimizer": [args.optimizer],
                        "args": [str(args)]
                    }
                    for cutoff in topk:
                        cutoff_metrics = LAST_TEST_DIVERSITY_METRICS.get(cutoff, {})
                        for metric_name in [
                            'ILD-E', 'ILS-E', 'Coverage', 'UniqueRatio',
                            'Entropy', 'NormEntropy', 'Simpson',
                            'InterListDiversity', 'Gini', 'GiniFull'
                        ]:
                            result[f"{metric_name}@{cutoff}"] = [cutoff_metrics.get(metric_name, np.nan)]
                    for metric_name, metric_value in LAST_TEST_EXTRA_METRICS.items():
                        result[metric_name] = [metric_value]
                    return result

                min_delta = float(args.early_stop_min_delta)

                if val_hr[0] > best_val_hr_5 + min_delta:
                    best_val_hr_5 = float(val_hr[0])
                    best_epoch_5 = i
                    best_results_5 = create_result_dict(best_epoch_5, "HR@5", best_val_hr_5)
                    print(f"[*] New best validation HR@5: {best_val_hr_5:.6f} at epoch {best_epoch_5}")
                    if args.save_checkpoint and 'HR@5' in saved_best_metrics:
                        best_model_path = os.path.join(logdir_pth, f"best_val_hr5_epoch{i}.pth")
                        save_model_checkpoint(
                            best_model_path, model, args, i,
                            hr=val_hr, ndcg=val_ndcg,
                            target_metric='Validation_HR@5', metric_value=best_val_hr_5,
                        )

                if val_hr[1] > best_val_hr_10 + min_delta:
                    best_val_hr_10 = float(val_hr[1])
                    best_epoch_10 = i
                    best_results_10 = create_result_dict(best_epoch_10, "HR@10", best_val_hr_10)
                    print(f"[*] New best validation HR@10: {best_val_hr_10:.6f} at epoch {best_epoch_10}")
                    if args.save_checkpoint and 'HR@10' in saved_best_metrics:
                        best_model_path = os.path.join(logdir_pth, f"best_val_hr10_epoch{i}.pth")
                        save_model_checkpoint(
                            best_model_path, model, args, i,
                            hr=val_hr, ndcg=val_ndcg,
                            target_metric='Validation_HR@10', metric_value=best_val_hr_10,
                        )

                if val_hr[2] > best_val_hr_20 + min_delta:
                    best_val_hr_20 = float(val_hr[2])
                    best_epoch_20 = i
                    best_results_20 = create_result_dict(best_epoch_20, "HR@20", best_val_hr_20)
                    print(f"[*] New best validation HR@20: {best_val_hr_20:.6f} at epoch {best_epoch_20}")
                    if args.save_checkpoint and 'HR@20' in saved_best_metrics:
                        best_model_path = os.path.join(logdir_pth, f"best_val_hr20_epoch{i}.pth")
                        save_model_checkpoint(
                            best_model_path, model, args, i,
                            hr=val_hr, ndcg=val_ndcg,
                            target_metric='Validation_HR@20', metric_value=best_val_hr_20,
                        )

                if val_hr[3] > best_val_hr_50 + min_delta:
                    best_val_hr_50 = float(val_hr[3])
                    best_epoch_50 = i
                    best_results_50 = create_result_dict(best_epoch_50, "HR@50", best_val_hr_50)
                    print(f"[*] New best validation HR@50: {best_val_hr_50:.6f} at epoch {best_epoch_50}")
                    if args.save_checkpoint and 'HR@50' in saved_best_metrics:
                        best_model_path = os.path.join(logdir_pth, f"best_val_hr50_epoch{i}.pth")
                        save_model_checkpoint(
                            best_model_path, model, args, i,
                            hr=val_hr, ndcg=val_ndcg,
                            target_metric='Validation_HR@50', metric_value=best_val_hr_50,
                        )

                if args.early_stop:
                    metric_values = {
                        'HR@5': val_hr[0], 'HR@10': val_hr[1], 'HR@20': val_hr[2], 'HR@50': val_hr[3],
                        'NDCG@5': val_ndcg[0], 'NDCG@10': val_ndcg[1], 'NDCG@20': val_ndcg[2], 'NDCG@50': val_ndcg[3],
                    }

                    improved = False
                    improved_metrics = []
                    for m in ['HR@5', 'HR@10', 'HR@20', 'HR@50']:
                        if float(metric_values[m]) > early_stop_bests[m] + min_delta:
                            early_stop_bests[m] = float(metric_values[m])
                            improved = True
                            improved_metrics.append(m)

                    if improved:
                        early_stop_rounds = 0
                        print(f"[*] EarlyStop metrics improved: {', '.join([f'{m}={metric_values[m]:.6f}' for m in improved_metrics])}")
                    else:
                        early_stop_rounds += 10
                        best_str = ', '.join([f"{m.split('@')[1]}:{early_stop_bests[m]:.4f}" for m in ['HR@5', 'HR@10', 'HR@20', 'HR@50']])
                        print(f"[*] EarlyStop no improvement: {early_stop_rounds}/{args.early_stop_patience} "
                              f"best_HRs=[{best_str}]")
                    if early_stop_rounds >= args.early_stop_patience:
                        print(f"[*] Early stopping at epoch {i}.")
                        should_stop = True

            if (i + 1) % 10 == 0:
                print_best_summary(best_results_5, best_results_10, best_results_20, best_results_50)

            if should_stop:
                break

    if args.save_checkpoint:
        final_model_path = os.path.join(logdir_pth, "final_model.pth")
        save_model_checkpoint(final_model_path, model, args, last_epoch)


    all_best_results = []
    if best_results_5 is not None: all_best_results.append(best_results_5)
    if best_results_10 is not None: all_best_results.append(best_results_10)
    if best_results_20 is not None: all_best_results.append(best_results_20)
    if best_results_50 is not None: all_best_results.append(best_results_50)

    if all_best_results:
        import datetime
        date_str = datetime.datetime.now().strftime("%Y-%m")
        csv_name = f"results-{args.model}-data-{args.data}-{date_str}.csv"
        csv_path = os.path.join("./", csv_name)

        df = pd.concat([pd.DataFrame(res) for res in all_best_results], ignore_index=True)
        if os.path.exists(csv_path):
            try:
                existing_columns = list(pd.read_csv(csv_path, nrows=0).columns)
            except Exception:
                existing_columns = []
            if existing_columns and existing_columns != list(df.columns):
                csv_name = f"results-{args.model}-data-{args.data}-{date_str}-extended.csv"
                csv_path = os.path.join("./", csv_name)
                print(f"[*] Existing result schema differs; writing extended metrics to {csv_name}")

        if not os.path.exists(csv_path):
            df.to_csv(csv_path, index=False)
        else:
            df.to_csv(csv_path, mode='a', header=False, index=False)


        with open(csv_path, 'a') as f:
            f.write('\n')

        print(f"[*] Training finished. Best results saved to {csv_name}")
        print_best_summary(best_results_5, best_results_10, best_results_20, best_results_50)
    run_log_file.flush()
