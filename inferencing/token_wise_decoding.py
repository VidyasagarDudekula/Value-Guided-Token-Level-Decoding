from __future__ import annotations
import torch
from typing import Tuple, List
import argparse
import os
import math
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoConfig
from trl import AutoModelForCausalLMWithValueHead
from datasets import load_dataset
import json
from typing import Any, Dict

file_path = "test_results.txt"
with open(file_path, "w") as file:
    file.write("")

@torch.no_grad()
def print_log_to_txt(log_message: str):
    with open(file_path, "a") as file:
        file.write(log_message + "\n")

import torch
from typing import Optional

# -------- Output parsing (TRL value head or HF reward/class head) --------
def _get_tensor_attr(out, name: str) -> Optional[torch.Tensor]:
    if isinstance(out, dict):
        val = out.get(name, None)
    else:
        val = getattr(out, name, None)
    return val if isinstance(val, torch.Tensor) else None

def _extract_values(forward_out) -> torch.Tensor:
    # TRL value head
    for key in ("value", "values"):
        t = _get_tensor_attr(forward_out, key)
        if t is not None:
            return t.squeeze(-1) if (t.dim() >= 2 and t.size(-1) == 1) else t
    # HF reward / seq-class head
    for key in ("logits", "score", "scores"):
        t = _get_tensor_attr(forward_out, key)
        if t is not None:
            if t.dim() == 2 and t.size(1) == 1:
                return t.view(t.size(0))     # [B,1] -> [B]
            elif t.dim() == 2:
                return t[:, 0]               # [B,C] -> first column
            return t                         # [B]
    raise RuntimeError("No value tensor found (value/values/logits/score/scores).")

def _last_step(v: torch.Tensor) -> torch.Tensor:
    return v if v.dim() == 1 else v[:, -1]  # -> [B]

# -------- HF cache compatibility (new API) --------
try:
    from transformers.cache_utils import Cache, DynamicCache
except Exception:
    Cache = None
    DynamicCache = None

def _ensure_cache_obj(past):
    if past is None:
        return None
    if Cache is not None and isinstance(past, Cache):
        return past
    if DynamicCache is not None and isinstance(past, (tuple, list)):
        try:
            return DynamicCache.from_legacy_cache(past)
        except Exception:
            return None
    return None

# -------- Optimized Cache Expansion Helper --------
def _expand_cache_to_batch(past, batch_size: int):
    """
    Expands the KV cache (B=1) to (B=batch_size) using views to save memory
    before the forward pass. Handles both Tuple and DynamicCache/Cache.
    """
    # If DynamicCache or similar object with key_cache/value_cache lists
    if hasattr(past, "key_cache") and hasattr(past, "value_cache"):
        # We fallback to a tuple of tensors for the expanded batch.
        # Most HF models accept tuple inputs for `past_key_values` perfectly fine.
        expanded_layers = []
        for k, v in zip(past.key_cache, past.value_cache):
            # k shape: [1, num_heads, seq_len, head_dim] -> expand dim 0
            k_exp = k.expand(batch_size, *k.shape[1:])
            v_exp = v.expand(batch_size, *v.shape[1:])
            expanded_layers.append((k_exp, v_exp))
        return tuple(expanded_layers)

    # If standard tuple/list of (k, v) tensors
    if isinstance(past, (tuple, list)):
        expanded_layers = []
        for layer_kv in past:
            k, v = layer_kv
            k_exp = k.expand(batch_size, *k.shape[1:])
            v_exp = v.expand(batch_size, *v.shape[1:])
            expanded_layers.append((k_exp, v_exp))
        return tuple(expanded_layers)

    return past

# -------- Normalizers for per-step candidate scores --------
def _normalize(vals: torch.Tensor, mode: str = "z") -> torch.Tensor:
    if mode == "none":
        return vals
    if mode == "z":
        mu = vals.mean()
        sd = vals.std()
        return (vals - mu) / (sd + 1e-6)
    if mode == "minmax":
        lo, hi = vals.min(), vals.max()
        if (hi - lo) > 1e-6:
            return (vals - lo) / (hi - lo)
        return torch.zeros_like(vals)
    if mode == "rank":
        # map ranks to [-0.5, 0.5]
        ranks = torch.argsort(torch.argsort(vals))
        r = ranks.float() / max(vals.numel() - 1, 1)
        return r - 0.5
    raise ValueError("normalize must be one of: 'z','minmax','rank','none'")

# -------- MAIN: critic signal per candidate (batched KV-cache path) --------
@torch.no_grad()  # or @torch.inference_mode() for slightly better perf
def critic_signal_for_candidates(
    critic,
    prefix_ids: torch.Tensor,       # [1, T]
    cand_token_ids: torch.Tensor,   # [K]
    device: torch.device,
    *,
    prefer_kv_cache: bool = True,
    normalize: str = "z",           # 'z'|'rank'|'minmax'|'none'
    debug: bool = False,
) -> torch.Tensor:
    device = torch.device(device) if not isinstance(device, torch.device) else device
    prefix_ids = prefix_ids.to(device)
    cand_token_ids = cand_token_ids.to(device)

    K = cand_token_ids.numel()
    if K == 0:
        return torch.empty(0, device=device)

    # Prefill once to get KV cache
    attn_pref = torch.ones_like(prefix_ids, dtype=torch.long, device=device)
    out_pref = critic(
        input_ids=prefix_ids,
        attention_mask=attn_pref,
        return_dict=True,
        use_cache=True,
    )
    past = getattr(out_pref, "past_key_values", None)

    # Try to use new HF Cache API
    cache = _ensure_cache_obj(past) if prefer_kv_cache else None

    # Fast batched path using KV cache
    if cache is not None:
        try:
            past_len = cache.get_seq_length()  # length of cached prefix
        except Exception:
            cache = None

        if cache is not None:
            if debug:
                print("[critic] Using batched KV-cache fast path.")
            # 1) tile the cache to match batch size K  (HF Cache API)
            if hasattr(cache, "batch_repeat_interleave"):
                cache.batch_repeat_interleave(K)  # now cache is [K, ...]
            else:
                # Legacy fallback: try to expand manually if possible
                try:
                    legacy = cache.to_legacy_cache()
                    legacy = tuple(
                        (k.repeat_interleave(K, dim=0), v.repeat_interleave(K, dim=0))
                        for (k, v) in legacy
                    )
                    cache = DynamicCache.from_legacy_cache(legacy)
                except Exception:
                    cache = None

    if cache is not None:
        # 2) one batched forward for K single-token continuations
        in_tok = cand_token_ids.view(K, 1).to(dtype=prefix_ids.dtype)
        attn_mask_full = torch.ones(K, past_len + 1, dtype=torch.long, device=device)
        cache_pos = torch.arange(past_len, past_len + 1, device=device, dtype=torch.long)  # shape [1]

        out = critic(
            input_ids=in_tok,
            past_key_values=cache,
            cache_position=cache_pos,   # broadcast across batch
            attention_mask=attn_mask_full,
            return_dict=True,
            use_cache=False,            # we don't need to extend cache
        )
        vals = _last_step(_extract_values(out)).float()  # [K]
    else:
        # Batched fallback (your original code, kept as-is)
        prefix_rep = prefix_ids.repeat(K, 1)                              # [K, T]
        seqs = torch.cat([prefix_rep, cand_token_ids.view(K, 1)], dim=1)  # [K, T+1]
        attn = torch.ones_like(seqs, dtype=torch.long, device=device)
        out = critic(input_ids=seqs, attention_mask=attn, return_dict=True)
        vals = _last_step(_extract_values(out)).float()                   # [K]

    return _normalize(vals, mode=normalize)

def shortlist_from_logits(
    logits: torch.Tensor,
    top_k: int = 32,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    log_probs = F.log_softmax(logits, dim=-1)

    probs = log_probs.exp()
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)

    if top_p < 1.0:
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        nucleus_mask = cumsum <= top_p
        if not torch.any(nucleus_mask):
            nucleus_mask[0] = True
        kept_idx_sorted = sorted_idx[nucleus_mask]
    else:
        kept_idx_sorted = sorted_idx

    if top_k is not None and top_k > 0:
        kept_idx_sorted = kept_idx_sorted[:top_k]

    if eos_token_id is not None:
        if (kept_idx_sorted != eos_token_id).all():
            kept_idx_sorted = torch.cat([kept_idx_sorted, torch.tensor([eos_token_id], device=kept_idx_sorted.device)])

    kept_logp = log_probs.index_select(dim=-1, index=kept_idx_sorted)
    print_log_to_txt("probs:- " + str(kept_logp[:30]))
    print_log_to_txt("ids:- " + str(kept_idx_sorted[:30]))

    return kept_idx_sorted, kept_logp



import math

def lm_is_confident(
    logits: torch.Tensor,              # shape [V]
    *,
    method: str = "logit_margin",      # options: logit_margin, prob_ratio, pmax, entropy_norm, hhi, neff, top_p_size, zscore
    tau: float = 2.0,                  # for margins / zscores
    p_thresh: float = 0.55,            # for pmax
    h_norm_thresh: float = 0.085,        # for normalized entropy
    hhi_thresh: float = 0.5,           # for HHI (sum p^2)
    neff_thresh: float = 2.0,          # for effective support (1/sum p^2)
    top_p_q: float = 0.9,              # for top-p set size
    top_p_m_max: int = 2,              # max size allowed at that q
    ratio_r: float = 10.0,             # for prob_ratio: require p1/p2 >= ratio_r
    use_logspace_fast: bool = True,    # use log-sum-exp tricks for pmax/hhi/neff
) -> bool:
    # Guard against non-finite values (safer under bf16/fp16)
    if not torch.isfinite(logits).all():
        return False

    # For numeric stability in exp/softmax paths, use fp32
    x = logits.float() if logits.dtype != torch.float32 else logits

    # 1) FAST: logit margin (equiv. to log-prob margin at T=1)
    if method == "logit_margin":
        top2 = torch.topk(x, k=2).values
        return (top2[0] - top2[1] > tau).item()

    # 2) FAST: prob ratio via logit gap (p1/p2 > r <=> gap > log r)
    if method == "prob_ratio":
        gap = torch.topk(x, k=2).values
        return (gap[0] - gap[1] > math.log(ratio_r)).item()

    # 3) p_max threshold
    if method == "pmax":
        if use_logspace_fast:
            logZ = torch.logsumexp(x, dim=-1)
            top1 = x.max()
            # p_max = exp(top1 - logZ) > p_thresh  <=>  top1 - logZ > log(p_thresh)
            return (top1 - logZ > math.log(p_thresh)).item()
        else:
            p = torch.softmax(x, dim=-1)
            return (p.max() > p_thresh).item()

    # 4) Normalized entropy: H / log(V)
    if method == "entropy_norm":
        p = torch.softmax(x, dim=-1)
        H = -(p * (p.clamp_min(1e-12)).log()).sum()
        print("Actual Entropy:- ", H)
        H_norm = H / math.log(float(p.numel()))
        return (H_norm < h_norm_thresh).item()

    # 5) HHI (sum p^2) — concentration; higher -> sharper
    if method == "hhi":
        if use_logspace_fast:
            logZ  = torch.logsumexp(x, dim=-1)
            logZ2 = torch.logsumexp(x * 2, dim=-1)
            # HHI = exp(logZ2 - 2*logZ)
            log_hhi = logZ2 - 2 * logZ
            return (log_hhi > math.log(hhi_thresh)).item()
        else:
            p = torch.softmax(x, dim=-1)
            return ((p * p).sum() > hhi_thresh).item()

    # 6) Effective support N_eff = 1/sum p^2  (a.k.a. "concentration size")
    if method == "neff":
        if use_logspace_fast:
            logZ  = torch.logsumexp(x, dim=-1)
            logZ2 = torch.logsumexp(x * 2, dim=-1)
            # neff = exp(2*logZ - logZ2)
            log_neff = 2 * logZ - logZ2
            return (log_neff < math.log(neff_thresh)).item()
        else:
            p = torch.softmax(x, dim=-1)
            neff = 1.0 / (p * p).sum()
            return (neff < neff_thresh).item()

    # 7) Top-p set size: how many tokens to reach mass q?
    if method == "top_p_size":
        # NOTE: O(V log V) due to sort; consider only if V is modest
        p = torch.softmax(x, dim=-1)
        ps, _ = torch.sort(p, descending=True)
        cum = torch.cumsum(ps, dim=0)
        m = int((cum < top_p_q).sum().item() + 1)  # smallest m with cum>=q
        return (m <= top_p_m_max).item()

    # 8) Z-score of top logit vs rest (scale-free, no exp)
    if method == "zscore":
        top = x.max()
        mean = x.mean()
        # correction=0 -> unbiased=False (stable and a bit faster)
        std = x.std(correction=0).clamp_min(1e-6)
        z = (top - mean) / std
        return (z > tau).item()

    raise ValueError(f"Unknown method: {method}")



def pick_next_token_margin(
    cand_ids: torch.Tensor,
    combined: torch.Tensor,
    *,
    base_logp: torch.Tensor,          # <-- NEW: pass base_logp to gate on LM confidence
    temperature: float = 1.0,
    tau: float = 0.5,                 # recommend start in [0.3, 0.8]
    top_m: Optional[int] = 4,
    window_delta: Optional[float] = None,
    min_candidates: int = 2,
    debug: bool = False,
) -> torch.Tensor:
    assert cand_ids.ndim == base_logp.ndim == combined.ndim == 1
    K = cand_ids.numel()
    if K == 0: raise RuntimeError("empty candidate set")
    if K == 1: return cand_ids[0]

    # Sort by LM confidence for gating and set construction
    base_sorted_vals, base_sorted_idx = torch.sort(base_logp, descending=True)
    top_base = base_sorted_vals[0]
    margin_base = (base_sorted_vals[0] - base_sorted_vals[1]).item()

    if debug:
        print(f"[Hybrid] LM margin={margin_base:.4f} (tau={tau:.4f})")

    # Greedy branch when LM is confident -> pick the critic-guided best
    if lm_is_confident(base_logp, method="entropy_norm", tau=4):
        idx = torch.argmax(base_logp).item()
        return cand_ids[idx]

    # Otherwise, build restricted set by LM confidence
    if window_delta is not None:
        mask = (top_base - base_sorted_vals) <= window_delta
        restricted_idx = base_sorted_idx[mask]
        if debug:
            print(f"[Hybrid] window_delta={window_delta} -> {restricted_idx.numel()}/{K}")
    else:
        m = top_m if (top_m is not None and top_m > 0) else min(K, 4)
        restricted_idx = base_sorted_idx[:m]
        if debug:
            print(f"[Hybrid] top-M with M={m}")

    # Enforce minimum size if possible
    if restricted_idx.numel() < min_candidates and K >= min_candidates:
        restricted_idx = base_sorted_idx[:min_candidates]

    if restricted_idx.numel() == 1:
        return cand_ids[restricted_idx[0]]

    # --- Sampling inside the restricted set ---
    # Option A (conservative): use base_logp for sampling, combined for tie-breaks.
    # logits = base_logp[restricted_idx] / max(temperature, 1e-6)
    # Option B (assertive): your current behavior (critic-guided sampling).
    logits = combined[restricted_idx] / max(temperature, 1e-6)

    probs = torch.softmax(logits, dim=-1)
    rel_idx = torch.multinomial(probs, num_samples=1).item()
    return cand_ids[restricted_idx[rel_idx]]



def decode_loop(
    actor,
    critic,
    tokenizer,
    user_prompt: str,
    max_new_tokens: int = 128,
    top_k: int = 32,
    top_p: float = 1.0,
    lambda_val: float = 0.07,
    zscore_values: bool = True,
    mode: str = "hybrid",     # "greedy" | "sample" | "hybrid"
    temperature: float = 1.0,
    device: str = "cuda",

    # --- Hybrid (margin) knobs ---
    hybrid_tau: float = 4,               # margin threshold
    hybrid_top_m: Optional[int] = 8,       # used if window is None
    hybrid_window_delta: Optional[float] = None,  # alternative to top-M
    hybrid_min_candidates: int = 2,        # ensure at least this many when sampling
    hybrid_debug: bool = False,
) -> str:
    """
    Decoding loop with an adaptive margin-triggered hybrid:
      - If top1 - top2 >= hybrid_tau: greedy pick of top-1
      - Else: sample within a restricted pool (top-M or within a window around top-1)
    """
    actor.eval()
    critic.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False, add_generation_prompt=True
    )
    enc = tokenizer(prompt_text, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)

    eos_id = tokenizer.eos_token_id
    total_gen = 0
    step = 0

    with torch.no_grad():
        while total_gen < max_new_tokens:
            step += 1

            out = actor(input_ids=input_ids, attention_mask=attn, return_dict=True)
            logits = out.logits[:, -1, :].squeeze(0)

            cand_ids, base_logp = shortlist_from_logits(
                logits, top_k=top_k, top_p=top_p, eos_token_id=eos_id
            )
            # base_logp: log-probabilities of shortlisted tokens (shape: [K])

            vals = critic_signal_for_candidates(
                critic=critic, prefix_ids=input_ids, cand_token_ids=cand_ids, device=input_ids.device,prefer_kv_cache=True, normalize="z"
            )
            # vals: value head scores for each candidate (shape: [K])

            # Optional normalization of critic values
            # if zscore_values:
            #     vmean, vstd = vals.mean(), vals.std()
            #     vals = (vals - vmean) / (vstd + 1e-6)

            # Combine policy and value
            lambda_now = lambda_val * (0.9 ** max(step - 16, 0))
            combined = base_logp + lambda_val * vals

            print(f"\n--- Step {step} | K={cand_ids.numel()} | λ={lambda_val} | mode={mode} ---")
            cur_txt = tokenizer.decode(input_ids[0], skip_special_tokens=True)
            print("[Prefix]", repr(cur_txt if len(cur_txt) > 160 else cur_txt))
            print_candidates_table(tokenizer, cand_ids, base_logp, vals, combined, max_rows=10)

            if mode == "greedy":
                best_idx = torch.argmax(combined).item()
                next_token = cand_ids[best_idx]

            elif mode == "sample":
                comb = combined / max(temperature, 1e-6)
                probs = F.softmax(comb, dim=-1)
                next_idx = torch.multinomial(probs, num_samples=1).item()
                next_token = cand_ids[next_idx]

            elif mode == "hybrid":
                next_token = pick_next_token_margin(
                    cand_ids=cand_ids,
                    combined=combined,
                    base_logp=base_logp,
                    temperature=temperature,
                    tau=hybrid_tau,
                    top_m=hybrid_top_m if hybrid_window_delta is None else None,
                    window_delta=hybrid_window_delta,
                    min_candidates=hybrid_min_candidates,
                    debug=hybrid_debug,
                )
            else:
                raise ValueError("mode must be 'greedy', 'sample', or 'hybrid'")

            # Append and continue
            input_ids = torch.cat([input_ids, next_token.view(1, 1).to(device)], dim=1)
            attn = torch.ones_like(input_ids, dtype=torch.long, device=device)  # full attention
            total_gen += 1

            # Stopping conditions
            if eos_id is not None and next_token.item() == eos_id:
                print("\n[EOS reached] stopping.")
                break

            if total_gen >= max_new_tokens:
                print("\n[max_new_tokens reached] stopping.")
                break

    final = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    print("\n[Final Output]\n", final)
    return final



def print_candidates_table(
    tokenizer,
    cand_ids: torch.Tensor,
    base_logp: torch.Tensor,
    values: torch.Tensor,
    combined: torch.Tensor,
    max_rows: int = 10,
):
    K = cand_ids.size(0)
    header = f"{'#':<3}{'TokenId':>8}{'BaseLogP':>12}{'Value':>10}{'Combined':>12}   Token(text)"
    print(header)
    print("-" * len(header))
    order = torch.argsort(combined, descending=True)
    rows = min(K, max_rows)
    for r in range(10):
        i = order[r].item()
        tid = cand_ids[i].item()
        tok_text = repr(tokenizer.decode([tid], skip_special_tokens=True).replace("\n", "\\n"))
        print(f"{r:<3}{tid:>8}{base_logp[i].item():>12.3f}{values[i].item():>10.3f}{combined[i].item():>12.3f}   {tok_text}")


def main(prompt, lambda_val=1.2, file_path="/content/Sample.txt"):
  actor = None
  critic = None
  try:
    args = {
        "actor_path": "meta-llama/Llama-3.2-3B-Instruct",
        # "critic_path": "Sagar3745/gsm8k_llama_3b_ppo_v01",
        # "critic_path": "Sagar3745/gsm8k_llama_3b_ppo_v00_step_168",
        # "critic_path": "samhitha2601/llama-3.2-3b-gsm8k-ppo-verl-2-step262",
        "critic_path": "samhitha2601/llama-3.2-3b-gsm8k-ppo-verl-step12",
        "prompt": prompt,
        "max_new_tokens": 512,
        "top_k": 256,
        "top_p": 1.0,
        "lambda_val": lambda_val,
        "zscore_values": False,
        "mode": "hybrid",
        "temperature": 0.8,
        "dtype": "bfloat16",
    }

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args['dtype']]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args['actor_path'], use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    actor = AutoModelForCausalLM.from_pretrained(
        args['actor_path'], torch_dtype=dtype, device_map="auto", low_cpu_mem_usage=True
    )

    try:
        actor.config.attn_implementation = "sdpa"
    except Exception:
        pass

    cfg = AutoConfig.from_pretrained(args['critic_path'])
    cfg.num_labels = 1
    cfg.problem_type = "regression"
    cfg.pad_token_id = tok.pad_token_id

    critic = AutoModelForSequenceClassification.from_pretrained(
        args['critic_path'],
        config=cfg,
        dtype=dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    try:
        if hasattr(critic, "pretrained_model"):
            critic.pretrained_model.config.attn_implementation = "sdpa"
        else:
            critic.config.attn_implementation = "sdpa"
    except Exception:
        pass

    result = decode_loop(
        actor=actor,
        critic=critic,
        tokenizer=tok,
        user_prompt=args['prompt'],
        max_new_tokens=args['max_new_tokens'],
        top_k=args['top_k'],
        top_p=args['top_p'],
        lambda_val=args['lambda_val'],
        zscore_values=args['zscore_values'],
        mode=args['mode'],
        temperature=args['temperature'],
        device=device,
    )
    del actor, critic
    torch.cuda.empty_cache()
    #save in file
    with open(file_path, 'a') as file:
      file.write(f"{result}\n\n\n\n")
    return True
  except Exception as e:
    print(e)
    del actor, critic
    torch.cuda.empty_cache()
    return False


if __name__ == "__main__":
    main()
