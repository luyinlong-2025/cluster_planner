from __future__ import annotations

"""Cluster planner for distributed LLM deployment.

Selection algorithm, in short:

1. Build candidate parallel strategies.
   - distributed mode uses global TP/PP/DP/CP candidates. For MoE, EP follows
     vLLM semantics: enabling expert parallelism uses EP_SIZE = TP_SIZE *
     DP_SIZE and does not multiply total GPU count again.
   - pd_disagg mode uses separate prefill/decode tier candidates, such as
     prefill_nodes/decode_nodes and prefill_tp/decode_tp.
   - recommend defaults to distributed mode. Use --mode pd_disagg to recommend
     prefill/decode disaggregation.

2. Apply hard memory constraints.
   - distributed mode checks one selected GPU type.
   - pd_disagg mode checks prefill and decode memory independently, so
     --prefill-gpu and --decode-gpu may be different.
   - Memory estimates include model weights, KV cache, and a small scratch
     estimate. They are planning estimates, not allocator-accurate numbers.

3. Estimate workload compute.
   - Compute is still approximated from active parameters and token count:
     compute_tflop ~= 2 * active_params * tokens.
   - distributed mode uses concurrency * (isl + osl).
   - pd_disagg mode separates prefill compute from decode compute:
     prefill uses concurrency * isl, decode uses concurrency * osl.
   - The selected weight dtype picks a GPU capability field such as
     fp8_tflops, bf16_tflops, fp16_tflops, or int8_tops. If native FP8 is not
     present in the catalog, BF16 capability is used as a fallback and reported
     as bf16_tflops_fallback.
   - This compute estimate is intentionally coarse today. It is dtype-aware for
     GPU capability selection, but it does not yet explicitly decompose QKV,
     attention score/value, MLP, MoE routing, or logits FLOPs.

4. Estimate communication.
   - Communication traffic is reported as workload-total fabric bytes, not
     per-GPU bytes and not overlap-adjusted time. Compute/communication overlap
     may hide latency, but it does not change the traffic byte count.
   - distributed mode computes TP/PP/DP/EP/CP traffic from tensor sizes and
     collective formulas when those dimensions are enabled.
   - pd_disagg mode estimates P->D KV transfer plus prefill/decode internal
     TP/EP/CP traffic.
   - TP traffic uses activation tensor bytes:
     tokens * hidden_size * activation_dtype_bytes, two TP collectives per
     layer by default, and ring all-reduce fabric bytes:
     message_bytes * 2 * (tp - 1).
   - PP traffic is activation transfer across pipeline boundaries:
     tokens * hidden_size * activation_dtype_bytes * (pp - 1) per DP replica.
   - DP traffic is 0 for inference model-forward by default because replicas
     serve independent requests. Training-style gradient all-reduce is not
     modeled here.
   - EP traffic for MoE uses activation tensor bytes and dispatch+combine
     all-to-all fabric bytes. With vLLM-style expert parallelism, effective EP
     is TP * DP when --enable-expert-parallel is set.
   - CP traffic uses KV tensor bytes:
     tokens * num_kv_heads * head_dim * 2 * kv_dtype_bytes * attention_layers,
     with all-to-all/ring-style fabric bytes over the CP group.
   - P->D KV transfer uses:
     concurrency * isl * model.kv_bytes_per_token(kv_dtype).
   - TP/EP/CP traffic is marked as intra-node PCIe/NVLink when the parallel
     group fits inside one node, and RDMA only when it crosses nodes.
   - Older traffic heuristics such as token caps or percentage coefficients are
     not used for traffic_gib.

5. Score feasible candidates.
   - Fewer GPUs and nodes are preferred.
   - GPU selection uses heuristic affinity scores plus dtype compute capability,
     HBM bandwidth, and memory size.
   - Prefill favors compute/HBM capability; decode favors memory capacity, HBM,
     and decode affinity.

How to calibrate with real measurements later:

Provide measured data per GPU/model/dtype/parallel shape, preferably as a CSV or
JSON table. Useful fields are:

  model, gpu, weight_dtype, kv_dtype, mode
  tp, pp, dp, ep, cp
  prefill_nodes, decode_nodes
  prefill_tp, decode_tp, prefill_ep, decode_ep, prefill_cp, decode_cp
  concurrency, isl, osl
  measured_prefill_tokens_per_second
  measured_decode_tokens_per_second
  measured_end_to_end_tokens_per_second
  measured_ttft_seconds
  measured_tpot_ms
  measured_peak_memory_gib
  measured_kv_transfer_gbps
  measured_tp_gbps, measured_ep_gbps, measured_cp_gbps
  network_type, nic_bandwidth_gbps, intra_node_fabric

With those measurements, this planner can be calibrated by replacing the current
static prefill_score/decode_score and efficiency constants with fitted values
per GPU, dtype, model family, and parallel mode.

Calibration input:

Use --calibration-file path/to/calibration.json with recommend or evaluate. The
file should contain a JSON list of measurement records. A minimal record can be:

  {
    "model": "qwen3-235b-a22b",
    "gpu": "h100-80g",
    "mode": "distributed",
    "weight_dtype": "fp8",
    "concurrency": 32,
    "isl": 8192,
    "osl": 2048,
    "tp": 8,
    "measured_peak_memory_gib": 42.5,
    "measured_prefill_tokens_per_second": 18000,
    "measured_decode_tokens_per_second": 2200,
    "measured_end_to_end_tokens_per_second": 2600
  }

For pd_disagg records, use prefill_gpu/decode_gpu and tier-specific parallel
fields such as prefill_tp/decode_tp.

Where to get measurements:

- vLLM Prometheus metrics can provide request throughput, token throughput,
  latency, queueing, cache usage, and memory-oriented signals. Depending on the
  vLLM version, useful metric families commonly include names containing
  "prompt_tokens", "generation_tokens", "time_to_first_token", "time_per_output",
  "e2e_request_latency", "gpu_cache_usage", "num_requests", and "kv_cache".
  Export a time-window average into the JSON fields above.
- PyTorch profiler trace JSON can provide kernel durations, operator time,
  CUDA time, memory events, and NCCL/collective durations. It does not directly
  know user-level ISL/OSL throughput unless you add annotations, but it can
  calibrate compute_seconds, measured_peak_memory_gib, and communication fields
  such as measured_tp_gbps or measured_ep_gbps when collective kernels are
  identifiable in the trace.

Custom GPU input:

Use --gpu-catalog-file path/to/gpus.json to add or override GPU specs. The file
can be a JSON list or {"gpus": [...]}. Example:

  [
    {
      "name": "mygpu-192g",
      "aliases": ["mygpu"],
      "memory_gb": 192,
      "gpus_per_node": 8,
      "fabric": "NVLink-like",
      "interconnect": "400Gb RDMA",
      "hbm_tbps": 5.0,
      "fp16_tflops": 1200,
      "bf16_tflops": 1200,
      "fp8_tflops": 2400,
      "int8_tops": 2400,
      "prefill_score": 1.4,
      "decode_score": 1.6
    }
  ]

After loading it, use --gpu mygpu, --prefill-gpu mygpu, or --decode-gpu mygpu.
"""

import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class DTypeSpec:
    name: str
    bytes_per_elem: float


DTYPE_SPECS: Dict[str, DTypeSpec] = {
    "fp32": DTypeSpec("fp32", 4.0),
    "tf32": DTypeSpec("tf32", 4.0),
    "fp16": DTypeSpec("fp16", 2.0),
    "bf16": DTypeSpec("bf16", 2.0),
    "fp8": DTypeSpec("fp8", 1.0),
    "int8": DTypeSpec("int8", 1.0),
    "int4": DTypeSpec("int4", 0.5),
    "nf4": DTypeSpec("nf4", 0.5),
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    total_params_b: float
    active_params_b: float
    hidden_size: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    attention_layers_for_kv: int
    is_moe: bool
    native_context: int

    def kv_bytes_per_token(self, kv_dtype: str) -> float:
        return (
            self.attention_layers_for_kv
            * self.num_kv_heads
            * self.head_dim
            * 2
            * DTYPE_SPECS[kv_dtype].bytes_per_elem
        )

    def activation_bytes_per_token(self, activation_dtype: str) -> float:
        return self.hidden_size * DTYPE_SPECS[activation_dtype].bytes_per_elem

    def total_weight_bytes(self, weight_dtype: str) -> float:
        return self.total_params_b * 1e9 * DTYPE_SPECS[weight_dtype].bytes_per_elem

    def active_weight_bytes(self, weight_dtype: str) -> float:
        return self.active_params_b * 1e9 * DTYPE_SPECS[weight_dtype].bytes_per_elem


@dataclass(frozen=True)
class GPUSpec:
    name: str
    memory_gb: int
    intra_node_fabric: str
    recommended_interconnect: str
    default_gpus_per_node: int
    prefill_score: float = 1.0
    decode_score: float = 1.0
    hbm_bandwidth_tbps: float = 1.0
    network_score: float = 1.0
    fp32_tflops: float = 1.0
    tf32_tflops: float = 1.0
    fp16_tflops: float = 1.0
    bf16_tflops: float = 1.0
    fp8_tflops: float = 0.0
    int8_tops: float = 1.0


@dataclass
class Workload:
    model: str
    gpu: str
    concurrency: int
    isl: int
    osl: int
    weight_dtype: str = "fp8"
    kv_dtype: str = "fp8"
    activation_dtype: str = "bf16"
    target_prefill_seconds: float = 1.0
    target_pipeline_overlap_seconds: float = 1.0
    memory_utilization: float = 0.90
    gpus_per_node: int = 8
    model_config_source: str = ""
    prefill_gpu: str = ""
    decode_gpu: str = ""
    pd_disagg: bool = False
    recommend_mode: str = ""
    calibration_file: str = ""
    gpu_catalog_file: str = ""
    enable_expert_parallel: bool = False
    show_topology_detail: bool = False


@dataclass
class Strategy:
    mode: str
    tp: int = 1
    pp: int = 1
    dp: int = 1
    ep: int = 1
    cp: int = 1
    enable_expert_parallel: bool = False
    prefill_nodes: int = 0
    decode_nodes: int = 0
    prefill_tp: int = 1
    decode_tp: int = 1
    prefill_dp: int = 1
    decode_dp: int = 1
    prefill_ep: int = 1
    decode_ep: int = 1
    prefill_cp: int = 1
    decode_cp: int = 1
    gpus_per_node: int = 8
    note: str = ""

    def total_gpus(self) -> int:
        if self.mode == "pd_disagg":
            prefill = self.prefill_nodes * max(self.prefill_tp * self.prefill_dp * self.prefill_cp, 1)
            decode = self.decode_nodes * max(self.decode_tp * self.decode_dp * self.decode_cp, 1)
            return prefill + decode
        return self.tp * self.pp * self.dp * self.cp

    def total_nodes(self) -> int:
        if self.mode == "pd_disagg":
            return self.prefill_nodes + self.decode_nodes
        per_pipeline = self.tp * self.cp
        pipeline_nodes = math.ceil(per_pipeline / max(self.gpus_per_node, 1)) * self.pp
        return pipeline_nodes * self.dp


MODEL_SPECS: Dict[str, ModelSpec] = {
    "qwen3-235b-a22b": ModelSpec("qwen3-235b-a22b", "qwen3", 235.0, 22.0, 4096, 94, 4, 128, 94, True, 262144),
    "qwen3.5-397b-a17b": ModelSpec("qwen3.5-397b-a17b", "qwen3.5", 397.0, 17.0, 4096, 60, 2, 256, 15, True, 262144),
    "qwen3.6-32b": ModelSpec("qwen3.6-32b", "qwen3.6", 32.0, 32.0, 5120, 64, 8, 128, 64, False, 131072),
    "glm5.1-32b": ModelSpec("glm5.1-32b", "glm5.1", 32.0, 32.0, 5120, 64, 8, 128, 64, False, 131072),
    "deepseek-v3.2": ModelSpec("deepseek-v3.2", "deepseek-v3.2", 671.0, 37.0, 7168, 61, 1, 128, 61, True, 131072),
    "deepseek-v3.2-lite": ModelSpec("deepseek-v3.2-lite", "deepseek-v3.2", 236.0, 21.0, 5120, 60, 4, 128, 60, True, 131072),
    "llama3.1-70b": ModelSpec("llama3.1-70b", "llama3.1", 70.0, 70.0, 8192, 80, 8, 128, 80, False, 131072),
}

MODEL_ALIASES: Dict[str, str] = {
    "qwen3": "qwen3-235b-a22b",
    "qwen3.5": "qwen3.5-397b-a17b",
    "qwen3.6": "qwen3.6-32b",
    "glm5.1": "glm5.1-32b",
    "deepseek-v3.2": "deepseek-v3.2",
    "deepseekv3.2": "deepseek-v3.2",
    "deepseek-v3": "deepseek-v3.2",
    "dsv3.2": "deepseek-v3.2",
}

GPU_SPECS: Dict[str, GPUSpec] = {
    "a100-80g": GPUSpec("a100-80g", 80, "NVLink", "InfiniBand HDR/NDR or RoCEv2", 8, 1.0, 1.0, 2.0, 1.0, 19.5, 156.0, 312.0, 312.0, 0.0, 624.0),
    "a800-80g": GPUSpec("a800-80g", 80, "NVLink", "InfiniBand or RoCEv2", 8, 0.9, 0.95, 2.0, 0.9, 19.5, 156.0, 312.0, 312.0, 0.0, 624.0),
    "h100-80g": GPUSpec("h100-80g", 80, "NVLink", "InfiniBand NDR / RoCEv2", 8, 1.6, 1.35, 3.35, 1.3, 60.0, 989.0, 1979.0, 1979.0, 3958.0, 3958.0),
    "h200-141g": GPUSpec("h200-141g", 141, "NVLink", "InfiniBand NDR / RoCEv2", 8, 1.65, 1.75, 4.8, 1.35, 60.0, 989.0, 1979.0, 1979.0, 3958.0, 3958.0),
    "h20-96g": GPUSpec("h20-96g", 96, "NVLink", "InfiniBand NDR / RoCEv2", 8, 1.05, 1.45, 4.0, 1.25, 44.0, 148.0, 296.0, 296.0, 0.0, 592.0),
    "b200-180g": GPUSpec("b200-180g", 180, "NVLink 5", "InfiniBand NDR/NDR200 or RoCEv2", 8, 2.2, 2.1, 8.0, 1.6, 90.0, 2250.0, 4500.0, 4500.0, 9000.0, 9000.0),
    "b300-288g": GPUSpec("b300-288g", 288, "NVLink 5", "InfiniBand NDR/NDR200 or RoCEv2", 8, 2.35, 2.5, 8.0, 1.7, 100.0, 2500.0, 5000.0, 5000.0, 10000.0, 10000.0),
}

GPU_ALIASES: Dict[str, str] = {
    "a100": "a100-80g",
    "a800": "a800-80g",
    "h100": "h100-80g",
    "h200": "h200-141g",
    "h20": "h20-96g",
    "b200": "b200-180g",
    "b300": "b300-288g",
}


def gb(value: float) -> float:
    return value / (1024 ** 3)



def gbit_per_s(bytes_total: float, seconds: float) -> float:
    if seconds <= 0:
        raise ValueError("seconds must be > 0")
    return bytes_total * 8 / seconds / 1e9



def normalize_key(value: str) -> str:
    return value.strip().lower()



def parse_param_count_b(name: str) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)\s*b", name.lower())
    if not match:
        return 32.0
    return float(match.group(1))



def canonical_model_name(name: str) -> str:
    key = normalize_key(name)
    if key in MODEL_SPECS:
        return key
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    return key



def canonical_gpu_name(name: str) -> str:
    key = normalize_key(name)
    if key in GPU_SPECS:
        return key
    if key in GPU_ALIASES:
        return GPU_ALIASES[key]
    raise ValueError(f"Unsupported gpu: {name}")


def parse_gpu_spec_record(record: Dict[str, Any]) -> GPUSpec:
    name = normalize_key(str(record.get("name") or record.get("gpu") or ""))
    if not name:
        raise ValueError("Custom GPU record requires 'name' or 'gpu'")
    return GPUSpec(
        name=name,
        memory_gb=int(record["memory_gb"]),
        intra_node_fabric=str(record.get("intra_node_fabric") or record.get("fabric") or "PCIe"),
        recommended_interconnect=str(record.get("recommended_interconnect") or record.get("interconnect") or "RDMA fabric"),
        default_gpus_per_node=int(record.get("default_gpus_per_node") or record.get("gpus_per_node") or 8),
        prefill_score=float(record.get("prefill_score", 1.0)),
        decode_score=float(record.get("decode_score", 1.0)),
        hbm_bandwidth_tbps=float(record.get("hbm_bandwidth_tbps") or record.get("hbm_tbps") or 1.0),
        network_score=float(record.get("network_score", 1.0)),
        fp32_tflops=float(record.get("fp32_tflops", 1.0)),
        tf32_tflops=float(record.get("tf32_tflops", record.get("fp32_tflops", 1.0))),
        fp16_tflops=float(record.get("fp16_tflops", 1.0)),
        bf16_tflops=float(record.get("bf16_tflops", record.get("fp16_tflops", 1.0))),
        fp8_tflops=float(record.get("fp8_tflops", 0.0)),
        int8_tops=float(record.get("int8_tops", record.get("int8_tflops", 1.0))),
    )


def load_gpu_catalog(path: str) -> None:
    if not path:
        return
    data = read_json_value_from_path(path)
    if isinstance(data, dict) and isinstance(data.get("gpus"), list):
        records = data["gpus"]
    elif isinstance(data, list):
        records = data
    else:
        raise ValueError("GPU catalog file must contain a JSON list or an object with a 'gpus' list")
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("Each custom GPU record must be a JSON object")
        spec = parse_gpu_spec_record(item)
        GPU_SPECS[spec.name] = spec
        for alias in item.get("aliases", []):
            GPU_ALIASES[normalize_key(str(alias))] = spec.name



def infer_attention_layers(config: Dict[str, Any], num_layers: int) -> int:
    if isinstance(config.get("attention_pattern"), list):
        pattern = config["attention_pattern"]
        full_count = sum(1 for item in pattern if str(item).lower() in {"full", "global", "dense"})
        if full_count > 0:
            return full_count
    if isinstance(config.get("layer_types"), list):
        layer_types = config["layer_types"]
        full_count = sum(1 for item in layer_types if "att" in str(item).lower() and "linear" not in str(item).lower())
        if full_count > 0:
            return full_count
    return num_layers



def is_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)



def normalize_hf_config_source(source: str) -> str:
    src = source.strip()
    if not src:
        return src
    if src.endswith("/config.json") and is_url(src):
        return src
    if is_url(src):
        parsed = urllib.parse.urlparse(src)
        if parsed.netloc in {"huggingface.co", "www.huggingface.co"}:
            path = parsed.path.strip("/")
            if not path:
                raise ValueError("Invalid Hugging Face URL")
            if "/blob/" in path:
                path = path.replace("/blob/", "/resolve/")
            if "/resolve/" in path:
                if not path.endswith("config.json"):
                    if path.endswith("/"):
                        path = f"{path}config.json"
                    else:
                        path = f"{path}/config.json"
                return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, f"/{path}", "", "", ""))
            if path.count("/") >= 1:
                return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, f"/{path}/resolve/main/config.json", "", "", ""))
        return src
    if os.path.exists(src):
        return src
    if re.match(r"^[\w.-]+/[\w.-]+$", src):
        return f"https://huggingface.co/{src}/resolve/main/config.json"
    return src



def read_json_from_path(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except OSError as exc:
        raise ValueError(f"Failed to read model config file: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model config file did not contain valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Model config file must contain a JSON object")
    return data


def read_json_value_from_path(path: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except OSError as exc:
        raise ValueError(f"Failed to read JSON file: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON file did not contain valid JSON: {exc}") from exc


def load_calibration_records(path: str) -> List[Dict[str, Any]]:
    if not path:
        return []
    data = read_json_value_from_path(path)
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        data = data["records"]
    if not isinstance(data, list):
        raise ValueError("Calibration file must contain a JSON list or an object with a 'records' list")
    records: List[Dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Each calibration record must be a JSON object")
        records.append(item)
    return records



def fetch_json_from_url(url: str) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            payload = response.read().decode("utf-8")
    except urllib.error.URLError as exc:
        raise ValueError(f"Failed to fetch model config url: {exc}") from exc
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model config url did not return valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Model config JSON must be an object")
    return data



def load_model_config(source: str) -> Tuple[Dict[str, Any], str]:
    normalized = normalize_hf_config_source(source)
    if not normalized:
        raise ValueError("Empty model config source")
    if os.path.exists(normalized):
        return read_json_from_path(normalized), normalized
    if is_url(normalized):
        return fetch_json_from_url(normalized), normalized
    raise ValueError("Model config source must be a local file path, a direct config.json URL, or a Hugging Face repo/URL")



def model_spec_from_config(config: Dict[str, Any], name: str) -> ModelSpec:
    hidden_size = int(config.get("hidden_size") or config.get("d_model") or 4096)
    num_layers = int(config.get("num_hidden_layers") or config.get("n_layer") or config.get("num_layers") or 32)
    num_attention_heads = int(config.get("num_attention_heads") or config.get("n_head") or max(hidden_size // 128, 1))
    num_kv_heads = int(
        config.get("num_key_value_heads")
        or config.get("multi_query_group_num")
        or config.get("n_head_kv")
        or num_attention_heads
    )
    head_dim = int(config.get("head_dim") or hidden_size // max(num_attention_heads, 1))
    native_context = int(
        config.get("max_position_embeddings")
        or config.get("seq_length")
        or config.get("max_sequence_length")
        or 32768
    )
    num_experts = int(config.get("n_routed_experts") or config.get("num_local_experts") or config.get("moe_num_experts") or 0)
    is_moe = num_experts > 0
    total_params_b = float(config.get("total_params_b") or config.get("num_parameters_b") or parse_param_count_b(name))
    active_params_b = float(
        config.get("active_params_b")
        or config.get("num_active_parameters_b")
        or config.get("activated_params_b")
        or (max(total_params_b * 0.08, 1.0) if is_moe else total_params_b)
    )
    attention_layers_for_kv = int(config.get("attention_layers_for_kv") or infer_attention_layers(config, num_layers))
    architectures = config.get("architectures") or ["unknown"]
    family = str(config.get("model_type") or architectures[0]).lower()
    return ModelSpec(
        name=normalize_key(name),
        family=family,
        total_params_b=total_params_b,
        active_params_b=active_params_b,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        attention_layers_for_kv=attention_layers_for_kv,
        is_moe=is_moe,
        native_context=native_context,
    )



def resolve_model_spec(model_name: str, model_config_source: str = "") -> Tuple[ModelSpec, str]:
    if model_config_source:
        config, resolved_source = load_model_config(model_config_source)
        spec = model_spec_from_config(config, model_name or config.get("_name_or_path") or "external-model")
        return spec, resolved_source
    canonical = canonical_model_name(model_name)
    if canonical in MODEL_SPECS:
        return MODEL_SPECS[canonical], canonical
    raise ValueError(
        f"Unsupported model: {model_name}. Provide --model-config to parse an external config.json, "
        f"or use one of: {', '.join(sorted(MODEL_SPECS.keys()))}"
    )



def resolve_gpu_spec(gpu_name: str) -> GPUSpec:
    return GPU_SPECS[canonical_gpu_name(gpu_name)]



def estimate_model_memory_bytes(model: ModelSpec, weight_dtype: str, tp: int = 1, ep: int = 1) -> float:
    total = model.total_weight_bytes(weight_dtype)
    if not model.is_moe:
        return total / max(tp, 1)
    shared = total * 0.25
    expert = total * 0.75
    return shared / max(tp, 1) + expert / max(tp * ep, 1)



def estimate_kv_memory_bytes_per_gpu(
    model: ModelSpec,
    concurrency: int,
    seq_len: int,
    kv_dtype: str,
    tp: int = 1,
    cp: int = 1,
    dp: int = 1,
) -> float:
    active_sequences_per_replica = concurrency / max(dp, 1)
    total_tokens_per_replica = active_sequences_per_replica * seq_len
    return total_tokens_per_replica * model.kv_bytes_per_token(kv_dtype) / max(tp * cp, 1)



def estimate_scratch_bytes(model: ModelSpec, concurrency: int, activation_dtype: str) -> float:
    return concurrency * model.hidden_size * DTYPE_SPECS[activation_dtype].bytes_per_elem * 64



def estimate_per_gpu_memory_bytes(
    model: ModelSpec,
    workload: Workload,
    tp: int,
    pp: int,
    dp: int,
    ep: int,
    cp: int,
) -> float:
    weights = estimate_model_memory_bytes(model, workload.weight_dtype, tp=tp, ep=ep)
    kv = estimate_kv_memory_bytes_per_gpu(
        model,
        concurrency=workload.concurrency,
        seq_len=workload.isl + workload.osl,
        kv_dtype=workload.kv_dtype,
        tp=tp,
        cp=cp,
        dp=dp,
    )
    scratch = estimate_scratch_bytes(model, workload.concurrency, workload.activation_dtype)
    return weights / max(pp, 1) + kv + scratch


def estimate_pd_memory_bytes(workload: Workload, model: ModelSpec, strategy: Strategy) -> Dict[str, float]:
    prefill_concurrency = max(1, math.ceil(workload.concurrency / max(strategy.prefill_nodes, 1)))
    decode_concurrency = max(1, math.ceil(workload.concurrency / max(strategy.decode_nodes, 1)))
    prefill_weight = estimate_model_memory_bytes(
        model,
        workload.weight_dtype,
        tp=strategy.prefill_tp,
        ep=pd_effective_prefill_ep(model, strategy),
    )
    prefill_kv = estimate_kv_memory_bytes_per_gpu(
        model,
        concurrency=prefill_concurrency,
        seq_len=workload.isl,
        kv_dtype=workload.kv_dtype,
        tp=strategy.prefill_tp,
        cp=strategy.prefill_cp,
        dp=1,
    )
    prefill_scratch = estimate_scratch_bytes(model, prefill_concurrency, workload.activation_dtype)
    decode_weight = estimate_model_memory_bytes(
        model,
        workload.weight_dtype,
        tp=strategy.decode_tp,
        ep=pd_effective_decode_ep(model, strategy),
    )
    decode_kv = estimate_kv_memory_bytes_per_gpu(
        model,
        concurrency=decode_concurrency,
        seq_len=workload.isl + workload.osl,
        kv_dtype=workload.kv_dtype,
        tp=strategy.decode_tp,
        cp=strategy.decode_cp,
        dp=1,
    )
    decode_scratch = estimate_scratch_bytes(model, decode_concurrency, workload.activation_dtype)
    return {
        "prefill_required": prefill_weight + prefill_kv + prefill_scratch,
        "decode_required": decode_weight + decode_kv + decode_scratch,
        "prefill_weight": prefill_weight,
        "prefill_kv": prefill_kv,
        "prefill_scratch": prefill_scratch,
        "decode_weight": decode_weight,
        "decode_kv": decode_kv,
        "decode_scratch": decode_scratch,
    }


def gpu_dtype_compute(gpu: GPUSpec, dtype: str) -> Tuple[float, str]:
    if dtype == "fp32":
        return gpu.fp32_tflops, "fp32_tflops"
    if dtype == "tf32":
        return gpu.tf32_tflops, "tf32_tflops"
    if dtype == "fp16":
        return gpu.fp16_tflops, "fp16_tflops"
    if dtype == "bf16":
        return gpu.bf16_tflops, "bf16_tflops"
    if dtype in {"fp8", "int4", "nf4"}:
        if gpu.fp8_tflops > 0:
            return gpu.fp8_tflops, "fp8_tflops"
        return gpu.bf16_tflops, "bf16_tflops_fallback"
    if dtype == "int8":
        return gpu.int8_tops, "int8_tops"
    return gpu.bf16_tflops, "bf16_tflops_fallback"


def estimate_compute_tflop(model: ModelSpec, tokens: float) -> float:
    return 2.0 * model.active_params_b * 1e9 * tokens / 1e12


def compute_seconds(compute_tflop: float, gpu_count: int, gpu: GPUSpec, dtype: str, efficiency: float) -> Tuple[float, str]:
    throughput, source = gpu_dtype_compute(gpu, dtype)
    effective = max(throughput * max(gpu_count, 1) * efficiency, 1e-6)
    return compute_tflop / effective, source


def distributed_compute_summary(workload: Workload, model: ModelSpec, strategy: Strategy, gpu: GPUSpec) -> Dict[str, object]:
    total_tokens = workload.concurrency * (workload.isl + workload.osl)
    total_tflop = estimate_compute_tflop(model, total_tokens)
    seconds, source = compute_seconds(total_tflop, strategy_total_gpus_for_model(strategy, model), gpu, workload.weight_dtype, 0.35)
    return {
        "type": "distributed",
        "total_compute_tflop": round(total_tflop, 2),
        "gpu": gpu.name,
        "dtype": workload.weight_dtype,
        "capability_source": source,
        "estimated_compute_seconds": round(seconds, 3),
        "note": "Heuristic compute estimate from active parameters and token count; real throughput depends on kernels, batching, and overlap.",
    }


def pd_compute_summary(workload: Workload, model: ModelSpec, strategy: Strategy, prefill_gpu: GPUSpec, decode_gpu: GPUSpec) -> Dict[str, object]:
    prefill_tokens = workload.concurrency * workload.isl
    decode_tokens = workload.concurrency * workload.osl
    prefill_tflop = estimate_compute_tflop(model, prefill_tokens)
    decode_tflop = estimate_compute_tflop(model, decode_tokens)
    prefill_gpus = strategy.prefill_nodes * strategy.prefill_tp * strategy.prefill_dp * strategy.prefill_cp
    decode_gpus = strategy.decode_nodes * strategy.decode_tp * strategy.decode_dp * strategy.decode_cp
    prefill_seconds, prefill_source = compute_seconds(prefill_tflop, prefill_gpus, prefill_gpu, workload.weight_dtype, 0.35)
    decode_seconds, decode_source = compute_seconds(decode_tflop, decode_gpus, decode_gpu, workload.weight_dtype, 0.25)
    return {
        "type": "pd_disagg",
        "prefill_compute_tflop": round(prefill_tflop, 2),
        "decode_compute_tflop": round(decode_tflop, 2),
        "prefill_gpu": prefill_gpu.name,
        "decode_gpu": decode_gpu.name,
        "dtype": workload.weight_dtype,
        "prefill_capability_source": prefill_source,
        "decode_capability_source": decode_source,
        "estimated_prefill_compute_seconds": round(prefill_seconds, 3),
        "estimated_decode_compute_seconds": round(decode_seconds, 3),
        "note": "Heuristic compute estimate from active parameters and token count; real throughput depends on kernels, batching, and overlap.",
    }


def normalize_record_value(value: Any) -> str:
    return str(value).strip().lower()


def record_matches(record: Dict[str, Any], expected: Dict[str, Any], keys: Sequence[str]) -> bool:
    for key in keys:
        if key not in record or key not in expected:
            return False
        if normalize_record_value(record[key]) != normalize_record_value(expected[key]):
            return False
    return True


def strategy_match_fields(strategy: Strategy) -> Dict[str, Any]:
    if strategy.mode == "pd_disagg":
        return {
            "prefill_nodes": strategy.prefill_nodes,
            "decode_nodes": strategy.decode_nodes,
            "prefill_tp": strategy.prefill_tp,
            "decode_tp": strategy.decode_tp,
            "prefill_dp": strategy.prefill_dp,
            "decode_dp": strategy.decode_dp,
            "prefill_ep": strategy.prefill_ep,
            "decode_ep": strategy.decode_ep,
            "prefill_cp": strategy.prefill_cp,
            "decode_cp": strategy.decode_cp,
        }
    return {"tp": strategy.tp, "pp": strategy.pp, "dp": strategy.dp, "ep": strategy.ep, "cp": strategy.cp, "enable_expert_parallel": strategy.enable_expert_parallel}


def calibration_expected(
    workload: Workload,
    model: ModelSpec,
    strategy: Strategy,
    gpu: GPUSpec,
    prefill_gpu: Optional[GPUSpec] = None,
    decode_gpu: Optional[GPUSpec] = None,
) -> Dict[str, Any]:
    expected: Dict[str, Any] = {
        "model": model.name,
        "family": model.family,
        "mode": strategy.mode,
        "weight_dtype": workload.weight_dtype,
        "kv_dtype": workload.kv_dtype,
        "concurrency": workload.concurrency,
        "isl": workload.isl,
        "osl": workload.osl,
    }
    expected.update(strategy_match_fields(strategy))
    if strategy.mode == "pd_disagg":
        expected["prefill_gpu"] = (prefill_gpu or gpu).name
        expected["decode_gpu"] = (decode_gpu or gpu).name
    else:
        expected["gpu"] = gpu.name
    return expected


def calibration_summary(records: List[Dict[str, Any]], expected: Dict[str, Any]) -> Dict[str, Any]:
    if not records:
        return {"match": "none", "reason": "no calibration records loaded"}
    if expected["mode"] == "pd_disagg":
        exact_keys = [
            "model", "mode", "weight_dtype", "kv_dtype", "prefill_gpu", "decode_gpu",
            "concurrency", "isl", "osl", "prefill_nodes", "decode_nodes",
            "prefill_tp", "decode_tp", "prefill_dp", "decode_dp", "prefill_ep", "decode_ep", "prefill_cp", "decode_cp",
        ]
        partial_keys = ["family", "mode", "weight_dtype", "prefill_gpu", "decode_gpu"]
    else:
        exact_keys = ["model", "mode", "weight_dtype", "kv_dtype", "gpu", "concurrency", "isl", "osl", "tp", "pp", "dp", "ep", "cp"]
        partial_keys = ["family", "mode", "weight_dtype", "gpu"]
    for record in records:
        if record_matches(record, expected, exact_keys):
            return {"match": "exact", "record": record}
    for record in records:
        if record_matches(record, expected, partial_keys):
            return {"match": "partial", "record": record}
    return {"match": "none", "reason": "no matching calibration record"}



def safe_div(a: float, b: float) -> float:
    return a / max(b, 1.0)



def distributed_strategy(tp: int, pp: int, dp: int, ep: int, cp: int, gpn: int, note: str, enable_expert_parallel: bool = False) -> Strategy:
    return Strategy(mode="distributed", tp=tp, pp=pp, dp=dp, ep=ep, cp=cp, enable_expert_parallel=enable_expert_parallel, gpus_per_node=gpn, note=note)



def pd_strategy(prefill_nodes: int, decode_nodes: int, prefill_tp: int, decode_tp: int, gpn: int, note: str) -> Strategy:
    return Strategy(
        mode="pd_disagg",
        prefill_nodes=prefill_nodes,
        decode_nodes=decode_nodes,
        prefill_tp=prefill_tp,
        decode_tp=decode_tp,
        prefill_ep=1,
        decode_ep=1,
        prefill_cp=1,
        decode_cp=1,
        gpus_per_node=gpn,
        note=note,
    )



def candidate_strategies(workload: Workload, model: ModelSpec) -> List[Strategy]:
    gpn = workload.gpus_per_node
    long_ctx = workload.isl >= 8192
    very_long_ctx = workload.isl >= 32768
    decode_heavy = workload.osl >= 2048
    high_concurrency = workload.concurrency >= 64

    candidates: List[Strategy] = [
        distributed_strategy(tp=gpn, pp=1, dp=1, ep=1, cp=1, gpn=gpn, note="TP-first baseline", enable_expert_parallel=workload.enable_expert_parallel and model.is_moe),
        distributed_strategy(tp=gpn, pp=2, dp=1, ep=1, cp=1, gpn=gpn, note="TP in-node + PP=2", enable_expert_parallel=workload.enable_expert_parallel and model.is_moe),
        distributed_strategy(tp=gpn, pp=4, dp=1, ep=1, cp=1, gpn=gpn, note="TP in-node + PP=4", enable_expert_parallel=workload.enable_expert_parallel and model.is_moe),
    ]

    if high_concurrency:
        candidates.append(distributed_strategy(tp=gpn, pp=1, dp=2, ep=1, cp=1, gpn=gpn, note="TP + DP for higher concurrency", enable_expert_parallel=workload.enable_expert_parallel and model.is_moe))
        candidates.append(distributed_strategy(tp=gpn, pp=2, dp=2, ep=1, cp=1, gpn=gpn, note="TP + PP + DP", enable_expert_parallel=workload.enable_expert_parallel and model.is_moe))

    if long_ctx:
        candidates.append(distributed_strategy(tp=max(gpn // 2, 2), pp=2, dp=1, ep=1, cp=2, gpn=gpn, note="Add CP for long context", enable_expert_parallel=workload.enable_expert_parallel and model.is_moe))
    if very_long_ctx:
        candidates.append(distributed_strategy(tp=max(gpn // 2, 2), pp=2, dp=1, ep=1, cp=4, gpn=gpn, note="Aggressive CP for very long context", enable_expert_parallel=workload.enable_expert_parallel and model.is_moe))
        candidates.append(distributed_strategy(tp=max(gpn // 4, 2), pp=2, dp=1, ep=1, cp=8, gpn=gpn, note="Very long context with CP=8", enable_expert_parallel=workload.enable_expert_parallel and model.is_moe))
        if high_concurrency:
            candidates.append(distributed_strategy(tp=max(gpn // 4, 2), pp=2, dp=2, ep=1, cp=8, gpn=gpn, note="Very long context with CP=8 + DP", enable_expert_parallel=workload.enable_expert_parallel and model.is_moe))
            candidates.append(distributed_strategy(tp=max(gpn // 8, 1), pp=2, dp=2, ep=1, cp=16, gpn=gpn, note="Extreme context with CP=16 + DP", enable_expert_parallel=workload.enable_expert_parallel and model.is_moe))

    if model.is_moe and workload.enable_expert_parallel:
        candidates.append(distributed_strategy(tp=max(gpn // 2, 2), pp=2, dp=1, ep=1, cp=1, gpn=gpn, note="MoE vLLM-style EP=TPxDP with TP+PP", enable_expert_parallel=True))
        candidates.append(distributed_strategy(tp=max(gpn // 4, 2), pp=2, dp=2, ep=1, cp=1, gpn=gpn, note="MoE vLLM-style EP=TPxDP with TP+PP+DP", enable_expert_parallel=True))
        if high_concurrency:
            candidates.append(distributed_strategy(tp=max(gpn // 2, 2), pp=1, dp=2, ep=1, cp=1, gpn=gpn, note="MoE + DP increases vLLM-style EP", enable_expert_parallel=True))

    if workload.isl >= 4096 and workload.isl >= 2 * max(workload.osl, 1):
        candidates.append(pd_strategy(1, 1, gpn, gpn, gpn, "Minimal PD split"))
        if workload.concurrency >= 32:
            candidates.append(pd_strategy(2, 2, gpn, gpn, gpn, "Balanced 2P+2D"))
        if decode_heavy and workload.concurrency >= 32:
            candidates.append(pd_strategy(1, 3, gpn, gpn, gpn, "Decode-heavy 1P+3D"))

    dedup: Dict[Tuple[Any, ...], Strategy] = {}
    for item in candidates:
        key = (
            item.mode,
            item.tp,
            item.pp,
            item.dp,
            item.ep,
            item.cp,
            item.enable_expert_parallel,
            item.prefill_nodes,
            item.decode_nodes,
            item.prefill_tp,
            item.decode_tp,
            item.prefill_ep,
            item.decode_ep,
            item.prefill_cp,
            item.decode_cp,
        )
        dedup[key] = item
    return list(dedup.values())



def strategy_fits_memory(
    workload: Workload,
    model: ModelSpec,
    gpu: GPUSpec,
    strategy: Strategy,
    prefill_gpu: Optional[GPUSpec] = None,
    decode_gpu: Optional[GPUSpec] = None,
) -> Tuple[bool, float]:
    usable = gpu.memory_gb * (1024 ** 3) * workload.memory_utilization

    if strategy.mode == "pd_disagg":
        pd_memory = estimate_pd_memory_bytes(workload, model, strategy)
        prefill_usable = (prefill_gpu or gpu).memory_gb * (1024 ** 3) * workload.memory_utilization
        decode_usable = (decode_gpu or gpu).memory_gb * (1024 ** 3) * workload.memory_utilization
        required = max(pd_memory["prefill_required"], pd_memory["decode_required"])
        ok = pd_memory["prefill_required"] <= prefill_usable and pd_memory["decode_required"] <= decode_usable
        return ok, required

    required = estimate_per_gpu_memory_bytes(
        model,
        workload,
        strategy.tp,
        strategy.pp,
        strategy.dp,
        distributed_effective_ep(model, strategy),
        strategy.cp,
    )
    return required <= usable, required


def effective_ep(model: ModelSpec, ep: int) -> int:
    return max(ep, 1) if model.is_moe else 1


def pd_effective_prefill_ep(model: ModelSpec, strategy: Strategy) -> int:
    if not model.is_moe or not strategy.enable_expert_parallel:
        return 1
    return max(strategy.prefill_tp * strategy.prefill_dp, 1)


def pd_effective_decode_ep(model: ModelSpec, strategy: Strategy) -> int:
    if not model.is_moe or not strategy.enable_expert_parallel:
        return 1
    return max(strategy.decode_tp * strategy.decode_dp, 1)


def distributed_effective_ep(model: ModelSpec, strategy: Strategy) -> int:
    if not model.is_moe or not strategy.enable_expert_parallel:
        return 1
    return max(strategy.tp * strategy.dp, 1)


def strategy_total_gpus_for_model(strategy: Strategy, model: ModelSpec) -> int:
    if strategy.mode == "pd_disagg":
        prefill = strategy.prefill_nodes * max(
            strategy.prefill_tp * strategy.prefill_dp * strategy.prefill_cp,
            1,
        )
        decode = strategy.decode_nodes * max(
            strategy.decode_tp * strategy.decode_dp * strategy.decode_cp,
            1,
        )
        return prefill + decode
    return strategy.tp * strategy.pp * strategy.dp * strategy.cp


def strategy_total_nodes_for_model(strategy: Strategy, model: ModelSpec) -> int:
    if strategy.mode == "pd_disagg":
        return strategy.prefill_nodes + strategy.decode_nodes
    per_pipeline = strategy.tp * strategy.cp
    pipeline_nodes = math.ceil(per_pipeline / max(strategy.gpus_per_node, 1)) * strategy.pp
    return pipeline_nodes * strategy.dp


def pd_gpu_pair_candidates(workload: Workload, fallback_gpu: GPUSpec) -> List[Tuple[GPUSpec, GPUSpec]]:
    if workload.prefill_gpu or workload.decode_gpu:
        prefill = resolve_gpu_spec(workload.prefill_gpu or fallback_gpu.name)
        decode = resolve_gpu_spec(workload.decode_gpu or fallback_gpu.name)
        return [(prefill, decode)]
    preferred_prefill = ["b300-288g", "b200-180g", "h200-141g", "h100-80g"]
    preferred_decode = ["b300-288g", "b200-180g", "h200-141g", "h20-96g"]
    if workload.gpu:
        preferred_prefill.append(fallback_gpu.name)
        preferred_decode.append(fallback_gpu.name)
    pairs: List[Tuple[GPUSpec, GPUSpec]] = []
    seen = set()
    for prefill_name in preferred_prefill:
        for decode_name in preferred_decode:
            if prefill_name not in GPU_SPECS or decode_name not in GPU_SPECS:
                continue
            key = (prefill_name, decode_name)
            if key in seen:
                continue
            seen.add(key)
            pairs.append((GPU_SPECS[prefill_name], GPU_SPECS[decode_name]))
    return pairs


def distributed_gpu_candidates(workload: Workload, fallback_gpu: GPUSpec) -> List[GPUSpec]:
    if workload.gpu:
        return [fallback_gpu]
    return list(GPU_SPECS.values())


def distributed_gpu_affinity_score(workload: Workload, gpu: GPUSpec) -> float:
    throughput, _ = gpu_dtype_compute(gpu, workload.weight_dtype)
    score = 0.0
    score -= gpu.prefill_score * (4.0 if workload.isl >= 8192 else 2.0)
    score -= gpu.decode_score * (4.0 if workload.concurrency >= 64 or workload.osl >= 1024 else 2.0)
    score -= min(gpu.hbm_bandwidth_tbps, 8.0) * 0.5
    score -= gpu.memory_gb / 128.0
    score -= math.log10(max(throughput, 1.0))
    return score


def pd_gpu_affinity_score(workload: Workload, prefill_gpu: GPUSpec, decode_gpu: GPUSpec) -> float:
    prefill_throughput, _ = gpu_dtype_compute(prefill_gpu, workload.weight_dtype)
    decode_throughput, _ = gpu_dtype_compute(decode_gpu, workload.weight_dtype)
    score = 0.0
    score -= prefill_gpu.prefill_score * (6.0 if workload.isl >= 8192 else 3.0)
    score -= decode_gpu.decode_score * (6.0 if workload.concurrency >= 64 or workload.osl >= 1024 else 3.0)
    score -= min(prefill_gpu.hbm_bandwidth_tbps, 8.0) * 0.4
    score -= min(decode_gpu.hbm_bandwidth_tbps, 8.0) * 0.5
    score -= math.log10(max(prefill_throughput, 1.0))
    score -= math.log10(max(decode_throughput, 1.0))
    if decode_gpu.memory_gb >= prefill_gpu.memory_gb:
        score -= 1.5
    if workload.isl >= 8192 and prefill_gpu.prefill_score < 1.2:
        score += 4.0
    if workload.concurrency >= 64 and decode_gpu.decode_score < 1.2:
        score += 4.0
    return score


def pd_verdict(
    workload: Workload,
    model: ModelSpec,
    strategy: Strategy,
    prefill_gpu: GPUSpec,
    decode_gpu: GPUSpec,
    communication: Dict[str, object],
) -> Dict[str, object]:
    memory = estimate_pd_memory_bytes(workload, model, strategy)
    prefill_usable = prefill_gpu.memory_gb * (1024 ** 3) * workload.memory_utilization
    decode_usable = decode_gpu.memory_gb * (1024 ** 3) * workload.memory_utilization
    reasons: List[str] = []
    if memory["prefill_required"] <= prefill_usable:
        reasons.append(f"prefill side fits {prefill_gpu.name} memory")
    else:
        reasons.append(f"prefill side exceeds {prefill_gpu.name} memory")
    if memory["decode_required"] <= decode_usable:
        reasons.append(f"decode side fits {decode_gpu.name} memory")
    else:
        reasons.append(f"decode side exceeds {decode_gpu.name} memory")
    if prefill_gpu.prefill_score >= decode_gpu.prefill_score:
        reasons.append(f"{prefill_gpu.name} is at least as strong as {decode_gpu.name} for prefill by heuristic score")
    if decode_gpu.memory_gb >= prefill_gpu.memory_gb:
        reasons.append(f"{decode_gpu.name} has equal or larger memory capacity for decode KV cache")
    if prefill_gpu.name != decode_gpu.name:
        reasons.append("heterogeneous P/D GPUs selected; verify scheduling and image compatibility")
    total_uplink = communication.get("prefill_tier_total_uplink", {})
    min_link = total_uplink.get("minimum_link", "unknown")
    reasons.append(f"P->D KV transfer requires about {min_link} or better for target prefill time")
    memory_ok = memory["prefill_required"] <= prefill_usable and memory["decode_required"] <= decode_usable
    weak_affinity = prefill_gpu.prefill_score < 1.0 or decode_gpu.decode_score < 1.0
    level = "good" if memory_ok and not weak_affinity else "warning" if memory_ok else "bad"
    return {
        "reasonable": memory_ok,
        "level": level,
        "heuristic": True,
        "reasons": reasons,
        "prefill_memory_per_gpu_gib": round(gb(memory["prefill_required"]), 2),
        "decode_memory_per_gpu_gib": round(gb(memory["decode_required"]), 2),
        "prefill_memory_utilization_limit_gib": round(gb(prefill_usable), 2),
        "decode_memory_utilization_limit_gib": round(gb(decode_usable), 2),
    }



def score_strategy(workload: Workload, model: ModelSpec, strategy: Strategy) -> float:
    score = strategy_total_gpus_for_model(strategy, model) * 10.0 + strategy_total_nodes_for_model(strategy, model) * 2.0

    if strategy.mode == "pd_disagg":
        score += 12.0
        if workload.isl >= 8192:
            score -= 10.0
        if workload.osl >= workload.isl:
            score += 8.0
        if strategy.decode_nodes > strategy.prefill_nodes and workload.osl >= 2048:
            score -= 2.0
        return score

    score += (strategy.pp - 1) * 3.0
    score += (strategy.dp - 1) * 2.0
    score += (distributed_effective_ep(model, strategy) - 1) * 1.0
    score += (strategy.cp - 1) * 3.0
    if model.is_moe and distributed_effective_ep(model, strategy) > 1:
        score -= 4.0
    if workload.isl >= 8192 and strategy.cp > 1:
        score -= 3.0
    if workload.concurrency >= 64 and strategy.dp > 1:
        score -= 2.0
    return score



def recommend_network(gbps: float, rdma: bool = True) -> Dict[str, str | float]:
    if gbps <= 25:
        minimum = "25GbE"
        recommended = "100Gb RDMA"
    elif gbps <= 50:
        minimum = "50GbE"
        recommended = "100Gb RDMA"
    elif gbps <= 100:
        minimum = "100GbE"
        recommended = "100Gb RDMA"
    elif gbps <= 200:
        minimum = "200GbE / 2x100GbE"
        recommended = "200Gb RDMA"
    elif gbps <= 400:
        minimum = "400GbE / 2x200GbE"
        recommended = "400Gb RDMA"
    else:
        minimum = ">400GbE"
        recommended = "Dual-400Gb RDMA or 800Gb-class fabric"
    topology = "Leaf-spine RDMA fabric" if rdma else "Leaf-spine Ethernet"
    return {
        "raw_bandwidth_gbps": round(gbps, 2),
        "minimum_link": minimum,
        "recommended_network": recommended,
        "topology": topology,
    }


def recommend_fabric(bytes_total: float, seconds: float, cross_node: bool) -> Dict[str, str | float]:
    gbps = gbit_per_s(bytes_total, seconds)
    if cross_node:
        return recommend_network(gbps, rdma=True)
    return {
        "raw_bandwidth_gbps": round(gbps, 2),
        "minimum_link": "PCIe / NVLink",
        "recommended_network": "Intra-node NVLink preferred",
        "topology": "Intra-node fabric",
    }


def traffic_entry(
    parallelism: str,
    enabled: bool,
    traffic_bytes: float,
    seconds: Optional[float],
    note: str,
    cross_node: bool = True,
) -> Dict[str, object]:
    bandwidth = None
    if enabled and traffic_bytes > 0 and seconds is not None:
        bandwidth = recommend_fabric(traffic_bytes, seconds, cross_node)
    return {
        "parallelism": parallelism,
        "enabled": enabled,
        "traffic_gib": round(gb(traffic_bytes), 2) if enabled else 0.0,
        "total_traffic_gib": round(gb(traffic_bytes), 2) if enabled else 0.0,
        "traffic_scope": "workload_total",
        "bandwidth": bandwidth,
        "note": note,
    }


def pd_traffic_entry(scope: str, traffic_bytes: float, seconds: float, note: str, cross_node: bool = True) -> Dict[str, object]:
    return {
        "scope": scope,
        "total_traffic_gib": round(gb(traffic_bytes), 2),
        "traffic_scope": "workload_total",
        "bandwidth": recommend_fabric(traffic_bytes, seconds, cross_node) if traffic_bytes > 0 else None,
        "note": note,
    }


def activation_message_bytes(workload: Workload, model: ModelSpec, tokens: float) -> float:
    return tokens * model.hidden_size * DTYPE_SPECS[workload.activation_dtype].bytes_per_elem


def kv_message_bytes(workload: Workload, model: ModelSpec, tokens: float, layers: int) -> float:
    per_layer = (
        tokens
        * model.num_kv_heads
        * model.head_dim
        * 2
        * DTYPE_SPECS[workload.kv_dtype].bytes_per_elem
    )
    return per_layer * max(layers, 0)


def stage_layer_counts(layers: int, pp: int) -> List[int]:
    pp = max(pp, 1)
    base = layers // pp
    remainder = layers % pp
    return [base + (1 if idx < remainder else 0) for idx in range(pp)]


def ring_allreduce_fabric_bytes(message_bytes: float, group_size: int) -> float:
    if group_size <= 1 or message_bytes <= 0:
        return 0.0
    return message_bytes * 2 * (group_size - 1)


def alltoall_fabric_bytes(message_bytes: float, group_size: int) -> float:
    if group_size <= 1 or message_bytes <= 0:
        return 0.0
    return message_bytes * (group_size - 1)


def tp_activation_traffic_bytes(workload: Workload, model: ModelSpec, tokens: float, tp: int, layers: int) -> float:
    if tp <= 1 or layers <= 0:
        return 0.0
    per_collective = ring_allreduce_fabric_bytes(activation_message_bytes(workload, model, tokens), tp)
    collectives_per_layer = 2
    return per_collective * collectives_per_layer * layers


def ep_activation_traffic_bytes(workload: Workload, model: ModelSpec, tokens: float, ep: int, layers: int) -> float:
    if ep <= 1 or layers <= 0 or not model.is_moe:
        return 0.0
    per_alltoall = alltoall_fabric_bytes(activation_message_bytes(workload, model, tokens), ep)
    dispatch_and_combine = 2
    return per_alltoall * dispatch_and_combine * layers


def cp_kv_traffic_bytes(workload: Workload, model: ModelSpec, tokens: float, cp: int, tp: int, layers: int) -> float:
    if cp <= 1 or layers <= 0:
        return 0.0
    return alltoall_fabric_bytes(kv_message_bytes(workload, model, tokens, layers), cp) * max(tp, 1)


def distributed_tp_traffic_bytes(workload: Workload, model: ModelSpec, strategy: Strategy, tokens: float) -> float:
    return sum(tp_activation_traffic_bytes(workload, model, tokens, strategy.tp, layers) for layers in stage_layer_counts(model.num_layers, strategy.pp)) * strategy.dp


def distributed_ep_traffic_bytes(workload: Workload, model: ModelSpec, strategy: Strategy, tokens: float, ep: int) -> float:
    return sum(ep_activation_traffic_bytes(workload, model, tokens, ep, layers) for layers in stage_layer_counts(model.num_layers, strategy.pp)) * strategy.dp


def distributed_cp_traffic_bytes(workload: Workload, model: ModelSpec, strategy: Strategy, tokens: float) -> float:
    return sum(cp_kv_traffic_bytes(workload, model, tokens, strategy.cp, strategy.tp, layers) for layers in stage_layer_counts(model.attention_layers_for_kv, strategy.pp)) * strategy.dp


def parallel_traffic_bytes(
    workload: Workload,
    model: ModelSpec,
    tokens: float,
    tp: int,
    ep: int,
    cp: int,
    layers: int,
    attention_layers: int,
) -> Dict[str, float]:
    return {
        "tp": tp_activation_traffic_bytes(workload, model, tokens, tp, layers),
        "ep": ep_activation_traffic_bytes(workload, model, tokens, ep, layers),
        "cp": cp_kv_traffic_bytes(workload, model, tokens, cp, tp, attention_layers),
    }



def estimate_bandwidth(workload: Workload, strategy: Strategy, model: ModelSpec) -> Dict[str, object]:
    total_tokens = workload.concurrency * (workload.isl + workload.osl)

    if strategy.mode == "pd_disagg":
        total_kv = workload.concurrency * workload.isl * model.kv_bytes_per_token(workload.kv_dtype)
        total_uplink = gbit_per_s(total_kv, workload.target_prefill_seconds)
        per_prefill_node = safe_div(total_uplink, strategy.prefill_nodes)
        per_p_to_d_path = safe_div(total_uplink, strategy.prefill_nodes * strategy.decode_nodes)
        prefill_tokens = workload.concurrency * workload.isl
        decode_tokens = workload.concurrency * workload.osl
        prefill_parallel = parallel_traffic_bytes(
            workload,
            model,
            prefill_tokens,
            strategy.prefill_tp,
            pd_effective_prefill_ep(model, strategy),
            strategy.prefill_cp,
            model.num_layers,
            model.attention_layers_for_kv,
        )
        decode_parallel = parallel_traffic_bytes(
            workload,
            model,
            decode_tokens,
            strategy.decode_tp,
            pd_effective_decode_ep(model, strategy),
            strategy.decode_cp,
            model.num_layers,
            model.attention_layers_for_kv,
        )
        prefill_tp_cross_node = strategy.prefill_tp > workload.gpus_per_node
        decode_tp_cross_node = strategy.decode_tp > workload.gpus_per_node
        prefill_ep_cross_node = strategy.prefill_tp * strategy.prefill_dp > workload.gpus_per_node
        decode_ep_cross_node = strategy.decode_tp * strategy.decode_dp > workload.gpus_per_node
        prefill_cp_cross_node = strategy.prefill_tp * strategy.prefill_dp * strategy.prefill_cp > workload.gpus_per_node
        decode_cp_cross_node = strategy.decode_tp * strategy.decode_dp * strategy.decode_cp > workload.gpus_per_node
        parallelism_traffic = [
            pd_traffic_entry(
                "kv_transfer_total",
                total_kv,
                workload.target_prefill_seconds,
                "P->D workload-total KV cache transfer: concurrency*isl*attention_layers*num_kv_heads*head_dim*2*kv_dtype_bytes.",
            ),
            pd_traffic_entry(
                "kv_per_prefill_node",
                safe_div(total_kv, strategy.prefill_nodes),
                workload.target_prefill_seconds,
                "Average workload-total KV transfer sourced by each prefill node.",
            ),
            pd_traffic_entry(
                "kv_per_decode_node",
                safe_div(total_kv, strategy.decode_nodes),
                workload.target_prefill_seconds,
                "Average workload-total KV transfer received by each decode node.",
            ),
            pd_traffic_entry(
                "kv_per_p_to_d_path",
                safe_div(total_kv, strategy.prefill_nodes * strategy.decode_nodes),
                workload.target_prefill_seconds,
                "Average workload-total KV transfer per prefill-to-decode path.",
            ),
            pd_traffic_entry(
                "prefill_tp",
                prefill_parallel["tp"],
                workload.target_pipeline_overlap_seconds,
                "Prefill-tier TP activation collective traffic: tokens*hidden*dtype*layers*2 collectives/layer*ring all-reduce fabric bytes.",
                prefill_tp_cross_node,
            ),
            pd_traffic_entry(
                "prefill_ep",
                prefill_parallel["ep"],
                workload.target_pipeline_overlap_seconds,
                "Prefill-tier EP token dispatch+combine all-to-all traffic from activation tensor size.",
                prefill_ep_cross_node,
            ),
            pd_traffic_entry(
                "prefill_cp",
                prefill_parallel["cp"],
                workload.target_pipeline_overlap_seconds,
                "Prefill-tier CP KV exchange traffic from tokens*num_kv_heads*head_dim*2*kv_dtype*attention_layers.",
                prefill_cp_cross_node,
            ),
            pd_traffic_entry(
                "decode_tp",
                decode_parallel["tp"],
                workload.target_pipeline_overlap_seconds,
                "Decode-tier TP activation collective traffic: tokens*hidden*dtype*layers*2 collectives/layer*ring all-reduce fabric bytes.",
                decode_tp_cross_node,
            ),
            pd_traffic_entry(
                "decode_ep",
                decode_parallel["ep"],
                workload.target_pipeline_overlap_seconds,
                "Decode-tier EP token dispatch+combine all-to-all traffic from activation tensor size.",
                decode_ep_cross_node,
            ),
            pd_traffic_entry(
                "decode_cp",
                decode_parallel["cp"],
                workload.target_pipeline_overlap_seconds,
                "Decode-tier CP KV exchange traffic from tokens*num_kv_heads*head_dim*2*kv_dtype*attention_layers.",
                decode_cp_cross_node,
            ),
        ]
        return {
            "type": "pd_disagg",
            "total_kv_gib": round(gb(total_kv), 2),
            "kv_transfer_total_gib": round(gb(total_kv), 2),
            "kv_transfer_per_prefill_node_gib": round(gb(safe_div(total_kv, strategy.prefill_nodes)), 2),
            "kv_transfer_per_decode_node_gib": round(gb(safe_div(total_kv, strategy.decode_nodes)), 2),
            "kv_transfer_per_path_gib": round(gb(safe_div(total_kv, strategy.prefill_nodes * strategy.decode_nodes)), 2),
            "prefill_tier_total_uplink": recommend_network(total_uplink, rdma=True),
            "per_prefill_node_uplink": recommend_network(per_prefill_node, rdma=True),
            "per_decode_node_downlink": recommend_network(safe_div(total_uplink, strategy.decode_nodes), rdma=True),
            "per_p_to_d_path": recommend_network(per_p_to_d_path, rdma=True),
            "parallelism_traffic": parallelism_traffic,
            "topology_hint": "Use RDMA leaf-spine. NVLink is intra-node only for ordinary clusters.",
        }

    pp_boundary_bytes = total_tokens * model.activation_bytes_per_token(workload.activation_dtype) if strategy.pp > 1 else 0.0
    pp_boundary_bandwidth = gbit_per_s(pp_boundary_bytes, workload.target_pipeline_overlap_seconds) if pp_boundary_bytes > 0 else 0.0

    tp_collective_bytes = distributed_tp_traffic_bytes(workload, model, strategy, total_tokens)
    dp_sync_bytes = 0.0

    dist_ep = distributed_effective_ep(model, strategy)
    ep_bytes = distributed_ep_traffic_bytes(workload, model, strategy, total_tokens, dist_ep)
    cp_bytes = distributed_cp_traffic_bytes(workload, model, strategy, total_tokens)

    tp_cross_node = strategy.tp > workload.gpus_per_node
    ep_cross_node = strategy.tp * strategy.dp > workload.gpus_per_node
    cp_cross_node = strategy.tp * strategy.cp > workload.gpus_per_node
    pp_cross_node = strategy.pp > 1
    parallelism_traffic = [
        traffic_entry(
            "TP",
            strategy.tp > 1,
            tp_collective_bytes,
            workload.target_pipeline_overlap_seconds,
            "Workload-total TP activation collective traffic: tokens*hidden*dtype*layers*2 collectives/layer*ring all-reduce fabric bytes.",
            tp_cross_node,
        ),
        traffic_entry(
            "PP",
            strategy.pp > 1,
            pp_boundary_bytes,
            workload.target_pipeline_overlap_seconds,
            "Workload-total pipeline boundary activation traffic between adjacent stages.",
            pp_cross_node,
        ),
        traffic_entry(
            "DP",
            strategy.dp > 1,
            dp_sync_bytes,
            workload.target_pipeline_overlap_seconds,
            "Inference DP replicas serve independent requests; model-forward DP communication is 0 unless explicit replica synchronization is added.",
            True,
        ),
        traffic_entry(
            "EP",
            dist_ep > 1 and model.is_moe,
            ep_bytes,
            workload.target_pipeline_overlap_seconds,
            f"Workload-total MoE EP dispatch+combine all-to-all traffic from activation tensor size. vLLM-style EP size={dist_ep}.",
            ep_cross_node,
        ),
        traffic_entry(
            "CP",
            strategy.cp > 1,
            cp_bytes,
            workload.target_pipeline_overlap_seconds,
            "Workload-total CP KV exchange traffic: tokens*num_kv_heads*head_dim*2*kv_dtype*attention_layers with all-to-all fabric bytes.",
            cp_cross_node,
        ),
    ]

    return {
        "type": "distributed",
        "pp_boundary_gib": round(gb(pp_boundary_bytes), 2),
        "pp_boundary_bandwidth": recommend_network(pp_boundary_bandwidth, rdma=True) if strategy.pp > 1 else None,
        "tp_collective_gib": round(gb(tp_collective_bytes), 2),
        "dp_sync_gib": round(gb(dp_sync_bytes), 2),
        "ep_gib": round(gb(ep_bytes), 2),
        "cp_gib": round(gb(cp_bytes), 2),
        "parallelism_traffic": parallelism_traffic,
        "topology_hint": "Keep TP inside node when possible, map PP across nodes, and use RDMA for PP/EP/CP-heavy traffic.",
    }


def strategy_output(strategy: Strategy) -> Dict[str, object]:
    if strategy.mode == "pd_disagg":
        return {
            "mode": strategy.mode,
            "prefill_nodes": strategy.prefill_nodes,
            "decode_nodes": strategy.decode_nodes,
            "prefill_tp": strategy.prefill_tp,
            "decode_tp": strategy.decode_tp,
            "prefill_dp": strategy.prefill_dp,
            "decode_dp": strategy.decode_dp,
            "prefill_ep": strategy.prefill_ep,
            "decode_ep": strategy.decode_ep,
            "prefill_cp": strategy.prefill_cp,
            "decode_cp": strategy.decode_cp,
            "gpus_per_node": strategy.gpus_per_node,
            "note": strategy.note,
        }
    return {
        "mode": strategy.mode,
        "tp": strategy.tp,
        "pp": strategy.pp,
        "dp": strategy.dp,
        "ep": strategy.ep,
        "cp": strategy.cp,
        "enable_expert_parallel": strategy.enable_expert_parallel,
        "gpus_per_node": strategy.gpus_per_node,
        "note": strategy.note,
    }


def strategy_output_for_model(strategy: Strategy, model: ModelSpec) -> Dict[str, object]:
    output = strategy_output(strategy)
    if strategy.mode == "distributed":
        output["ep"] = distributed_effective_ep(model, strategy)
        output["ep_semantics"] = "vllm_tp_x_dp" if model.is_moe and strategy.enable_expert_parallel else "disabled"
    if strategy.mode == "pd_disagg":
        output["prefill_ep"] = pd_effective_prefill_ep(model, strategy)
        output["decode_ep"] = pd_effective_decode_ep(model, strategy)
        output["ep_semantics"] = "vllm_tier_tp_x_dp" if model.is_moe and strategy.enable_expert_parallel else "disabled"
    return output


def strategy_total_gpus(strategy: Dict[str, Any], model: Optional[Dict[str, Any]] = None) -> int:
    is_moe = bool(model.get("is_moe")) if model else True
    if strategy["mode"] == "pd_disagg":
        prefill = int(strategy["prefill_nodes"]) * max(
            int(strategy["prefill_tp"]) * int(strategy.get("prefill_dp", 1)) * int(strategy["prefill_cp"]),
            1,
        )
        decode = int(strategy["decode_nodes"]) * max(
            int(strategy["decode_tp"]) * int(strategy.get("decode_dp", 1)) * int(strategy["decode_cp"]),
            1,
        )
        return prefill + decode
    return int(strategy["tp"]) * int(strategy["pp"]) * int(strategy["dp"]) * int(strategy["cp"])


def strategy_total_nodes(strategy: Dict[str, Any], model: Optional[Dict[str, Any]] = None) -> int:
    is_moe = bool(model.get("is_moe")) if model else True
    if strategy["mode"] == "pd_disagg":
        return int(strategy["prefill_nodes"]) + int(strategy["decode_nodes"])
    gpus_per_node = max(int(strategy["gpus_per_node"]), 1)
    per_pipeline = int(strategy["tp"]) * int(strategy["cp"])
    pipeline_nodes = math.ceil(per_pipeline / gpus_per_node) * int(strategy["pp"])
    return pipeline_nodes * int(strategy["dp"])


def usable_memory_bytes(gpu: GPUSpec, workload: Workload) -> float:
    return gpu.memory_gb * (1024 ** 3) * workload.memory_utilization


def distributed_memory_breakdown(
    workload: Workload,
    model: ModelSpec,
    strategy: Strategy,
    gpu: GPUSpec,
) -> Dict[str, Any]:
    weights = estimate_model_memory_bytes(
        model,
        workload.weight_dtype,
        tp=strategy.tp,
        ep=distributed_effective_ep(model, strategy),
    ) / max(strategy.pp, 1)
    kv = estimate_kv_memory_bytes_per_gpu(
        model,
        concurrency=workload.concurrency,
        seq_len=workload.isl + workload.osl,
        kv_dtype=workload.kv_dtype,
        tp=strategy.tp,
        cp=strategy.cp,
        dp=strategy.dp,
    )
    scratch = estimate_scratch_bytes(model, workload.concurrency, workload.activation_dtype)
    total = weights + kv + scratch
    usable = usable_memory_bytes(gpu, workload)
    return {
        "scope": "per_gpu",
        "gpu": gpu.name,
        "gpus": strategy_total_gpus_for_model(strategy, model),
        "weights_gib": round(gb(weights), 2),
        "kv_cache_gib": round(gb(kv), 2),
        "scratch_gib": round(gb(scratch), 2),
        "total_gib": round(gb(total), 2),
        "usable_gib": round(gb(usable), 2),
        "fits": total <= usable,
        "assumption": f"weights sharded by TP/PP; KV sharded by TP*CP; memory_utilization={workload.memory_utilization}",
    }


def pd_memory_breakdown_rows(
    workload: Workload,
    model: ModelSpec,
    strategy: Strategy,
    prefill_gpu: GPUSpec,
    decode_gpu: GPUSpec,
) -> List[Dict[str, Any]]:
    memory = estimate_pd_memory_bytes(workload, model, strategy)
    rows = []
    for tier, gpu in (("prefill", prefill_gpu), ("decode", decode_gpu)):
        weight = memory[f"{tier}_weight"]
        kv = memory[f"{tier}_kv"]
        scratch = memory[f"{tier}_scratch"]
        total = memory[f"{tier}_required"]
        usable = usable_memory_bytes(gpu, workload)
        rows.append(
            {
                "scope": f"{tier}_per_gpu",
                "gpu": gpu.name,
                "gpus": (
                    strategy.prefill_nodes * strategy.prefill_tp * strategy.prefill_dp * strategy.prefill_cp
                    if tier == "prefill"
                    else strategy.decode_nodes * strategy.decode_tp * strategy.decode_dp * strategy.decode_cp
                ),
                "weights_gib": round(gb(weight), 2),
                "kv_cache_gib": round(gb(kv), 2),
                "scratch_gib": round(gb(scratch), 2),
                "total_gib": round(gb(total), 2),
                "usable_gib": round(gb(usable), 2),
                "fits": total <= usable,
                "assumption": "tier weights sharded by tier TP/EP; KV sharded by tier TP*CP",
            }
        )
    return rows


def total_memory_gib_from_breakdown(rows: List[Dict[str, Any]]) -> float:
    total = 0.0
    for row in rows:
        scope = str(row.get("scope", ""))
        multiplier = 1
        if scope == "per_gpu":
            multiplier = int(row.get("gpus", 1) or 1)
        elif scope == "prefill_per_gpu":
            multiplier = int(row.get("prefill_gpus", row.get("gpus", 1)) or 1)
        elif scope == "decode_per_gpu":
            multiplier = int(row.get("decode_gpus", row.get("gpus", 1)) or 1)
        total += float(row.get("total_gib", 0.0) or 0.0) * multiplier
    return round(total, 2)


def infeasible_candidate_row(
    workload: Workload,
    model: ModelSpec,
    strategy: Strategy,
    required: float,
    gpu: GPUSpec,
    prefill_gpu: GPUSpec,
    decode_gpu: GPUSpec,
) -> Dict[str, Any]:
    output = strategy_output_for_model(strategy, model)
    row: Dict[str, Any] = {
        "mode": strategy.mode,
        "gpu": gpu.name if strategy.mode != "pd_disagg" else "-",
        "prefill_gpu": prefill_gpu.name if strategy.mode == "pd_disagg" else "-",
        "decode_gpu": decode_gpu.name if strategy.mode == "pd_disagg" else "-",
        "gpus": strategy_total_gpus_for_model(strategy, model),
        "nodes": strategy_total_nodes_for_model(strategy, model),
        "required_gib": round(gb(required), 2),
        "note": strategy.note,
    }
    if strategy.mode == "pd_disagg":
        pd_memory = estimate_pd_memory_bytes(workload, model, strategy)
        prefill_usable = usable_memory_bytes(prefill_gpu, workload)
        decode_usable = usable_memory_bytes(decode_gpu, workload)
        prefill_shortage = max(pd_memory["prefill_required"] - prefill_usable, 0.0)
        decode_shortage = max(pd_memory["decode_required"] - decode_usable, 0.0)
        row.update(
            {
                "prefill_nodes": strategy.prefill_nodes,
                "decode_nodes": strategy.decode_nodes,
                "prefill_tp": strategy.prefill_tp,
                "decode_tp": strategy.decode_tp,
                "prefill_cp": strategy.prefill_cp,
                "decode_cp": strategy.decode_cp,
                "prefill_required_gib": round(gb(pd_memory["prefill_required"]), 2),
                "decode_required_gib": round(gb(pd_memory["decode_required"]), 2),
                "prefill_usable_gib": round(gb(prefill_usable), 2),
                "decode_usable_gib": round(gb(decode_usable), 2),
                "shortage_gib": round(gb(max(prefill_shortage, decode_shortage)), 2),
            }
        )
    else:
        usable = usable_memory_bytes(gpu, workload)
        row.update(
            {
                "tp": output["tp"],
                "pp": output["pp"],
                "dp": output["dp"],
                "ep": output["ep"],
                "cp": output["cp"],
                "usable_gib": round(gb(usable), 2),
                "shortage_gib": round(gb(max(required - usable, 0.0)), 2),
            }
        )
    return row


def recommend_failure_suggestions(workload: Workload, model: ModelSpec, rows: List[Dict[str, Any]]) -> List[str]:
    suggestions = [
        "The planner tried distributed CP candidates; inspect closest_infeasible.cp to see the largest CP that was evaluated.",
    ]
    max_cp = max((int(row.get("cp", 1)) for row in rows if row.get("mode") == "distributed"), default=1)
    if workload.recommend_mode == "distributed" and max_cp >= 8:
        suggestions.append("This workload is KV-cache dominated; try explicit evaluate with higher --cp, more --pp/--dp, or lower --concurrency.")
    if workload.recommend_mode != "pd_disagg" and workload.isl >= 4096 and workload.isl >= 2 * max(workload.osl, 1):
        suggestions.append("For long prefill-heavy traffic, also try --mode pd_disagg so prefill/decode tiers can be sized separately.")
    if workload.kv_dtype != "fp8":
        suggestions.append("Use --kv-dtype fp8 if the serving stack supports fp8 KV cache.")
    suggestions.append("Use larger-memory GPUs, increase nodes, or provide measured calibration data if actual memory is lower than the heuristic.")
    return suggestions



def recommend_strategy(workload: Workload, model: ModelSpec, gpu: GPUSpec, calibration_records: Optional[List[Dict[str, Any]]] = None) -> Dict[str, object]:
    calibration_records = calibration_records or []
    feasible: List[Tuple[Strategy, float, GPUSpec, GPUSpec, GPUSpec]] = []
    infeasible: List[Tuple[Strategy, float, GPUSpec, GPUSpec, GPUSpec]] = []
    for strategy in candidate_strategies(workload, model):
        requested_mode = workload.recommend_mode
        wants_pd = workload.pd_disagg or bool(workload.prefill_gpu or workload.decode_gpu)
        if requested_mode and strategy.mode != requested_mode:
            continue
        if not requested_mode and wants_pd and strategy.mode != "pd_disagg":
            continue
        if not requested_mode and not wants_pd and strategy.mode == "pd_disagg":
            continue
        if strategy.mode == "pd_disagg":
            for prefill_gpu, decode_gpu in pd_gpu_pair_candidates(workload, gpu):
                ok, required = strategy_fits_memory(workload, model, gpu, strategy, prefill_gpu, decode_gpu)
                if ok:
                    feasible.append((strategy, required, gpu, prefill_gpu, decode_gpu))
                else:
                    infeasible.append((strategy, required, gpu, prefill_gpu, decode_gpu))
        else:
            for candidate_gpu in distributed_gpu_candidates(workload, gpu):
                ok, required = strategy_fits_memory(workload, model, candidate_gpu, strategy)
                if ok:
                    feasible.append((strategy, required, candidate_gpu, candidate_gpu, candidate_gpu))
                else:
                    infeasible.append((strategy, required, candidate_gpu, candidate_gpu, candidate_gpu))

    if not feasible:
        infeasible.sort(key=lambda item: item[1] / max(usable_memory_bytes(item[2], workload), 1.0))
        closest = [
            infeasible_candidate_row(workload, model, strategy, required, selected_gpu, prefill_gpu, decode_gpu)
            for strategy, required, selected_gpu, prefill_gpu, decode_gpu in infeasible[:5]
        ]
        return {
            "ok": False,
            "reason": "No feasible strategy fits the requested memory budget.",
            "hint": "Inspect closest_infeasible for attempted CP/PP/DP layouts and the remaining memory shortage.",
            "model": asdict(model),
            "gpu": asdict(gpu),
            "workload": asdict(workload),
            "closest_infeasible": closest,
            "suggestions": recommend_failure_suggestions(workload, model, closest),
        }

    feasible.sort(
        key=lambda item: score_strategy(workload, model, item[0])
        + (
            pd_gpu_affinity_score(workload, item[3], item[4])
            if item[0].mode == "pd_disagg"
            else distributed_gpu_affinity_score(workload, item[2])
        )
    )
    best, required, selected_gpu, prefill_gpu, decode_gpu = feasible[0]
    network = estimate_bandwidth(workload, best, model)
    compute = (
        pd_compute_summary(workload, model, best, prefill_gpu, decode_gpu)
        if best.mode == "pd_disagg"
        else distributed_compute_summary(workload, model, best, selected_gpu)
    )
    calibration = calibration_summary(
        calibration_records,
        calibration_expected(workload, model, best, selected_gpu, prefill_gpu, decode_gpu),
    )
    result = {
        "ok": True,
        "model": asdict(model),
        "gpu": {} if best.mode == "pd_disagg" and not workload.gpu else asdict(selected_gpu),
        "workload": asdict(workload),
                "recommended_strategy": strategy_output_for_model(best, model),
                "estimated_required_memory_per_gpu_gib": round(gb(required), 2),
        "network": network,
        "compute": compute,
        "calibration": calibration,
        "alternatives": [strategy_output_for_model(item[0], model) for item in feasible[1:4]],
    }
    result["memory_breakdown"] = [
        distributed_memory_breakdown(workload, model, best, selected_gpu)
    ]
    result["estimated_total_memory_gib"] = total_memory_gib_from_breakdown(result["memory_breakdown"])
    if workload.show_topology_detail:
        result["topology_detail"] = topology_detail_rows_for_recommend(result)
    if best.mode == "pd_disagg":
        verdict = pd_verdict(workload, model, best, prefill_gpu, decode_gpu, network)
        result["memory_breakdown"] = pd_memory_breakdown_rows(workload, model, best, prefill_gpu, decode_gpu)
        result["estimated_total_memory_gib"] = total_memory_gib_from_breakdown(result["memory_breakdown"])
        result.update(
            {
                "prefill_gpu": asdict(prefill_gpu),
                "decode_gpu": asdict(decode_gpu),
                "prefill_gpus": best.prefill_nodes * best.prefill_tp * best.prefill_dp * best.prefill_cp,
                "decode_gpus": best.decode_nodes * best.decode_tp * best.decode_dp * best.decode_cp,
                "estimated_prefill_memory_per_gpu_gib": verdict["prefill_memory_per_gpu_gib"],
                "estimated_decode_memory_per_gpu_gib": verdict["decode_memory_per_gpu_gib"],
                "pd_verdict": verdict,
            }
        )
        if workload.show_topology_detail:
            result["topology_detail"] = topology_detail_rows_for_recommend(result)
    return result



def evaluate_explicit_strategy(
    workload: Workload,
    strategy: Strategy,
    model: ModelSpec,
    gpu: GPUSpec,
    prefill_gpu: Optional[GPUSpec] = None,
    decode_gpu: Optional[GPUSpec] = None,
    calibration_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, object]:
    calibration_records = calibration_records or []
    prefill = prefill_gpu or gpu
    decode = decode_gpu or gpu
    ok, required = strategy_fits_memory(workload, model, gpu, strategy, prefill, decode)
    communication = estimate_bandwidth(workload, strategy, model)
    compute = (
        pd_compute_summary(workload, model, strategy, prefill, decode)
        if strategy.mode == "pd_disagg"
        else distributed_compute_summary(workload, model, strategy, gpu)
    )
    calibration = calibration_summary(
        calibration_records,
        calibration_expected(workload, model, strategy, gpu, prefill, decode),
    )
    result = {
        "fits_memory": ok,
        "model": asdict(model),
        "gpu": asdict(gpu),
        "estimated_required_memory_per_gpu_gib": round(gb(required), 2),
        "strategy": strategy_output_for_model(strategy, model),
        "communication": communication,
        "compute": compute,
        "calibration": calibration,
    }
    result["memory_breakdown"] = (
        pd_memory_breakdown_rows(workload, model, strategy, prefill, decode)
        if strategy.mode == "pd_disagg"
        else [distributed_memory_breakdown(workload, model, strategy, gpu)]
    )
    result["estimated_total_memory_gib"] = total_memory_gib_from_breakdown(result["memory_breakdown"])
    if strategy.mode == "pd_disagg":
        verdict = pd_verdict(workload, model, strategy, prefill, decode, communication)
        result.update(
            {
                "prefill_gpu": asdict(prefill),
                "decode_gpu": asdict(decode),
                "estimated_prefill_memory_per_gpu_gib": verdict["prefill_memory_per_gpu_gib"],
                "estimated_decode_memory_per_gpu_gib": verdict["decode_memory_per_gpu_gib"],
                "pd_verdict": verdict,
            }
        )
    return result



def infer_mode(args: argparse.Namespace) -> str:
    if getattr(args, "mode", None):
        return args.mode
    has_pd_hint = (getattr(args, "prefill_nodes", 0) > 0) or (getattr(args, "decode_nodes", 0) > 0)
    has_dist_hint = any(getattr(args, name, 1) > 1 for name in ("tp", "pp", "dp", "ep", "cp"))
    has_pd_parallel_hint = any(getattr(args, name, 1) > 1 for name in ("prefill_tp", "decode_tp", "prefill_dp", "decode_dp", "prefill_ep", "decode_ep", "prefill_cp", "decode_cp"))
    if has_pd_hint and has_dist_hint:
        raise ValueError(
            "Cannot infer mode because PD fields and distributed fields are mixed. "
            "Use either distributed fields (--tp/--pp/--dp/--ep/--cp) or PD fields "
            "(--prefill-nodes/--decode-nodes with --prefill-tp/--decode-tp, "
            "--prefill-dp/--decode-dp, --prefill-ep/--decode-ep, "
            "--prefill-cp/--decode-cp), but not both. "
            "Use --mode distributed for one global layout, or --mode pd_disagg for separate prefill/decode tiers."
        )
    if has_pd_parallel_hint and has_dist_hint:
        raise ValueError(
            "Cannot infer mode because PD parallel fields and distributed fields are mixed. "
            "In distributed mode use --tp/--pp/--dp/--ep/--cp only. In pd_disagg mode use "
            "--prefill-tp/--decode-tp, --prefill-dp/--decode-dp, "
            "--prefill-ep/--decode-ep, and --prefill-cp/--decode-cp."
        )
    if has_pd_hint or has_pd_parallel_hint:
        return "pd_disagg"
    return "distributed"


def provided_option(argv: Optional[Sequence[str]], option: str) -> bool:
    return bool(argv) and option in argv


def annotate_explicit_parallel_args(args: argparse.Namespace, argv: Optional[Sequence[str]]) -> None:
    args._explicit_distributed_fields = {
        "tp": provided_option(argv, "--tp"),
        "pp": provided_option(argv, "--pp"),
        "dp": provided_option(argv, "--dp"),
        "ep": provided_option(argv, "--ep"),
        "cp": provided_option(argv, "--cp"),
    }
    args._explicit_pd_fields = {
        "prefill_nodes": provided_option(argv, "--prefill-nodes"),
        "decode_nodes": provided_option(argv, "--decode-nodes"),
        "prefill_tp": provided_option(argv, "--prefill-tp"),
        "decode_tp": provided_option(argv, "--decode-tp"),
        "prefill_dp": provided_option(argv, "--prefill-dp"),
        "decode_dp": provided_option(argv, "--decode-dp"),
        "prefill_ep": provided_option(argv, "--prefill-ep"),
        "decode_ep": provided_option(argv, "--decode-ep"),
        "prefill_cp": provided_option(argv, "--prefill-cp"),
        "decode_cp": provided_option(argv, "--decode-cp"),
    }


def explicit_fields(args: argparse.Namespace, attr: str) -> List[str]:
    return [name for name, used in getattr(args, attr, {}).items() if used]


def validate_parallel_arg_family(args: argparse.Namespace, mode: str) -> None:
    dist_fields = explicit_fields(args, "_explicit_distributed_fields")
    pd_fields = explicit_fields(args, "_explicit_pd_fields")
    if mode == "pd_disagg" and dist_fields:
        raise ValueError(
            "Invalid pd_disagg configuration: distributed fields "
            f"{', '.join('--' + name.replace('_', '-') for name in dist_fields)} cannot be mixed with PD fields. "
            "PD splits prefill and decode into separate tiers, so use tier-specific fields: "
            "--prefill-nodes/--decode-nodes plus --prefill-tp/--decode-tp, "
            "--prefill-dp/--decode-dp, --prefill-ep/--decode-ep, and --prefill-cp/--decode-cp. "
            "Example: --mode pd_disagg --prefill-nodes 1 --decode-nodes 2 "
            "--prefill-tp 8 --decode-tp 8."
        )
    if mode == "distributed" and pd_fields:
        raise ValueError(
            "Invalid distributed configuration: PD fields "
            f"{', '.join('--' + name.replace('_', '-') for name in pd_fields)} cannot be mixed with distributed mode. "
            "Distributed mode uses one global TP/PP/DP/EP/CP layout, so use --tp/--pp/--dp/--ep/--cp only. "
            "Use --mode pd_disagg if you want separate prefill/decode tier settings."
        )



def validate_strategy(strategy: Strategy) -> None:
    if strategy.mode not in {"distributed", "pd_disagg"}:
        raise ValueError(f"Unsupported mode: {strategy.mode}")

    if strategy.mode == "distributed":
        for name in ("tp", "pp", "dp", "ep", "cp"):
            if getattr(strategy, name) < 1:
                raise ValueError(f"{name} must be >= 1 for distributed mode")
        if strategy.prefill_nodes or strategy.decode_nodes:
            raise ValueError("prefill_nodes/decode_nodes must be 0 in distributed mode")
        if any(getattr(strategy, name) != 1 for name in ("prefill_tp", "decode_tp", "prefill_dp", "decode_dp", "prefill_ep", "decode_ep", "prefill_cp", "decode_cp")):
            raise ValueError("prefill_*/decode_* fields must stay at 1 in distributed mode")
        return

    if any(getattr(strategy, name) != 1 for name in ("tp", "pp", "dp", "ep", "cp")):
        raise ValueError(
            "Invalid pd_disagg configuration: --tp/--pp/--dp/--ep/--cp are global "
            "distributed-mode fields, so they are ambiguous when prefill and decode are "
            "separate tiers. In pd_disagg mode, specify each tier explicitly with "
            "--prefill-nodes/--decode-nodes plus --prefill-tp/--decode-tp, "
            "--prefill-dp/--decode-dp, --prefill-ep/--decode-ep, and --prefill-cp/--decode-cp. "
            "For example, replace '--tp 8 --ep 2 --mode pd_disagg' with "
            "'--mode pd_disagg --prefill-nodes 1 --decode-nodes 2 "
            "--prefill-tp 8 --decode-tp 8 --prefill-dp 1 --decode-dp 1 --enable-expert-parallel'. "
            "Use distributed mode if you want one global TP/EP/CP layout."
        )
    if strategy.prefill_nodes < 1 or strategy.decode_nodes < 1:
        raise ValueError(
            "pd_disagg mode requires --prefill-nodes and --decode-nodes. "
            "Use --prefill-tp/--decode-tp instead of --tp, and --prefill-dp/--decode-dp, --prefill-ep/--decode-ep "
            "or --prefill-cp/--decode-cp when needed. Example: --mode pd_disagg "
            "--prefill-nodes 1 --decode-nodes 2 --prefill-tp 8 --decode-tp 8"
        )
    for name in ("prefill_tp", "decode_tp", "prefill_dp", "decode_dp", "prefill_ep", "decode_ep", "prefill_cp", "decode_cp"):
        if getattr(strategy, name) < 1:
            raise ValueError(f"{name} must be >= 1 for pd_disagg mode")



def build_strategy_from_args(args: argparse.Namespace) -> Strategy:
    mode = infer_mode(args)
    validate_parallel_arg_family(args, mode)
    strategy = Strategy(
        mode=mode,
        tp=args.tp,
        pp=args.pp,
        dp=args.dp,
        ep=args.ep,
        cp=args.cp,
        enable_expert_parallel=getattr(args, "enable_expert_parallel", False),
        prefill_nodes=args.prefill_nodes,
        decode_nodes=args.decode_nodes,
        prefill_tp=args.prefill_tp,
        decode_tp=args.decode_tp,
        prefill_dp=args.prefill_dp,
        decode_dp=args.decode_dp,
        prefill_ep=args.prefill_ep,
        decode_ep=args.decode_ep,
        prefill_cp=args.prefill_cp,
        decode_cp=args.decode_cp,
        gpus_per_node=args.gpus_per_node,
    )
    validate_strategy(strategy)
    return strategy


def validate_strategy_for_model(strategy: Strategy, model: ModelSpec) -> None:
    if strategy.mode == "distributed" and model.is_moe:
        if strategy.enable_expert_parallel and strategy.ep not in {1, strategy.tp * strategy.dp}:
            raise ValueError(
                "Invalid distributed MoE EP setting: with --enable-expert-parallel, "
                "vLLM-style EP size is derived as TP*DP. Leave --ep unset, or set "
                f"--ep {strategy.tp * strategy.dp} to document the expected value."
            )
        if not strategy.enable_expert_parallel and strategy.ep != 1:
            raise ValueError("Use --enable-expert-parallel for MoE EP; without it, --ep must stay 1")
        return
    if strategy.mode == "distributed" and strategy.ep != 1:
        raise ValueError("ep is only meaningful for MoE models; dense models use ep=1")
    if strategy.mode == "pd_disagg" and model.is_moe:
        expected_prefill_ep = pd_effective_prefill_ep(model, strategy)
        expected_decode_ep = pd_effective_decode_ep(model, strategy)
        if strategy.enable_expert_parallel:
            if strategy.prefill_ep not in {1, expected_prefill_ep} or strategy.decode_ep not in {1, expected_decode_ep}:
                raise ValueError(
                    "Invalid pd_disagg MoE EP setting: with --enable-expert-parallel, "
                    "vLLM-style tier EP sizes are derived as prefill_tp*prefill_dp and "
                    "decode_tp*decode_dp. Leave --prefill-ep/--decode-ep unset, or set "
                    f"--prefill-ep {expected_prefill_ep} --decode-ep {expected_decode_ep}."
                )
        elif strategy.prefill_ep != 1 or strategy.decode_ep != 1:
            raise ValueError("Use --enable-expert-parallel for MoE PD EP; without it, --prefill-ep/--decode-ep must stay 1")
    if strategy.mode == "pd_disagg" and not model.is_moe and (strategy.prefill_ep != 1 or strategy.decode_ep != 1):
        raise ValueError("prefill_ep/decode_ep are only meaningful for MoE models; use 1 for dense models")



def format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)



def render_table(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> str:
    if not rows:
        return "(empty)"
    if columns is None:
        ordered: List[str] = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    ordered.append(key)
        columns = ordered
    widths = {col: len(col) for col in columns}
    for row in rows:
        for col in columns:
            widths[col] = max(widths[col], len(format_value(row.get(col))))
    header = " | ".join(col.ljust(widths[col]) for col in columns)
    sep = "-+-".join("-" * widths[col] for col in columns)
    body = [" | ".join(format_value(row.get(col)).ljust(widths[col]) for col in columns) for row in rows]
    return "\n".join([header, sep, *body])


def render_compact_table(sections: List[Tuple[str, List[Dict[str, Any]]]]) -> str:
    output: List[str] = []
    for title, rows in sections:
        if not rows:
            continue
        if output:
            output.append("")
        output.append(title)
        output.append(render_table(rows))
    return "\n".join(output) if output else "(empty)"


def append_distributed_traffic_rows(rows: List[Dict[str, Any]], communication: Dict[str, Any]) -> None:
    for item in communication.get("parallelism_traffic", []):
        if not item.get("enabled"):
            continue
        bandwidth = item.get("bandwidth") or {}
        rows.append(
            {
                "bandwidth_scope": item["parallelism"],
                "traffic_gib": item["traffic_gib"],
                "bandwidth_gbps": bandwidth.get("raw_bandwidth_gbps", "-"),
                "minimum_link": bandwidth.get("minimum_link", "-"),
                "recommended_network": bandwidth.get("recommended_network", "-"),
                "topology": bandwidth.get("topology", "-"),
                "note": item.get("note", ""),
            }
        )


def compact_network_row(scope: str, network: Dict[str, Any], traffic_gib: Any = "-") -> Dict[str, Any]:
    return {
        "scope": scope,
        "total_gib": traffic_gib,
        "bw_gbps": network.get("raw_bandwidth_gbps", "-"),
        "min_link": network.get("minimum_link", "-"),
        "recommended": network.get("recommended_network", "-"),
    }


def append_compact_pd_verdict_rows(rows: List[Dict[str, Any]], verdict: Dict[str, Any]) -> None:
    rows.append({"item": "level", "value": verdict["level"]})
    rows.append({"item": "reasonable", "value": verdict["reasonable"]})
    rows.append({"item": "prefill_mem_gib", "value": verdict["prefill_memory_per_gpu_gib"]})
    rows.append({"item": "decode_mem_gib", "value": verdict["decode_memory_per_gpu_gib"]})
    for idx, reason in enumerate(verdict["reasons"], start=1):
        rows.append({"item": f"reason_{idx}", "value": reason})


def append_compute_rows(rows: List[Dict[str, Any]], compute: Dict[str, Any]) -> None:
    if not compute:
        return
    if compute["type"] == "pd_disagg":
        rows.append({"item": "prefill_tflop", "value": compute["prefill_compute_tflop"]})
        rows.append({"item": "decode_tflop", "value": compute["decode_compute_tflop"]})
        rows.append({"item": "prefill_seconds_est", "value": compute["estimated_prefill_compute_seconds"]})
        rows.append({"item": "decode_seconds_est", "value": compute["estimated_decode_compute_seconds"]})
        rows.append({"item": "prefill_capability", "value": compute["prefill_capability_source"]})
        rows.append({"item": "decode_capability", "value": compute["decode_capability_source"]})
    else:
        rows.append({"item": "total_tflop", "value": compute["total_compute_tflop"]})
        rows.append({"item": "seconds_est", "value": compute["estimated_compute_seconds"]})
        rows.append({"item": "capability", "value": compute["capability_source"]})
    rows.append({"item": "dtype", "value": compute["dtype"]})
    rows.append({"item": "note", "value": compute["note"]})


def append_calibration_rows(rows: List[Dict[str, Any]], calibration: Dict[str, Any]) -> None:
    if not calibration:
        return
    rows.append({"item": "match", "value": calibration.get("match", "none")})
    if "reason" in calibration:
        rows.append({"item": "reason", "value": calibration["reason"]})
    record = calibration.get("record")
    if isinstance(record, dict):
        for key in (
            "measured_prefill_tokens_per_second",
            "measured_decode_tokens_per_second",
            "measured_end_to_end_tokens_per_second",
            "measured_ttft_seconds",
            "measured_tpot_ms",
            "measured_peak_memory_gib",
            "measured_kv_transfer_gbps",
            "measured_tp_gbps",
            "measured_ep_gbps",
            "measured_cp_gbps",
        ):
            if key in record:
                rows.append({"item": key, "value": record[key]})


def append_pd_traffic_rows(rows: List[Dict[str, Any]], communication: Dict[str, Any]) -> None:
    for item in communication.get("parallelism_traffic", []):
        if item["total_traffic_gib"] <= 0:
            continue
        bandwidth = item.get("bandwidth") or {}
        rows.append(
            {
                "bandwidth_scope": item["scope"],
                "traffic_gib": item["total_traffic_gib"],
                "bandwidth_gbps": bandwidth.get("raw_bandwidth_gbps", "-"),
                "minimum_link": bandwidth.get("minimum_link", "-"),
                "recommended_network": bandwidth.get("recommended_network", "-"),
                "topology": bandwidth.get("topology", "-"),
                "note": item.get("note", ""),
            }
        )


def format_id_range(start: int, count: int) -> str:
    if count <= 0:
        return "-"
    if count == 1:
        return str(start)
    return f"{start}-{start + count - 1}"


def topology_rows_for_recommend(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    strategy = result["recommended_strategy"]
    gpn = max(int(strategy.get("gpus_per_node", 8)), 1)
    if strategy["mode"] == "pd_disagg":
        prefill_nodes = int(strategy["prefill_nodes"])
        decode_nodes = int(strategy["decode_nodes"])
        prefill_gpus = int(result.get("prefill_gpus", prefill_nodes * strategy.get("prefill_tp", 1)))
        decode_gpus = int(result.get("decode_gpus", decode_nodes * strategy.get("decode_tp", 1)))
        return [
            {
                "unit": "prefill_tier",
                "nodes": format_id_range(0, prefill_nodes),
                "gpus": format_id_range(0, prefill_gpus),
                "tp": strategy["prefill_tp"],
                "pp": "-",
                "dp": strategy["prefill_dp"],
                "ep": strategy["prefill_ep"],
                "cp": strategy["prefill_cp"],
                "layout": f"{prefill_nodes} node(s), {prefill_gpus} GPU(s)",
            },
            {
                "unit": "decode_tier",
                "nodes": format_id_range(prefill_nodes, decode_nodes),
                "gpus": format_id_range(prefill_gpus, decode_gpus),
                "tp": strategy["decode_tp"],
                "pp": "-",
                "dp": strategy["decode_dp"],
                "ep": strategy["decode_ep"],
                "cp": strategy["decode_cp"],
                "layout": f"{decode_nodes} node(s), {decode_gpus} GPU(s)",
            },
        ]

    tp = int(strategy["tp"])
    pp = int(strategy["pp"])
    dp = int(strategy["dp"])
    ep = int(strategy["ep"])
    cp = int(strategy["cp"])
    stage_gpus = max(tp * cp, 1)
    stage_nodes = math.ceil(stage_gpus / gpn)
    replica_gpus = stage_gpus * pp
    replica_nodes = stage_nodes * pp
    rows: List[Dict[str, Any]] = []
    for dp_idx in range(dp):
        replica_gpu_start = dp_idx * replica_gpus
        replica_node_start = dp_idx * replica_nodes
        rows.append(
            {
                "unit": "dp_replica",
                "dp": dp_idx,
                "pp": "-",
                "nodes": format_id_range(replica_node_start, replica_nodes),
                "gpus": format_id_range(replica_gpu_start, replica_gpus),
                "tp": "-",
                "ep": ep if ep > 1 else "-",
                "cp": "-",
                "layout": "one serving replica",
            }
        )
        for pp_idx in range(pp):
            gpu_start = replica_gpu_start + pp_idx * stage_gpus
            node_start = replica_node_start + pp_idx * stage_nodes
            rows.append(
                {
                    "unit": "pp_stage",
                    "dp": dp_idx,
                    "pp": pp_idx,
                    "nodes": format_id_range(node_start, stage_nodes),
                    "gpus": format_id_range(gpu_start, stage_gpus),
                    "tp": tp,
                    "ep": ep if ep > 1 else "-",
                    "cp": cp,
                    "layout": f"{cp} CP shard(s) x TP{tp}",
                }
            )
    return rows


def communication_topology_rows_for_recommend(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    strategy = result["recommended_strategy"]
    if strategy["mode"] == "pd_disagg":
        return [
            {
                "scope": "P->D_KV",
                "placement": "prefill tier -> decode tier",
                "relation": "KV cache transfer over RDMA fabric",
            },
            {
                "scope": "prefill_TP",
                "placement": "inside each prefill tier group",
                "relation": "tensor-parallel collectives; prefer intra-node fabric",
            },
            {
                "scope": "decode_TP",
                "placement": "inside each decode tier group",
                "relation": "tensor-parallel collectives; prefer intra-node fabric",
            },
            {
                "scope": "EP",
                "placement": "within tier TPxDP group when enabled",
                "relation": "MoE expert dispatch/combine; vLLM EP is derived from TPxDP",
            },
            {
                "scope": "CP",
                "placement": "within tier TPxDPxCP group when cp>1",
                "relation": "context-parallel attention exchange; RDMA if cross-node",
            },
        ]

    tp = int(strategy["tp"])
    pp = int(strategy["pp"])
    dp = int(strategy["dp"])
    ep = int(strategy["ep"])
    cp = int(strategy["cp"])
    return [
        {
            "scope": "TP",
            "placement": "inside each CP shard",
            "relation": "tensor-parallel collectives; keep TP ranks on same node when possible",
        },
        {
            "scope": "CP",
            "placement": "inside each PP stage",
            "relation": "context shards exchange attention/KV data; RDMA if TPxCP crosses nodes" if cp > 1 else "disabled",
        },
        {
            "scope": "PP",
            "placement": "between adjacent PP stages",
            "relation": "activation transfer stage-to-stage" if pp > 1 else "disabled",
        },
        {
            "scope": "DP",
            "placement": "between DP replicas",
            "relation": "serving replicas usually handle independent requests" if dp > 1 else "single replica",
        },
        {
            "scope": "EP",
            "placement": "within TPxDP group for MoE when enabled",
            "relation": f"expert dispatch/combine; effective EP={ep}" if ep > 1 else "disabled",
        },
    ]


def topology_detail_rows_for_recommend(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    strategy = result["recommended_strategy"]
    gpn = max(int(strategy.get("gpus_per_node", 8)), 1)
    if strategy["mode"] == "pd_disagg":
        prefill_nodes = int(strategy["prefill_nodes"])
        decode_nodes = int(strategy["decode_nodes"])
        prefill_gpus = int(result.get("prefill_gpus", prefill_nodes * int(strategy["prefill_tp"])))
        decode_gpus = int(result.get("decode_gpus", decode_nodes * int(strategy["decode_tp"])))
        rows = [
            {
                "item": "layout",
                "detail": f"{prefill_nodes + decode_nodes} nodes, {prefill_gpus + decode_gpus} GPUs, {gpn} GPUs per node.",
            },
            {
                "item": "prefill",
                "detail": f"Prefill tier uses node {format_id_range(0, prefill_nodes)} / GPU {format_id_range(0, prefill_gpus)}.",
            },
            {
                "item": "decode",
                "detail": f"Decode tier uses node {format_id_range(prefill_nodes, decode_nodes)} / GPU {format_id_range(prefill_gpus, decode_gpus)}.",
            },
            {
                "item": "prefill_parallel",
                "detail": f"Prefill tier uses TP={strategy['prefill_tp']}, DP={strategy['prefill_dp']}, EP={strategy['prefill_ep']}, CP={strategy['prefill_cp']}.",
            },
            {
                "item": "decode_parallel",
                "detail": f"Decode tier uses TP={strategy['decode_tp']}, DP={strategy['decode_dp']}, EP={strategy['decode_ep']}, CP={strategy['decode_cp']}.",
            },
            {
                "item": "pd_comm",
                "detail": "Prefill sends KV cache to decode over RDMA; use traffic kv_per_p_to_d_path to size the fabric.",
            },
            {
                "item": "tier_comm",
                "detail": "Within each tier, TP uses tensor collectives, CP exchanges attention context when enabled, and EP routes MoE experts when enabled.",
            },
        ]
        return rows

    tp = int(strategy["tp"])
    pp = int(strategy["pp"])
    dp = int(strategy["dp"])
    ep = int(strategy["ep"])
    cp = int(strategy["cp"])
    nodes = strategy_total_nodes(strategy, result["model"])
    gpus = strategy_total_gpus(strategy, result["model"])
    stage_gpus = max(tp * cp, 1)
    stage_nodes = math.ceil(stage_gpus / gpn)
    replica_gpus = stage_gpus * pp
    replica_nodes = stage_nodes * pp
    rows = [
        {"item": "layout", "detail": f"{nodes} nodes, {gpus} GPUs, {gpn} GPUs per node."},
        {
            "item": "dp",
            "detail": f"Split into {dp} DP replica(s); each replica uses {replica_nodes} node(s) / {replica_gpus} GPU(s).",
        },
        {
            "item": "stage",
            "detail": f"Each DP replica has {pp} PP stage(s); each stage uses {stage_nodes} node(s) / {stage_gpus} GPU(s).",
        },
        {
            "item": "stage_layout",
            "detail": f"Inside each PP stage, context is split into CP={cp} shard(s); each context shard uses TP={tp} GPU(s).",
        },
    ]
    for dp_idx in range(dp):
        stage_descriptions = []
        replica_gpu_start = dp_idx * replica_gpus
        replica_node_start = dp_idx * replica_nodes
        for pp_idx in range(pp):
            gpu_start = replica_gpu_start + pp_idx * stage_gpus
            node_start = replica_node_start + pp_idx * stage_nodes
            stage_descriptions.append(
                f"PP{pp_idx}: node {format_id_range(node_start, stage_nodes)} / GPU {format_id_range(gpu_start, stage_gpus)}"
            )
        rows.append({"item": f"replica_{dp_idx}", "detail": "; ".join(stage_descriptions) + "."})
    rows.extend(
        [
            {
                "item": "tp_comm",
                "detail": "TP communication happens inside each CP shard; prefer same node / NVLink / PCIe.",
            },
            {
                "item": "cp_comm",
                "detail": "CP communication happens across context shards inside each PP stage; use RDMA when a stage crosses nodes.",
            },
            {
                "item": "pp_comm",
                "detail": "PP communication transfers activations between adjacent pipeline stages.",
            },
            {
                "item": "dp_comm",
                "detail": "DP replicas usually serve independent requests in inference; per-token communication is usually low.",
            },
            {
                "item": "ep_comm",
                "detail": f"EP effective size is {ep}; MoE expert dispatch/combine traffic appears only when expert parallel is enabled.",
            },
        ]
    )
    return rows


def summarize_result_as_compact_table(result: Dict[str, Any]) -> str:
    summary_rows: List[Dict[str, Any]] = []
    traffic_rows: List[Dict[str, Any]] = []
    note_rows: List[Dict[str, Any]] = []
    verdict_rows: List[Dict[str, Any]] = []
    compute_rows: List[Dict[str, Any]] = []
    calibration_rows: List[Dict[str, Any]] = []
    parallelism_rows: List[Dict[str, Any]] = []
    memory_rows: List[Dict[str, Any]] = []
    topology_rows: List[Dict[str, Any]] = []
    communication_topology_rows: List[Dict[str, Any]] = []
    topology_detail_rows: List[Dict[str, Any]] = []

    if "recommended_strategy" in result:
        strategy = result["recommended_strategy"]
        network = result["network"]
        summary_row = {
            "kind": "recommend",
            "model": result["model"]["name"],
            "mode": strategy["mode"],
            "nodes": strategy_total_nodes(strategy, result["model"]),
            "gpus": strategy_total_gpus(strategy, result["model"]),
            "memory_total_gib": result.get("estimated_total_memory_gib", "-"),
            "strategy": strategy.get("note", ""),
        }
        summary_rows.append(summary_row)
        if strategy["mode"] == "pd_disagg":
            parallelism_rows.extend(
                [
                    {
                        "tier": "prefill",
                        "gpu": result.get("prefill_gpu", {}).get("name", "-"),
                        "nodes": strategy.get("prefill_nodes", "-"),
                        "gpus": result.get("prefill_gpus", "-"),
                        "tp": strategy.get("prefill_tp", "-"),
                        "pp": "-",
                        "dp": strategy.get("prefill_dp", "-"),
                        "ep": strategy.get("prefill_ep", "-"),
                        "cp": strategy.get("prefill_cp", "-"),
                    },
                    {
                        "tier": "decode",
                        "gpu": result.get("decode_gpu", {}).get("name", "-"),
                        "nodes": strategy.get("decode_nodes", "-"),
                        "gpus": result.get("decode_gpus", "-"),
                        "tp": strategy.get("decode_tp", "-"),
                        "pp": "-",
                        "dp": strategy.get("decode_dp", "-"),
                        "ep": strategy.get("decode_ep", "-"),
                        "cp": strategy.get("decode_cp", "-"),
                    },
                ]
            )
        else:
            parallelism_rows.append(
                {
                    "tier": "global",
                    "gpu": result["gpu"]["name"] if result.get("gpu", {}).get("name") else "-",
                    "nodes": strategy_total_nodes(strategy, result["model"]),
                    "gpus": strategy_total_gpus(strategy, result["model"]),
                    "tp": strategy.get("tp", "-"),
                    "pp": strategy.get("pp", "-"),
                    "dp": strategy.get("dp", "-"),
                    "ep": strategy.get("ep", "-"),
                    "cp": strategy.get("cp", "-"),
                }
            )
        if network["type"] == "pd_disagg":
            for item in network.get("parallelism_traffic", []):
                if item["total_traffic_gib"] <= 0:
                    continue
                traffic_rows.append(compact_network_row(item["scope"], item.get("bandwidth") or {}, item["total_traffic_gib"]))
                note_rows.append({"scope": item["scope"], "note": item.get("note", "")})
            if "pd_verdict" in result:
                append_compact_pd_verdict_rows(verdict_rows, result["pd_verdict"])
        else:
            for item in network.get("parallelism_traffic", []):
                if not item.get("enabled"):
                    continue
                traffic_rows.append(compact_network_row(item["parallelism"], item.get("bandwidth") or {}, item["traffic_gib"]))
                note_rows.append({"scope": item["parallelism"], "note": item.get("note", "")})
        append_compute_rows(compute_rows, result.get("compute", {}))
        append_calibration_rows(calibration_rows, result.get("calibration", {}))
        memory_rows = result.get("memory_breakdown", [])
        topology_rows = topology_rows_for_recommend(result)
        communication_topology_rows = communication_topology_rows_for_recommend(result)
        if result.get("workload", {}).get("show_topology_detail"):
            topology_detail_rows = topology_detail_rows_for_recommend(result)
        return render_compact_table([("summary", summary_rows), ("memory", memory_rows), ("parallelism", parallelism_rows), ("compute", compute_rows), ("calibration", calibration_rows), ("traffic", traffic_rows), ("pd_verdict", verdict_rows), ("notes", note_rows), ("topology", topology_rows), ("communication_topology", communication_topology_rows), ("topology_detail", topology_detail_rows)])

    if "strategy" in result and "fits_memory" in result:
        strategy = result["strategy"]
        communication = result["communication"]
        summary_rows.append(
            {
                "kind": "evaluate",
                "model": result["model"]["name"],
                "mode": strategy["mode"],
                "fits": result["fits_memory"],
                "nodes": strategy_total_nodes(strategy, result["model"]),
                "gpus": strategy_total_gpus(strategy, result["model"]),
                "memory_total_gib": result.get("estimated_total_memory_gib", "-"),
            }
        )
        if strategy["mode"] == "pd_disagg":
            parallelism_rows.extend(
                [
                    {
                        "tier": "prefill",
                        "gpu": result.get("prefill_gpu", {}).get("name", "-"),
                        "nodes": strategy.get("prefill_nodes", "-"),
                        "gpus": strategy.get("prefill_nodes", 0) * strategy.get("prefill_tp", 1) * strategy.get("prefill_dp", 1) * strategy.get("prefill_cp", 1),
                        "tp": strategy.get("prefill_tp", "-"),
                        "pp": "-",
                        "dp": strategy.get("prefill_dp", "-"),
                        "ep": strategy.get("prefill_ep", "-"),
                        "cp": strategy.get("prefill_cp", "-"),
                    },
                    {
                        "tier": "decode",
                        "gpu": result.get("decode_gpu", {}).get("name", "-"),
                        "nodes": strategy.get("decode_nodes", "-"),
                        "gpus": strategy.get("decode_nodes", 0) * strategy.get("decode_tp", 1) * strategy.get("decode_dp", 1) * strategy.get("decode_cp", 1),
                        "tp": strategy.get("decode_tp", "-"),
                        "pp": "-",
                        "dp": strategy.get("decode_dp", "-"),
                        "ep": strategy.get("decode_ep", "-"),
                        "cp": strategy.get("decode_cp", "-"),
                    },
                ]
            )
        else:
            parallelism_rows.append(
                {
                    "tier": "global",
                    "gpu": result["gpu"]["name"] if result.get("gpu", {}).get("name") else "-",
                    "nodes": strategy_total_nodes(strategy, result["model"]),
                    "gpus": strategy_total_gpus(strategy, result["model"]),
                    "tp": strategy.get("tp", "-"),
                    "pp": strategy.get("pp", "-"),
                    "dp": strategy.get("dp", "-"),
                    "ep": strategy.get("ep", "-"),
                    "cp": strategy.get("cp", "-"),
                }
            )
        if communication["type"] == "pd_disagg":
            for item in communication.get("parallelism_traffic", []):
                if item["total_traffic_gib"] <= 0:
                    continue
                traffic_rows.append(compact_network_row(item["scope"], item.get("bandwidth") or {}, item["total_traffic_gib"]))
                note_rows.append({"scope": item["scope"], "note": item.get("note", "")})
            if "pd_verdict" in result:
                append_compact_pd_verdict_rows(verdict_rows, result["pd_verdict"])
        else:
            for item in communication.get("parallelism_traffic", []):
                if not item.get("enabled"):
                    continue
                traffic_rows.append(compact_network_row(item["parallelism"], item.get("bandwidth") or {}, item["traffic_gib"]))
                note_rows.append({"scope": item["parallelism"], "note": item.get("note", "")})
        append_compute_rows(compute_rows, result.get("compute", {}))
        append_calibration_rows(calibration_rows, result.get("calibration", {}))
        memory_rows = result.get("memory_breakdown", [])
        return render_compact_table([("summary", summary_rows), ("memory", memory_rows), ("parallelism", parallelism_rows), ("compute", compute_rows), ("calibration", calibration_rows), ("traffic", traffic_rows), ("pd_verdict", verdict_rows), ("notes", note_rows)])

    if result.get("ok") is False:
        failure_rows = [
            {
                "ok": False,
                "reason": result.get("reason", result.get("error", "unknown")),
                "hint": result.get("hint", "-"),
            }
        ]
        suggestion_rows = [{"suggestion": item} for item in result.get("suggestions", [])]
        return render_compact_table(
            [
                ("summary", failure_rows),
                ("closest_infeasible", result.get("closest_infeasible", [])),
                ("suggestions", suggestion_rows),
            ]
        )

    return render_table([{"ok": False, "reason": result.get("reason", result.get("error", "unknown"))}])



def summarize_result_as_table(result: Dict[str, Any]) -> str:
    rows: List[Dict[str, Any]] = []

    if "recommended_strategy" in result:
        strategy = result["recommended_strategy"]
        network = result["network"]
        rows.append(
            {
                "kind": "recommend",
                "model": result["model"]["name"],
                "gpu": result["gpu"]["name"] if result.get("gpu", {}).get("name") else "-",
                "mode": strategy["mode"],
                "total_gpus": strategy_total_gpus(strategy, result["model"]),
                "total_nodes": strategy_total_nodes(strategy, result["model"]),
                "tp": strategy.get("tp", "-") if strategy["mode"] == "distributed" else "-",
                "pp": strategy.get("pp", "-") if strategy["mode"] == "distributed" else "-",
                "dp": strategy.get("dp", "-") if strategy["mode"] == "distributed" else "-",
                "ep": strategy.get("ep", "-") if strategy["mode"] == "distributed" else "-",
                "cp": strategy.get("cp", "-") if strategy["mode"] == "distributed" else "-",
                "prefill_nodes": strategy.get("prefill_nodes", "-"),
                "decode_nodes": strategy.get("decode_nodes", "-"),
                "prefill_gpus": result.get("prefill_gpus", "-"),
                "decode_gpus": result.get("decode_gpus", "-"),
                "prefill_tp": strategy.get("prefill_tp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "prefill_dp": strategy.get("prefill_dp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "prefill_ep": strategy.get("prefill_ep", "-") if strategy["mode"] == "pd_disagg" else "-",
                "prefill_cp": strategy.get("prefill_cp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "decode_tp": strategy.get("decode_tp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "decode_dp": strategy.get("decode_dp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "decode_ep": strategy.get("decode_ep", "-") if strategy["mode"] == "pd_disagg" else "-",
                "decode_cp": strategy.get("decode_cp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "memory_per_gpu_gib": result["estimated_required_memory_per_gpu_gib"],
                "note": strategy.get("note", ""),
            }
        )
        if network["type"] == "pd_disagg":
            append_pd_traffic_rows(rows, network)
        else:
            pp = network.get("pp_boundary_bandwidth")
            rows.append(
                {
                    "bandwidth_scope": "pp_boundary",
                    "bandwidth_gbps": pp["raw_bandwidth_gbps"] if pp else 0.0,
                    "minimum_link": pp["minimum_link"] if pp else "-",
                    "recommended_network": pp["recommended_network"] if pp else "-",
                    "topology": pp["topology"] if pp else "-",
                }
            )
        return render_table(rows)

    if "strategy" in result and "fits_memory" in result:
        strategy = result["strategy"]
        communication = result["communication"]
        rows.append(
            {
                "kind": "evaluate",
                "model": result["model"]["name"],
                "gpu": result["gpu"]["name"] if result.get("gpu", {}).get("name") else "-",
                "mode": strategy["mode"],
                "fits_memory": result["fits_memory"],
                "total_gpus": strategy_total_gpus(strategy, result["model"]),
                "total_nodes": strategy_total_nodes(strategy, result["model"]),
                "tp": strategy.get("tp", "-") if strategy["mode"] == "distributed" else "-",
                "pp": strategy.get("pp", "-") if strategy["mode"] == "distributed" else "-",
                "dp": strategy.get("dp", "-") if strategy["mode"] == "distributed" else "-",
                "ep": strategy.get("ep", "-") if strategy["mode"] == "distributed" else "-",
                "cp": strategy.get("cp", "-") if strategy["mode"] == "distributed" else "-",
                "prefill_nodes": strategy.get("prefill_nodes", "-"),
                "decode_nodes": strategy.get("decode_nodes", "-"),
                "prefill_gpus": strategy.get("prefill_nodes", 0) * strategy.get("prefill_tp", 1) * strategy.get("prefill_dp", 1) * strategy.get("prefill_cp", 1) if strategy["mode"] == "pd_disagg" else "-",
                "decode_gpus": strategy.get("decode_nodes", 0) * strategy.get("decode_tp", 1) * strategy.get("decode_dp", 1) * strategy.get("decode_cp", 1) if strategy["mode"] == "pd_disagg" else "-",
                "prefill_tp": strategy.get("prefill_tp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "prefill_dp": strategy.get("prefill_dp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "prefill_ep": strategy.get("prefill_ep", "-") if strategy["mode"] == "pd_disagg" else "-",
                "prefill_cp": strategy.get("prefill_cp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "decode_tp": strategy.get("decode_tp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "decode_dp": strategy.get("decode_dp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "decode_ep": strategy.get("decode_ep", "-") if strategy["mode"] == "pd_disagg" else "-",
                "decode_cp": strategy.get("decode_cp", "-") if strategy["mode"] == "pd_disagg" else "-",
                "memory_per_gpu_gib": result["estimated_required_memory_per_gpu_gib"],
            }
        )
        if communication["type"] == "pd_disagg":
            append_pd_traffic_rows(rows, communication)
        else:
            append_distributed_traffic_rows(rows, communication)
        return render_table(rows)

    if result.get("ok") is False:
        rows.append(
            {
                "ok": False,
                "reason": result.get("reason", result.get("error", "unknown")),
                "hint": result.get("hint", "-"),
            }
        )
        for item in result.get("closest_infeasible", []):
            item = dict(item)
            item["kind"] = "closest_infeasible"
            rows.append(item)
        for suggestion in result.get("suggestions", []):
            rows.append({"kind": "suggestion", "suggestion": suggestion})
        return render_table(rows)

    rows.append({"ok": False, "reason": result.get("reason", result.get("error", "unknown"))})
    return render_table(rows)



def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(description="Cluster planner for distributed LLM deployment")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_models_parser = subparsers.add_parser("list-models", help="List built-in model catalog")
    list_models_parser.add_argument("--output-format", default="table", choices=["json", "table", "compact-table"])

    list_gpus_examples = """examples:
  List built-in GPUs:
    python3 tools/cluster_planner.py list-gpus

  List built-in plus custom GPUs:
    python3 tools/cluster_planner.py list-gpus --gpu-catalog-file custom_gpus.json

  Print GPU catalog as JSON:
    python3 tools/cluster_planner.py list-gpus --gpu-catalog-file custom_gpus.json --output-format json
"""

    list_gpus_parser = subparsers.add_parser(
        "list-gpus",
        help="List built-in GPU catalog",
        epilog=list_gpus_examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    list_gpus_parser.add_argument("--output-format", default="table", choices=["json", "table", "compact-table"])
    list_gpus_parser.add_argument("--gpu-catalog-file", default="", help="Optional JSON file with custom GPU specs")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, help="Model name or model alias")
    common.add_argument("--model-config", default="", help="Local config.json path, direct config.json URL, Hugging Face repo id, or Hugging Face page URL")
    common.add_argument("--gpu", default="", help="GPU name or GPU alias. Required for distributed mode; optional fallback for PD recommendation.")
    common.add_argument("--prefill-gpu", default="", help="Optional GPU name/alias for PD prefill tier")
    common.add_argument("--decode-gpu", default="", help="Optional GPU name/alias for PD decode tier")
    common.add_argument("--concurrency", required=True, type=int)
    common.add_argument("--isl", required=True, type=int)
    common.add_argument("--osl", required=True, type=int)
    common.add_argument("--weight-dtype", default="fp8", choices=sorted(DTYPE_SPECS.keys()))
    common.add_argument("--kv-dtype", default="fp8", choices=sorted(DTYPE_SPECS.keys()))
    common.add_argument("--activation-dtype", default="bf16", choices=sorted(DTYPE_SPECS.keys()))
    common.add_argument("--target-prefill-seconds", default=1.0, type=float)
    common.add_argument("--target-pipeline-overlap-seconds", default=1.0, type=float)
    common.add_argument("--memory-utilization", default=0.90, type=float)
    common.add_argument("--gpus-per-node", default=8, type=int)
    common.add_argument("--output-format", default="json", choices=["json", "table", "compact-table"])
    common.add_argument("--calibration-file", default="", help="Optional calibration JSON file with measured records")
    common.add_argument("--gpu-catalog-file", default="", help="Optional JSON file with custom GPU specs")
    common.add_argument("--enable-expert-parallel", action="store_true", help="Enable vLLM-style MoE expert parallelism where EP size is TP*DP")

    recommend_examples = """examples:
  Auto-select GPU for a distributed deployment:
    python3 tools/cluster_planner.py recommend --model qwen3 --mode distributed --concurrency 32 --isl 8192 --osl 2048 --output-format compact-table

  Use a specific GPU for distributed deployment:
    python3 tools/cluster_planner.py recommend --model qwen3 --gpu a800 --mode distributed --concurrency 32 --isl 8192 --osl 2048 --output-format compact-table

  Recommend a higher-concurrency distributed layout with vLLM-style EP:
    python3 tools/cluster_planner.py recommend --model qwen3 --gpu h100 --mode distributed --enable-expert-parallel --concurrency 128 --isl 4096 --osl 1024 --output-format compact-table

  Recommend a long-context distributed layout:
    python3 tools/cluster_planner.py recommend --model deepseek-v3 --gpu h100 --mode distributed --concurrency 64 --isl 32768 --osl 2048 --kv-dtype fp8 --output-format compact-table

  Show detailed GPU/node topology explanation:
    python3 tools/cluster_planner.py recommend --model qwen3 --mode distributed --concurrency 1024 --isl 65536 --osl 4096 --show-topology-detail --output-format compact-table

  Auto-select P/D GPUs for PD disaggregation:
    python3 tools/cluster_planner.py recommend --model qwen3 --mode pd_disagg --concurrency 32 --isl 8192 --osl 2048 --output-format compact-table

  Use explicit P/D GPUs for PD disaggregation:
    python3 tools/cluster_planner.py recommend --model qwen3 --mode pd_disagg --prefill-gpu h100 --decode-gpu h20 --concurrency 32 --isl 8192 --osl 2048 --output-format compact-table

  Backward-compatible PD flag:
    python3 tools/cluster_planner.py recommend --model qwen3 --pd-disagg --prefill-gpu h100 --decode-gpu h20 --concurrency 32 --isl 8192 --osl 2048 --output-format compact-table

  Parse an external Hugging Face config.json:
    python3 tools/cluster_planner.py recommend --model custom --model-config Qwen/Qwen3-235B-A22B --gpu h200 --concurrency 16 --isl 8192 --osl 1024 --output-format compact-table

  Use a custom GPU catalog for distributed recommendation:
    python3 tools/cluster_planner.py recommend --model qwen3 --gpu mygpu --gpu-catalog-file custom_gpus.json --mode distributed --concurrency 32 --isl 8192 --osl 2048 --output-format compact-table

  Use a custom GPU catalog for PD recommendation:
    python3 tools/cluster_planner.py recommend --model qwen3 --mode pd_disagg --prefill-gpu mygpu --decode-gpu h20 --gpu-catalog-file custom_gpus.json --concurrency 32 --isl 8192 --osl 2048 --output-format compact-table
"""

    recommend_parser = subparsers.add_parser(
        "recommend",
        parents=[common],
        help="Recommend a strategy",
        description="Recommend a distributed deployment strategy for a workload.",
        epilog=recommend_examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    recommend_parser.add_argument("--pd-disagg", action="store_true", help="Recommend only prefill/decode disaggregated strategies")
    recommend_parser.add_argument("--mode", choices=["distributed", "pd_disagg"], help="Optional recommendation mode. Defaults to distributed unless PD GPUs are specified.")
    recommend_parser.add_argument("--show-topology-detail", action="store_true", help="Show detailed node/GPU layout and communication explanation for the recommended strategy")

    evaluate_examples = """examples:
  Evaluate a distributed TP-only strategy:
    python3 tools/cluster_planner.py evaluate --model qwen3 --gpu a800 --concurrency 32 --isl 4096 --osl 1024 --tp 8 --output-format compact-table

  Evaluate a distributed TP/PP strategy:
    python3 tools/cluster_planner.py evaluate --model qwen3 --gpu a800 --mode distributed --concurrency 32 --isl 4096 --osl 1024 --tp 8 --pp 2 --output-format compact-table

  Evaluate a distributed TP/PP/DP strategy:
    python3 tools/cluster_planner.py evaluate --model qwen3 --gpu h100 --mode distributed --concurrency 128 --isl 4096 --osl 1024 --tp 8 --pp 2 --dp 2 --output-format compact-table

  Evaluate a distributed MoE TP/EP strategy:
    python3 tools/cluster_planner.py evaluate --model qwen3 --gpu h100 --mode distributed --concurrency 64 --isl 8192 --osl 1024 --tp 4 --dp 2 --enable-expert-parallel --output-format compact-table

  Evaluate a distributed long-context TP/CP strategy:
    python3 tools/cluster_planner.py evaluate --model qwen3 --gpu h100 --mode distributed --concurrency 64 --isl 32768 --osl 1024 --tp 4 --cp 2 --output-format compact-table

  Evaluate PD disaggregation with same GPU type:
    python3 tools/cluster_planner.py evaluate --model qwen3 --gpu a800 --mode pd_disagg --concurrency 32 --isl 8192 --osl 2048 --prefill-nodes 1 --decode-nodes 1 --prefill-tp 8 --decode-tp 8 --output-format compact-table

  Evaluate PD disaggregation with different P/D GPUs:
    python3 tools/cluster_planner.py evaluate --model qwen3 --prefill-gpu h100 --decode-gpu h20 --mode pd_disagg --concurrency 32 --isl 8192 --osl 2048 --prefill-nodes 1 --decode-nodes 1 --prefill-tp 8 --decode-tp 8 --output-format compact-table

  Evaluate PD disaggregation with MoE EP on both tiers:
    python3 tools/cluster_planner.py evaluate --model qwen3 --prefill-gpu h100 --decode-gpu h20 --mode pd_disagg --concurrency 64 --isl 8192 --osl 2048 --prefill-nodes 1 --decode-nodes 2 --prefill-tp 4 --decode-tp 4 --prefill-ep 2 --decode-ep 2 --output-format compact-table

  Do not mix distributed fields with PD mode; use tier-specific fields instead:
    python3 tools/cluster_planner.py evaluate --model qwen3 --mode pd_disagg --concurrency 512 --isl 8192 --osl 4096 --prefill-nodes 1 --decode-nodes 2 --prefill-tp 8 --decode-tp 8 --output-format compact-table

  Evaluate a custom GPU from a catalog:
    python3 tools/cluster_planner.py evaluate --model qwen3 --gpu mygpu --gpu-catalog-file custom_gpus.json --mode distributed --concurrency 32 --isl 8192 --osl 2048 --tp 8 --output-format compact-table

  Evaluate PD with a custom prefill GPU:
    python3 tools/cluster_planner.py evaluate --model qwen3 --prefill-gpu mygpu --decode-gpu h20 --gpu-catalog-file custom_gpus.json --mode pd_disagg --concurrency 32 --isl 8192 --osl 2048 --prefill-nodes 1 --decode-nodes 1 --prefill-tp 8 --decode-tp 8 --output-format compact-table
"""

    eval_parser = subparsers.add_parser(
        "evaluate",
        parents=[common],
        help="Evaluate an explicit strategy",
        description="Evaluate memory and communication estimates for an explicit strategy.",
        epilog=evaluate_examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    eval_parser.add_argument("--mode", choices=["distributed", "pd_disagg"], help="Optional. Inferred when omitted.")
    eval_parser.add_argument("--tp", default=1, type=int)
    eval_parser.add_argument("--pp", default=1, type=int)
    eval_parser.add_argument("--dp", default=1, type=int)
    eval_parser.add_argument("--ep", default=1, type=int, help="Optional expected EP size check for MoE; with --enable-expert-parallel it must equal TP*DP")
    eval_parser.add_argument("--cp", default=1, type=int)
    eval_parser.add_argument("--prefill-nodes", default=0, type=int)
    eval_parser.add_argument("--decode-nodes", default=0, type=int)
    eval_parser.add_argument("--prefill-tp", default=1, type=int)
    eval_parser.add_argument("--decode-tp", default=1, type=int)
    eval_parser.add_argument("--prefill-dp", default=1, type=int)
    eval_parser.add_argument("--decode-dp", default=1, type=int)
    eval_parser.add_argument("--prefill-ep", default=1, type=int)
    eval_parser.add_argument("--decode-ep", default=1, type=int)
    eval_parser.add_argument("--prefill-cp", default=1, type=int)
    eval_parser.add_argument("--decode-cp", default=1, type=int)

    selftest_parser = subparsers.add_parser("selftest", help="Run built-in tests")
    selftest_parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args(argv)
    annotate_explicit_parallel_args(args, raw_argv)
    return args



def build_workload(args: argparse.Namespace, gpu: GPUSpec, model_config_source: str) -> Workload:
    gpn = args.gpus_per_node if args.gpus_per_node > 0 else gpu.default_gpus_per_node
    prefill_gpu = resolve_gpu_spec(args.prefill_gpu).name if args.prefill_gpu else ""
    decode_gpu = resolve_gpu_spec(args.decode_gpu).name if args.decode_gpu else ""
    recommend_mode = getattr(args, "mode", "") or ""
    pd_disagg = bool(getattr(args, "pd_disagg", False) or recommend_mode == "pd_disagg" or prefill_gpu or decode_gpu)
    return Workload(
        model=normalize_key(args.model),
        gpu=gpu.name if args.gpu else "",
        concurrency=args.concurrency,
        isl=args.isl,
        osl=args.osl,
        weight_dtype=args.weight_dtype,
        kv_dtype=args.kv_dtype,
        activation_dtype=args.activation_dtype,
        target_prefill_seconds=args.target_prefill_seconds,
        target_pipeline_overlap_seconds=args.target_pipeline_overlap_seconds,
        memory_utilization=args.memory_utilization,
        gpus_per_node=gpn,
        model_config_source=model_config_source,
        prefill_gpu=prefill_gpu,
        decode_gpu=decode_gpu,
        pd_disagg=pd_disagg,
        recommend_mode=recommend_mode,
        calibration_file=args.calibration_file,
        gpu_catalog_file=args.gpu_catalog_file,
        enable_expert_parallel=args.enable_expert_parallel,
        show_topology_detail=bool(getattr(args, "show_topology_detail", False)),
    )



def emit_result(result: Dict[str, Any], output_format: str) -> None:
    if output_format == "json":
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if output_format == "compact-table":
        print(summarize_result_as_compact_table(result))
        return
    print(summarize_result_as_table(result))


def emit_catalog(rows: List[Dict[str, Any]], output_format: str) -> None:
    if output_format == "json":
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return
    print(render_table(rows))


def list_models_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name in sorted(MODEL_SPECS.keys()):
        model = MODEL_SPECS[name]
        aliases = sorted(alias for alias, target in MODEL_ALIASES.items() if target == name)
        rows.append(
            {
                "model": model.name,
                "aliases": ",".join(aliases) if aliases else "-",
                "family": model.family,
                "moe": model.is_moe,
                "total_params_b": model.total_params_b,
                "active_params_b": model.active_params_b,
                "layers": model.num_layers,
                "kv_heads": model.num_kv_heads,
                "context": model.native_context,
            }
        )
    return rows


def list_gpus_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name in sorted(GPU_SPECS.keys()):
        gpu = GPU_SPECS[name]
        aliases = sorted(alias for alias, target in GPU_ALIASES.items() if target == name)
        rows.append(
            {
                "gpu": gpu.name,
                "aliases": ",".join(aliases) if aliases else "-",
                "memory_gb": gpu.memory_gb,
                "gpus_per_node": gpu.default_gpus_per_node,
                "fabric": gpu.intra_node_fabric,
                "interconnect": gpu.recommended_interconnect,
                "prefill_score": gpu.prefill_score,
                "decode_score": gpu.decode_score,
                "hbm_tbps": gpu.hbm_bandwidth_tbps,
                "fp16_tflops": gpu.fp16_tflops,
                "bf16_tflops": gpu.bf16_tflops,
                "fp8_tflops": gpu.fp8_tflops,
                "int8_tops": gpu.int8_tops,
            }
        )
    return rows



def run_selftests(verbose: bool = False) -> None:
    tests_run = 0

    def check(condition: bool, message: str) -> None:
        nonlocal tests_run
        tests_run += 1
        if not condition:
            raise AssertionError(message)
        if verbose:
            print(f"[ok] {message}")

    model, source = resolve_model_spec("qwen3")
    check(model.name == "qwen3-235b-a22b", "model alias resolves")
    check(source == "qwen3-235b-a22b", "catalog source preserved")

    gpu = resolve_gpu_spec("h20")
    check(gpu.name == "h20-96g", "gpu alias resolves")
    check(any(row["model"] == "qwen3-235b-a22b" for row in list_models_rows()), "model catalog lists qwen3")
    check(any(row["gpu"] == "h20-96g" for row in list_gpus_rows()), "gpu catalog lists h20")
    custom_gpu = parse_gpu_spec_record(
        {
            "name": "mygpu-192g",
            "memory_gb": 192,
            "gpus_per_node": 8,
            "fp16_tflops": 1200,
            "bf16_tflops": 1200,
            "fp8_tflops": 2400,
            "hbm_tbps": 5.0,
        }
    )
    check(custom_gpu.name == "mygpu-192g" and custom_gpu.memory_gb == 192, "custom gpu record parses")
    cal = calibration_summary(
        [
            {
                "model": "qwen3-235b-a22b",
                "mode": "distributed",
                "weight_dtype": "fp8",
                "kv_dtype": "fp8",
                "gpu": "a800-80g",
                "concurrency": 32,
                "isl": 4096,
                "osl": 1024,
                "tp": 8,
                "pp": 1,
                "dp": 1,
                "ep": 1,
                "cp": 1,
            }
        ],
        {
            "model": "qwen3-235b-a22b",
            "family": "qwen3",
            "mode": "distributed",
            "weight_dtype": "fp8",
            "kv_dtype": "fp8",
            "gpu": "a800-80g",
            "concurrency": 32,
            "isl": 4096,
            "osl": 1024,
            "tp": 8,
            "pp": 1,
            "dp": 1,
            "ep": 1,
            "cp": 1,
        },
    )
    check(cal["match"] == "exact", "calibration exact match works")

    hf_source = normalize_hf_config_source("Qwen/Qwen3-235B-A22B")
    check(hf_source == "https://huggingface.co/Qwen/Qwen3-235B-A22B/resolve/main/config.json", "hf repo id resolves to config url")

    hf_url = normalize_hf_config_source("https://huggingface.co/Qwen/Qwen3-235B-A22B")
    check(hf_url == "https://huggingface.co/Qwen/Qwen3-235B-A22B/resolve/main/config.json", "hf page url resolves to config url")

    args = parse_args([
        "recommend",
        "--model", "qwen3",
        "--gpu", "a800",
        "--concurrency", "32",
        "--isl", "4096",
        "--osl", "1024",
        "--output-format", "table",
    ])
    check(args.command == "recommend", "recommend command parses")
    check(args.output_format == "table", "table output parses")

    args = parse_args([
        "recommend",
        "--model", "qwen3",
        "--mode", "pd_disagg",
        "--prefill-gpu", "h100",
        "--decode-gpu", "h20",
        "--concurrency", "32",
        "--isl", "8192",
        "--osl", "2048",
    ])
    pd_workload = build_workload(args, resolve_gpu_spec("h100"), "")
    check(pd_workload.pd_disagg is True, "recommend pd-disagg parses")
    check(pd_workload.recommend_mode == "pd_disagg", "recommend mode pd parses")
    check(pd_workload.gpu == "", "pd recommendation can omit fallback gpu")
    check(pd_workload.prefill_gpu == "h100-80g" and pd_workload.decode_gpu == "h20-96g", "pd gpu aliases resolve")

    args = parse_args([
        "recommend",
        "--model", "qwen3",
        "--gpu", "a800",
        "--mode", "distributed",
        "--concurrency", "32",
        "--isl", "8192",
        "--osl", "2048",
    ])
    dist_workload = build_workload(args, resolve_gpu_spec("a800"), "")
    check(dist_workload.recommend_mode == "distributed", "recommend mode distributed parses")

    args = parse_args([
        "evaluate",
        "--model", "qwen3",
        "--gpu", "a800",
        "--concurrency", "32",
        "--isl", "4096",
        "--osl", "1024",
        "--tp", "8",
        "--pp", "2",
    ])
    strategy = build_strategy_from_args(args)
    check(strategy.mode == "distributed", "distributed mode inferred")

    ep_strategy = Strategy(mode="distributed", tp=2, pp=2, dp=1, ep=1, cp=1, enable_expert_parallel=True, gpus_per_node=8)
    check(strategy_total_gpus_for_model(ep_strategy, model) == 4, "vllm-style distributed ep does not multiply gpus")
    check(strategy_total_nodes_for_model(ep_strategy, model) == 2, "vllm-style distributed ep does not multiply nodes")
    ep_output = strategy_output_for_model(ep_strategy, model)
    check(ep_output["ep"] == 2, "vllm-style distributed ep is tp times dp")
    check(strategy_total_gpus(ep_output) == 4, "serialized vllm-style total_gpus excludes ep")
    check(strategy_total_nodes(ep_output) == 2, "serialized vllm-style total_nodes excludes ep")
    dense_model = MODEL_SPECS["llama3.1-70b"]
    check(strategy_total_gpus(ep_output, asdict(dense_model)) == 4, "dense serialized total_gpus ignores ep")
    try:
        validate_strategy_for_model(Strategy(mode="distributed", tp=2, pp=2, dp=1, ep=4, cp=1, gpus_per_node=8), dense_model)
        raise AssertionError("expected ValueError for dense model ep")
    except ValueError:
        check(True, "dense model ep rejected")

    args = parse_args([
        "evaluate",
        "--model", "qwen3",
        "--gpu", "a800",
        "--concurrency", "32",
        "--isl", "4096",
        "--osl", "1024",
        "--prefill-nodes", "1",
        "--decode-nodes", "3",
        "--prefill-tp", "8",
        "--decode-tp", "8",
    ])
    strategy = build_strategy_from_args(args)
    check(strategy.mode == "pd_disagg", "pd mode inferred")
    check(strategy.decode_nodes == 3 and strategy.decode_tp == 8, "pd parameters preserved")

    try:
        args = parse_args([
            "evaluate",
            "--model", "qwen3",
            "--gpu", "a800",
            "--concurrency", "32",
            "--isl", "4096",
            "--osl", "1024",
            "--tp", "8",
            "--prefill-nodes", "1",
        ])
        build_strategy_from_args(args)
        raise AssertionError("expected ValueError for ambiguous mode")
    except ValueError:
        check(True, "ambiguous mode rejected")

    try:
        args = parse_args([
            "evaluate",
            "--model", "qwen3",
            "--gpu", "a800",
            "--concurrency", "32",
            "--isl", "4096",
            "--osl", "1024",
            "--mode", "pd_disagg",
            "--tp", "8",
            "--prefill-nodes", "1",
            "--decode-nodes", "1",
        ])
        build_strategy_from_args(args)
        raise AssertionError("expected ValueError for distributed args in pd mode")
    except ValueError:
        check(True, "distributed args rejected in pd mode")

    try:
        args = parse_args([
            "evaluate",
            "--model", "qwen3",
            "--gpu", "a800",
            "--concurrency", "32",
            "--isl", "4096",
            "--osl", "1024",
            "--mode", "distributed",
            "--prefill-tp", "8",
        ])
        build_strategy_from_args(args)
        raise AssertionError("expected ValueError for pd args in distributed mode")
    except ValueError:
        check(True, "pd args rejected in distributed mode")

    config = {
        "hidden_size": 4096,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 65536,
        "model_type": "test-transformer",
        "n_routed_experts": 64,
        "total_params_b": 120,
        "active_params_b": 18,
    }
    external = model_spec_from_config(config, "custom-120b-a18b")
    check(external.is_moe is True, "external config infers moe")
    check(external.attention_layers_for_kv == 48, "external config infers attention layers")

    workload = Workload(model="qwen3", gpu="a800-80g", concurrency=32, isl=4096, osl=1024, gpus_per_node=8)
    result = recommend_strategy(workload, model, resolve_gpu_spec("a800"))
    check(result["ok"] is True, "recommend strategy succeeds")
    check(result["recommended_strategy"]["mode"] == "distributed", "recommend defaults to non-pd strategy")
    check(result["gpu"]["name"] == "a800-80g", "recommend uses user gpu when provided")

    auto_gpu_workload = Workload(model="qwen3", gpu="", concurrency=32, isl=4096, osl=1024, gpus_per_node=8)
    auto_gpu_result = recommend_strategy(auto_gpu_workload, model, resolve_gpu_spec("h100"))
    check(auto_gpu_result["ok"] is True and auto_gpu_result["gpu"]["name"] in GPU_SPECS, "recommend auto-selects distributed gpu")

    extreme_ctx_workload = Workload(model="qwen3", gpu="", concurrency=1024, isl=65536, osl=4096, gpus_per_node=8, recommend_mode="distributed")
    extreme_ctx_result = recommend_strategy(extreme_ctx_workload, model, resolve_gpu_spec("h100"))
    check(extreme_ctx_result["ok"] is True, "recommend handles extreme distributed workload")
    check(extreme_ctx_result["recommended_strategy"]["cp"] > 1, "extreme distributed recommendation uses CP")

    pd_workload = Workload(model="qwen3", gpu="a800-80g", concurrency=32, isl=8192, osl=2048, gpus_per_node=8, pd_disagg=True, recommend_mode="pd_disagg")
    pd_result = recommend_strategy(pd_workload, model, resolve_gpu_spec("a800"))
    check(pd_result["ok"] is True and pd_result["recommended_strategy"]["mode"] == "pd_disagg", "recommend pd-disagg opt-in works")
    check("prefill_gpu" in pd_result and "decode_gpu" in pd_result, "pd recommend includes tier gpu choices")

    table = summarize_result_as_table(result)
    check("model" in table and "bandwidth_scope" in table, "recommend table summary renders")
    compact = summarize_result_as_compact_table(result)
    check("topology" in compact and "communication_topology" in compact, "recommend compact topology renders")
    check("memory" in compact and "per_gpu" in compact, "recommend compact memory breakdown renders")
    detail_workload = Workload(
        model="qwen3",
        gpu="a800-80g",
        concurrency=32,
        isl=4096,
        osl=1024,
        gpus_per_node=8,
        show_topology_detail=True,
    )
    detail_result = recommend_strategy(detail_workload, model, resolve_gpu_spec("a800"))
    detail_compact = summarize_result_as_compact_table(detail_result)
    check("topology_detail" in detail_compact and "stage_layout" in detail_compact, "recommend topology detail renders when requested")

    traffic_workload = Workload(model="qwen3", gpu="h20-96g", concurrency=32, isl=65536, osl=4096, gpus_per_node=8)
    traffic = estimate_bandwidth(traffic_workload, Strategy(mode="distributed", tp=8, pp=1, dp=1, cp=1, gpus_per_node=8), model)
    check(traffic["tp_collective_gib"] > 1000, "distributed TP traffic uses activation tensor size without token cap")
    check(traffic["dp_sync_gib"] == 0.0, "inference DP traffic defaults to zero")

    pd_traffic_workload = Workload(model="qwen3", gpu="a800-80g", concurrency=32, isl=8192, osl=2048, gpus_per_node=8)
    pd_traffic_strategy = Strategy(mode="pd_disagg", prefill_nodes=1, decode_nodes=1, prefill_tp=8, decode_tp=8, gpus_per_node=8)
    pd_traffic = estimate_bandwidth(pd_traffic_workload, pd_traffic_strategy, model)
    expected_kv = pd_traffic_workload.concurrency * pd_traffic_workload.isl * model.kv_bytes_per_token(pd_traffic_workload.kv_dtype)
    check(pd_traffic["kv_transfer_total_gib"] == round(gb(expected_kv), 2), "pd kv transfer uses input shape and kv dtype")
    traffic_by_scope = {item["scope"]: item["total_traffic_gib"] for item in pd_traffic["parallelism_traffic"]}
    check(traffic_by_scope["prefill_tp"] > traffic_by_scope["decode_tp"], "pd decode tier traffic uses output tokens rather than prompt plus output tokens")

    eval_result = evaluate_explicit_strategy(
        workload,
        Strategy(mode="pd_disagg", prefill_nodes=2, decode_nodes=2, prefill_tp=8, decode_tp=8, gpus_per_node=8),
        model,
        resolve_gpu_spec("a800"),
    )
    eval_table = summarize_result_as_table(eval_result)
    check("fits_memory" in eval_table and "per_p_to_d_path" in eval_table, "evaluate table summary renders")

    print(json.dumps({"ok": True, "tests_run": tests_run}, indent=2, ensure_ascii=False))



def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
        load_gpu_catalog(getattr(args, "gpu_catalog_file", ""))
        if args.command == "selftest":
            run_selftests(verbose=args.verbose)
            return 0
        if args.command == "list-models":
            emit_catalog(list_models_rows(), args.output_format)
            return 0
        if args.command == "list-gpus":
            emit_catalog(list_gpus_rows(), args.output_format)
            return 0

        fallback_gpu = args.gpu or args.prefill_gpu or args.decode_gpu or "h100"
        gpu = resolve_gpu_spec(fallback_gpu)
        model, model_config_source = resolve_model_spec(args.model, args.model_config)
        workload = build_workload(args, gpu, model_config_source)
        calibration_records = load_calibration_records(workload.calibration_file)

        if args.command == "recommend":
            emit_result(recommend_strategy(workload, model, gpu, calibration_records), args.output_format)
            return 0

        strategy = build_strategy_from_args(args)
        if strategy.mode == "distributed" and not args.gpu:
            raise ValueError("--gpu is required for distributed evaluation")
        if strategy.mode != "pd_disagg" and (workload.prefill_gpu or workload.decode_gpu):
            raise ValueError("--prefill-gpu/--decode-gpu are only supported for pd_disagg mode")
        validate_strategy_for_model(strategy, model)
        prefill_gpu = resolve_gpu_spec(workload.prefill_gpu) if workload.prefill_gpu else gpu
        decode_gpu = resolve_gpu_spec(workload.decode_gpu) if workload.decode_gpu else gpu
        emit_result(evaluate_explicit_strategy(workload, strategy, model, gpu, prefill_gpu, decode_gpu, calibration_records), args.output_format)
        return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
