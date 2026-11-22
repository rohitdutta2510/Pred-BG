"""Budget guidance in vLLM (0.7.2, V0 engine) for the BG checkpoints built on Qwen2 (senfu/DeepSeek-R1-Distill-Qwen-7B-BG,
senfu/DeepSeek-R1-Distill-Qwen-32B-BG) and on Qwen3 (senfu/Qwen3-8B-BG). make_llm picks the class from the
checkpoint's model_type.

Port of the HF implementation in 3rdparty/transformers:
- Qwen2ForCausalLM in models/qwen2/modeling_qwen2.py (Qwen3ForCausalLM in models/qwen3 has the same predictor): the
  predictor (linear + BERT encoder over the hidden states of the current token, 29 for the 7B model, then alpha/lam
  heads giving a Gamma distribution over log(remaining length + 1) for every candidate next token).
- The budget-guided loop in generation/utils.py: the first generated token and every token after a newline are
  guided until </think>; the budget counts down by one per generated token (down to 1); guided probabilities are
  probs * Pr(remaining length <= budget), renormalized.

Here forward() keeps the hidden states the predictor reads, and compute_logits() adds log Pr(remaining length <=
budget) to the logits of the sequences guided at this step, which is the HF update in log space.

Usage:
    import vllm_bg
    llm = vllm_bg.make_llm("senfu/DeepSeek-R1-Distill-Qwen-7B-BG", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    params = vllm_bg.BudgetSamplingParams(temperature=0.0, max_tokens=32768, token_budget=1000)
    # Qwen3: the BG checkpoint's own tokenizer does not load (tokenizer_class NoTruncationTokenizer); use the base one
    llm = vllm_bg.make_llm("senfu/Qwen3-8B-BG", "Qwen/Qwen3-8B")

Guidance starts at the first generated token, so the prompt must already open the thinking with "<think>\n". The R1
distills' chat template ends that way; Qwen3's ends at "<|im_start|>assistant\n", and without "<think>\n" appended
the guided model closes the thinking at once (</think> as the first token).

Only greedy decoding matches HF exactly: HF skips temperature/top-p on guided steps, vLLM applies them.
CUDA graphs are not supported (the hidden states are read outside the graph), so make_llm sets enforce_eager.
"""
from typing import Iterable, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoTokenizer, BertConfig, BertModel
from vllm import LLM, ModelRegistry, SamplingParams
from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen2 import Qwen2Attention, Qwen2ForCausalLM
from vllm.model_executor.sampling_metadata import SamplingMetadata

# vLLM architecture name for each checkpoint model_type
ARCHITECTURES = {"qwen2": "Qwen2BGForCausalLM", "qwen3": "Qwen3BGForCausalLM"}
ARCHITECTURE = ARCHITECTURES["qwen2"]
# Checkpoint weights of the predictor (the rest are the usual Qwen2 weights)
PREDICTOR_PREFIXES = ("encoder.", "cls_token", "alpha_head.", "lam_head.")


class BudgetSamplingParams(SamplingParams):
    """SamplingParams with a thinking token budget. token_budget <= 0 disables budget guidance.

    budget_tokens_used counts thinking tokens already in the prompt, so a request can start mid-thought with the
    budget HF would have left at that point (used by check_vllm_bg.py).
    """
    token_budget: int = -1
    budget_tokens_used: int = 0


class Qwen2BGForCausalLM(Qwen2ForCausalLM):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if get_tensor_model_parallel_world_size() != 1 or get_pp_group().world_size != 1:
            raise NotImplementedError("Budget guidance supports a single GPU only")
        config = vllm_config.model_config.hf_config
        # Same modules and parameter names as the HF model, so the predictor weights load by name
        bert_config = BertConfig()
        self.encoder = nn.Sequential(
            nn.Linear(config.hidden_size, bert_config.hidden_size),
            BertModel(bert_config).encoder,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.alpha_head = nn.Linear(bert_config.hidden_size, config.vocab_size, bias=False)
        self.lam_head = nn.Linear(bert_config.hidden_size, config.vocab_size, bias=False)

        self.tokenizer_config = vllm_config.model_config
        self.newline_ids = None
        self.think_end_ids = None
        # Hidden states and input ids of the last forward pass, read by compute_logits
        self.layer_states = None
        self.input_ids = None
        # seq_id -> [output tokens already scanned for </think>, whether </think> was generated]
        self.thinking_state = {}

    def forward(self, input_ids, positions, kv_caches, attn_metadata, intermediate_tensors=None,
                inputs_embeds=None):
        # Qwen2Model.forward, also keeping the hidden states HF returns with output_hidden_states=True
        model = self.model
        hidden_states = inputs_embeds if inputs_embeds is not None else model.get_input_embeddings(input_ids)
        # The first layer's fused add + norm updates its input in place, so keep a copy of the embeddings
        layer_states = [hidden_states.clone()]
        residual = None
        for i, layer in enumerate(model.layers):
            hidden_states, residual = layer(positions, hidden_states, kv_caches[i], attn_metadata, residual)
            if i < len(model.layers) - 1:
                # vLLM carries the residual stream separately; HF's hidden state after a layer is their sum
                layer_states.append(hidden_states + residual)
        hidden_states, _ = model.norm(hidden_states, residual)
        layer_states.append(hidden_states)
        self.layer_states, self.input_ids = layer_states, input_ids
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor,
                       sampling_metadata: SamplingMetadata) -> Optional[torch.Tensor]:
        logits = super().compute_logits(hidden_states, sampling_metadata)
        layer_states, self.layer_states = self.layer_states, None
        if logits is None or layer_states is None:
            return logits
        if self.newline_ids is None:
            self._load_token_ids()

        # Rows of `logits` whose next token is budget-guided, with their remaining budget
        rows, budgets, last_token_ids = [], [], []
        for seq_group in sampling_metadata.seq_groups:
            params = seq_group.sampling_params
            if getattr(params, "token_budget", -1) <= 0:
                continue
            for seq_id, row in zip(seq_group.seq_ids, seq_group.sample_indices):
                seq_data = seq_group.seq_data[seq_id]
                budget = self._remaining_budget(seq_id, seq_data, params)
                if budget is not None:
                    rows.append(row)
                    budgets.append(budget)
                    last_token_ids.append(seq_data.get_last_token_id())
        if not rows:
            return logits

        device = logits.device
        rows = torch.tensor(rows, device=device)
        token_indices = sampling_metadata.selected_token_indices[rows]
        # The budget state comes from the generated tokens; check they are in step with this batch
        if self.input_ids is not None and self.input_ids[token_indices].tolist() != last_token_ids:
            raise RuntimeError("Budget guidance state is out of step with the model inputs")

        # Predictor, as in HF Qwen2ForCausalLM.forward with apply_budget=True
        states = torch.stack([s[token_indices] for s in layer_states], dim=1)
        states = torch.cat([self.cls_token.expand(len(budgets), -1, -1), states], dim=1)
        encoded = self.encoder(states).last_hidden_state[:, 0]
        alpha = F.softplus(self.alpha_head(encoded).float())
        lam = F.softplus(self.lam_head(encoded).float())

        # As in generation/utils.py: Pr(L <= budget) with log(L + 1) ~ Gamma(alpha, lam) (Gamma.cdf is gammainc),
        # restricted to confident predictions
        budget = torch.tensor(budgets, device=device, dtype=torch.float32)[:, None]
        budget_probs = torch.special.gammainc(alpha, lam * torch.log(budget + 1.0)).clamp(0.0, 1.0)
        expected_length = torch.exp((alpha - 1) / lam) - 1.0
        budget_probs *= (lam >= 10.0) & (alpha > 1.0) & (expected_length >= 0.9)

        logits = logits.float()
        guided_logits = logits[rows]
        # No valid token: HF keeps only the unguided argmax
        no_valid_token = (budget_probs == 0).all(dim=-1)
        if no_valid_token.any():
            fallback = torch.zeros_like(budget_probs).scatter_(1, guided_logits.argmax(dim=-1, keepdim=True), 1.0)
            budget_probs = torch.where(no_valid_token[:, None], fallback, budget_probs)
        # softmax(logits + log p) = probs * p, renormalized
        logits[rows] = guided_logits + torch.log(budget_probs)
        return logits

    def _remaining_budget(self, seq_id, seq_data, params) -> Optional[int]:
        """Remaining thinking budget if this sequence's next token is budget-guided, else None."""
        state = self.thinking_state.setdefault(seq_id, [0, False])
        if state[1]:
            return None
        output = seq_data.output_token_ids_array
        if any(token in self.think_end_ids for token in output[state[0]:]):
            state[1] = True
            return None
        state[0] = len(output)
        if len(output) and output[-1] not in self.newline_ids:
            return None
        return max(params.token_budget - params.budget_tokens_used - len(output), 1)

    def _load_token_ids(self):
        # Tokens whose text contains a newline / </think>, as in GenerationMixin._get_budget_token_masks
        model_config = self.tokenizer_config
        tokenizer = AutoTokenizer.from_pretrained(model_config.tokenizer, revision=model_config.tokenizer_revision,
                                                  trust_remote_code=model_config.trust_remote_code)
        num_tokens = min(len(tokenizer), self.config.vocab_size)
        texts = tokenizer.batch_decode([[i] for i in range(num_tokens)])
        self.newline_ids = {i for i, text in enumerate(texts) if "\n" in text}
        self.think_end_ids = {i for i, text in enumerate(texts) if "</think>" in text}

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        params = dict(self.named_parameters())
        loaded = set()

        def qwen2_weights():
            for name, weight in weights:
                if name.startswith(PREDICTOR_PREFIXES):
                    default_weight_loader(params[name], weight)
                    loaded.add(name)
                else:
                    yield name, weight

        loaded |= super().load_weights(qwen2_weights())
        return loaded


class Qwen3BGAttention(Qwen2Attention):
    """Qwen3 attention on top of vLLM 0.7.2's Qwen2Attention (0.7.2 has no Qwen3 model): no bias on the q/k/v
    projection, and RMSNorm over each head of q and k before RoPE, as in HF's Qwen3Attention and vLLM 0.8's qwen3.py."""

    @classmethod
    def convert(cls, attn: Qwen2Attention, config, quant_config, prefix: str) -> None:
        """Turn a freshly built Qwen2Attention into a Qwen3BGAttention in place (before the weights are loaded)."""
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        if head_dim != attn.head_dim:
            # The Attention layer and RoPE of Qwen2Attention are built for hidden_size // num_heads, and the Attention
            # layer cannot be rebuilt under the same name
            raise NotImplementedError(f"head_dim {head_dim} != hidden_size / num_attention_heads = {attn.head_dim}")
        attn.qkv_proj = QKVParallelLinear(config.hidden_size, attn.head_dim, attn.total_num_heads,
                                          attn.total_num_kv_heads, bias=getattr(config, "attention_bias", False),
                                          quant_config=quant_config, prefix=f"{prefix}.qkv_proj")
        attn.q_norm = RMSNorm(attn.head_dim, eps=config.rms_norm_eps)
        attn.k_norm = RMSNorm(attn.head_dim, eps=config.rms_norm_eps)
        attn.__class__ = cls

    def forward(self, positions, hidden_states, kv_cache, attn_metadata):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # Per-head norm with forward_native, as vLLM 0.8's qwen3.py does
        q = self.q_norm.forward_native(q.view(*q.shape[:-1], -1, self.head_dim)).view(q.shape)
        k = self.k_norm.forward_native(k.view(*k.shape[:-1], -1, self.head_dim)).view(k.shape)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v, kv_cache, attn_metadata)
        output, _ = self.o_proj(attn_output)
        return output


class Qwen3BGForCausalLM(Qwen2BGForCausalLM):
    """Qwen3 BG checkpoints (senfu/Qwen3-8B-BG). Qwen3's decoder differs from Qwen2's only in attention (see
    Qwen3BGAttention); the MLP, norms, weight names and the predictor are the same, so the rest is
    Qwen2BGForCausalLM."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for i, layer in enumerate(self.model.layers):
            Qwen3BGAttention.convert(layer.self_attn, self.config, vllm_config.quant_config,
                                     prefix=f"model.layers.{i}.self_attn")


ModelRegistry.register_model(ARCHITECTURES["qwen2"], Qwen2BGForCausalLM)
ModelRegistry.register_model(ARCHITECTURES["qwen3"], Qwen3BGForCausalLM)


def make_llm(model: str, tokenizer: str, **kwargs) -> LLM:
    """vllm.LLM running `model` (a BG checkpoint) with budget guidance."""
    if envs.VLLM_USE_V1:
        raise RuntimeError("vllm_bg needs vLLM's V0 engine; unset VLLM_USE_V1")
    model_type = AutoConfig.from_pretrained(model).model_type
    if model_type not in ARCHITECTURES:
        raise ValueError(f"{model} has model_type {model_type!r}; vllm_bg supports {sorted(ARCHITECTURES)}")
    return LLM(model=model, tokenizer=tokenizer, hf_overrides={"architectures": [ARCHITECTURES[model_type]]},
               enforce_eager=True, tensor_parallel_size=1, **kwargs)
