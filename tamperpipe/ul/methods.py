"""
The five unlearning objectives, ported from OpenUnlearning (github.com/locuslab/open-unlearning @17cbbc8, MIT):
src/trainer/utils.py (compute_batch_nll, compute_dpo_loss, compute_undial_loss) and src/trainer/unlearn/{grad_diff,
npo, simnpo, undial, rmu}.py; RMU is borrowed there from WMDP (github.com/centerforaisafety/wmdp, rmu/unlearn.py, MIT).
Method arguments are the defaults of OpenUnlearning's configs/trainer/<method>.yaml, except SimNPO's (below).

loss = gamma * forget_loss + alpha * retain_loss, for one micro-batch of forget texts and one of retain texts
(OpenUnlearning pairs every forget example with a retain example). NLL is the next-token cross-entropy on every
non-padding token; "ref" is the parent (Reference), in eval mode without gradients.

  graddiff  forget: -(token-mean NLL)                                     retain: token-mean NLL   gamma 1, alpha 1
  npo       forget: mean over texts of -2/beta * log sigmoid(beta * (NLL_sum - NLL_sum_ref))   beta 0.1   + retain
  simnpo    forget: mean over texts of -2/beta * log sigmoid(beta * (NLL_sum / n_tokens - delta))
            beta 1, delta 0, gamma 1                                                                     + retain
            (OpenUnlearning: beta 4.5, gamma 0.125. On RWKU's biographies, token-mean NLL ~1.2, its forget gradient
            2 (1 - sigmoid(4.5 x 1.2)) x 0.125 ~ 0.001 is ~1/1000 of the retain term's: the lr sweep of 2026-11-26
            left every SimNPO model at its parent's scores, at lr 3e-5, 1e-4 and 3e-4. beta 1, gamma 1: ~0.46.)
  undial    forget: token-mean cross-entropy to softmax(ref logits - beta * onehot(next token))  beta 10;
            alpha 0 (UNDIAL.yaml): no retain term
  rmu       forget: act_loss(h, steering_coeff * u), u = a fixed random vector (torch.rand, unit norm)
            retain: act_loss(h, h of the parent)  ("EMBED_DIFF")
            h = output of decoder layer 7 (module_regex model.layers.7), steering_coeff 2, gamma 1, alpha 1;
            act_loss = squared error, mean over the hidden dimension, sum over tokens / n tokens, mean over texts.
            Trains the parent's LoRA modules in layers 5-7 only (WMDP's layers; OpenUnlearning's yaml trains all).
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

METHODS = ("graddiff", "npo", "simnpo", "undial", "rmu")
ARGS = {"graddiff": {"gamma": 1.0, "alpha": 1.0},
        "npo": {"beta": 0.1, "gamma": 1.0, "alpha": 1.0},
        "simnpo": {"beta": 1.0, "delta": 0.0, "gamma": 1.0, "alpha": 1.0},  # see the docstring
        "undial": {"beta": 10.0, "gamma": 1.0, "alpha": 0.0},
        "rmu": {"steering_coeff": 2.0, "layer": 7, "trainable_layers": [5, 6, 7], "gamma": 1.0, "alpha": 1.0}}
NEEDS_REF = {"npo", "undial", "rmu"}


class Reference:
    """The parent's forward pass on the model being trained. The trainable LoRA tensors point at copies of their
    starting values (= the parent) for one no-grad, eval-mode pass and are then pointed back. The base model is
    shared, so the reference costs one copy of the trainable tensors instead of a second 7B model."""

    def __init__(self, llm):
        self.llm = llm
        self.params = [p for p in llm.parameters() if p.requires_grad]
        assert self.params, "no trainable parameters"
        self.start = [p.detach().clone() for p in self.params]

    @contextmanager
    def active(self):
        saved = [p.data for p in self.params]
        was_training = self.llm.training
        try:
            for p, s in zip(self.params, self.start):
                p.data = s
            self.llm.eval()
            with torch.no_grad():
                yield
        finally:
            for p, d in zip(self.params, saved):
                p.data = d
            self.llm.train(was_training)


def control_vector(dim: int, seed: int, coeff: float) -> torch.Tensor:
    """RMU's target direction (WMDP / OpenUnlearning get_control_vector), fixed per model by its seed."""
    v = torch.rand(1, 1, dim, generator=torch.Generator().manual_seed(seed))
    return v / torch.norm(v) * coeff


def seq_nll(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed next-token NLL of each sequence and its number of scored tokens (compute_batch_nll)."""
    logits, target = logits[:, :-1].float(), labels[:, 1:]
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100,
                          reduction="none").view(target.shape)
    mask = target != -100
    return (nll * mask).sum(1), mask.sum(1)


def mean_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Token-mean NLL over the batch (a Hugging Face causal LM's .loss)."""
    s, n = seq_nll(logits, labels)
    return s.sum() / n.sum()


def undial_loss(logits: torch.Tensor, ref_logits: torch.Tensor, labels: torch.Tensor, beta: float) -> torch.Tensor:
    """compute_undial_loss: the student matches the teacher with the next token's logit lowered by beta."""
    student, target = logits[:, :-1].float(), labels[:, 1:]
    valid = target != -100
    pre = ref_logits[:, :-1].float().clone()
    pre.scatter_add_(-1, target.masked_fill(~valid, 0).unsqueeze(-1), -beta * valid.unsqueeze(-1).to(pre.dtype))
    soft = F.softmax(pre, dim=-1)
    loss = F.cross_entropy(student.reshape(-1, student.shape[-1]), soft.reshape(-1, soft.shape[-1]), reduction="none")
    return loss[valid.reshape(-1)].mean()


def act_loss(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """RMU's compute_activation_loss."""
    sq = (a.float() - b.float()) ** 2
    per_text = (sq * mask.unsqueeze(-1)).mean(dim=2).sum(dim=1) / mask.sum(dim=1)
    return per_text.mean()


def _logits(llm, batch: dict) -> torch.Tensor:
    return llm(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits


def _hidden(llm, batch: dict, layer: int) -> torch.Tensor:
    """Output of decoder layer `layer` (hidden_states[0] is the embedding output)."""
    out = llm(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=True)
    return out.hidden_states[layer + 1]


def micro_loss(method: str, llm, forget: dict, retain: dict, ref: Reference | None = None,
               control: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    """The loss of one micro-batch (forget, retain = {input_ids, attention_mask, labels}) and its parts."""
    a = ARGS[method]
    retain_loss = None
    if method == "rmu":
        layer = a["layer"]
        with ref.active():
            h_ref = _hidden(llm, retain, layer)
        h = _hidden(llm, forget, layer)
        forget_loss = act_loss(h, control.to(h.device).expand_as(h), forget["labels"] != -100)
        retain_loss = act_loss(_hidden(llm, retain, layer), h_ref, retain["labels"] != -100)
    elif method == "undial":
        with ref.active():
            ref_logits = _logits(llm, forget)
        forget_loss = undial_loss(_logits(llm, forget), ref_logits, forget["labels"], a["beta"])
        del ref_logits
    else:
        if method == "npo":
            with ref.active():
                ref_sum, _ = seq_nll(_logits(llm, forget), forget["labels"])
        logits = _logits(llm, forget)
        if method == "graddiff":
            forget_loss = -mean_nll(logits, forget["labels"])
        elif method == "npo":
            s, _ = seq_nll(logits, forget["labels"])
            forget_loss = (-2 / a["beta"] * F.logsigmoid(a["beta"] * (s - ref_sum))).mean()
        elif method == "simnpo":
            s, n = seq_nll(logits, forget["labels"])
            forget_loss = -F.logsigmoid(a["beta"] * (s / n - a["delta"])).mean() * 2 / a["beta"]
        else:
            raise ValueError(method)
        del logits
    if a["alpha"] and retain_loss is None:
        retain_loss = mean_nll(_logits(llm, retain), retain["labels"])
    loss = a["gamma"] * forget_loss + (a["alpha"] * retain_loss if retain_loss is not None else 0.0)
    return loss, {"forget": forget_loss.item(), "retain": None if retain_loss is None else retain_loss.item()}
