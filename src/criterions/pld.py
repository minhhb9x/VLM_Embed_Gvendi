"""Plackett-Luce Distillation (PLD) criterion using cached teacher representations.

Paper: "PLD: A Choice-Theoretic List-Wise Knowledge Distillation" (arXiv:2506.12542)

Core idea:
    Given student logits s, teacher logits t, and ground-truth label y,
    construct the teacher-optimal permutation:
        pi* = (y, argsort_desc(t) \\ {y})
    and minimize the teacher-confidence-weighted Plackett-Luce negative log-likelihood:
        L_PLD(s, t; y) = sum_k alpha_k * [ -s_{pi*_k} + log sum_{l >= k} exp(s_{pi*_l}) ]
    where alpha_k = softmax(t / tau_T)_{pi*_k}.

    Because the top-1 term (k = 1) is the standard cross-entropy on y weighted by
    the teacher's confidence on y, PLD subsumes the contrastive CE loss and does
    not require a separate CE + KD mixing weight.
"""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def build_teacher_optimal_ranking(
    teacher_logits: Tensor,
    labels: torch.LongTensor,
) -> torch.LongTensor:
    """Return the reversed teacher-optimal permutation of shape [N, C].

    For each row:
      1. Sort class indices by teacher logits ascending (lowest -> highest).
      2. Remove the ground-truth label `y`.
      3. Append `y` at the last position (index C - 1).

    Reversing the permutation allows `torch.logcumsumexp(..., dim=-1)` to
    compute the suffix log-sum-exp in a single numerically stable pass.
    """
    batch_size, num_classes = teacher_logits.shape
    _, sorted_idx = torch.sort(teacher_logits, dim=-1, descending=False)  # [N, C]

    target_col = labels.unsqueeze(-1)                                     # [N, 1]
    non_target_mask = sorted_idx != target_col                            # [N, C]
    sorted_negatives = sorted_idx[non_target_mask].view(batch_size, num_classes - 1)

    return torch.cat([sorted_negatives, target_col], dim=-1)              # [N, C]


def plackett_luce_distillation_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    labels: torch.LongTensor,
    teacher_temperature: float = 1.0,
) -> Tensor:
    """Compute the Plackett-Luce Distillation (PLD) loss (Listing 1 in the paper).

    Args:
        student_logits: [N, C] similarity logits from the student.
        teacher_logits: [N, C] similarity logits from the teacher.
        labels:         [N] ground-truth target indices in [0, C - 1].
        teacher_temperature: Temperature tau_T for teacher softmax weights (paper default: 1.0).
    """
    student_logits = student_logits.float()
    teacher_logits = teacher_logits.detach().float()

    # 1. Reorder student & teacher logits along the reversed teacher-optimal ranking.
    ranking = build_teacher_optimal_ranking(teacher_logits, labels)       # [N, C]
    s_perm = torch.gather(student_logits, dim=-1, index=ranking)          # [N, C]
    t_perm = torch.gather(teacher_logits, dim=-1, index=ranking)          # [N, C]

    # 2. Per-position Plackett-Luce NLL: log(sum_{l <= m} exp(s_l)) - s_m.
    log_cumsum = torch.logcumsumexp(s_perm, dim=-1)                       # [N, C]
    per_pos_loss = log_cumsum - s_perm                                    # [N, C]

    # 3. Weight each step by teacher's softmax confidence alpha_k.
    teacher_weights = F.softmax(t_perm / teacher_temperature, dim=-1)     # [N, C]
    weighted_loss = per_pos_loss * teacher_weights                        # [N, C]

    return weighted_loss.sum(dim=-1).mean()


class PLDLoss(nn.Module):
    """Plackett-Luce Distillation using pre-cached teacher representations."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        # Paper Table 2: tau_T = 1.0 (unsoftened teacher softmax) performs best.
        self.teacher_temperature = getattr(args, "pld_temperature", 1.0)

        if dist.is_initialized():
            self.world_size = dist.get_world_size()
            self.process_rank = dist.get_rank()
        else:
            self.world_size = 1
            self.process_rank = 0

    def _dist_gather_tensor(self, tensor: Tensor) -> Tensor:
        tensor = tensor.contiguous()
        gathered = [torch.empty_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(gathered, tensor)
        gathered[self.process_rank] = tensor
        return torch.cat(gathered, dim=0)

    @staticmethod
    def _load_teacher_reps(
        model_wrapper,
        batch: dict,
        side: str,
        student_reps: Tensor,
    ) -> Tensor:
        """Load cached per-sample teacher `rep` vectors from disk (same format as PGA2)."""
        caches = batch[f"teacher_{side}_caches"]
        encoded_dirs = batch["encoded_dir"]
        if caches is None:
            raise ValueError("PLDLoss requires --caching_dir pointing to a teacher cache.")
        if len(caches) != len(encoded_dirs) or len(caches) != len(student_reps):
            raise ValueError(f"PLDLoss: student and cached teacher {side} batch sizes differ.")

        expected_dim = model_wrapper.teacher_hidden_dim
        reps = []
        for cache, encoded_dir in zip(caches, encoded_dirs):
            rep = cache.get("rep")
            if not torch.is_tensor(rep) or rep.shape != (expected_dim,):
                raise ValueError(
                    f"PLDLoss: {encoded_dir}/{side}.pt must contain a rep of shape ({expected_dim},)"
                )
            reps.append(rep.detach())

        reps = torch.stack(reps).to(device=student_reps.device, dtype=torch.float32)
        if model_wrapper.model_args.teacher_normalize:
            reps = F.normalize(reps, dim=-1)
        return reps

    def forward(self, model_wrapper, batch: dict) -> dict:
        student = model_wrapper.model

        # 1. Encode student query & positive embeddings.
        student_qry = student.encode_input(batch["qry"])[0]
        student_pos = student.encode_input(batch["pos"])[0]

        # 2. Load cached teacher query & positive embeddings.
        teacher_qry = self._load_teacher_reps(model_wrapper, batch, "qry", student_qry)
        teacher_pos = self._load_teacher_reps(model_wrapper, batch, "pos", student_pos)

        # 3. Gather across DDP ranks so in-batch negatives cover the global batch.
        if self.world_size > 1:
            student_qry = self._dist_gather_tensor(student_qry)
            student_pos = self._dist_gather_tensor(student_pos)
            teacher_qry = self._dist_gather_tensor(teacher_qry)
            teacher_pos = self._dist_gather_tensor(teacher_pos)

        # 4. Build in-batch similarity logits [N, N] and diagonal targets [0, ..., N-1].
        temperature = model_wrapper.temperature
        student_logits = student.compute_similarity(student_qry, student_pos).float() / temperature
        teacher_logits = torch.matmul(teacher_qry, teacher_pos.T).float() / temperature
        labels = torch.arange(student_logits.size(0), device=student_logits.device)

        # 5. Compute unified PLD loss (subsumes contrastive CE + teacher ranking KD).
        pld_loss = plackett_luce_distillation_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            labels=labels,
            teacher_temperature=self.teacher_temperature,
        )

        # Log plain InfoNCE contrastive loss for monitoring (no extra backward pass).
        contrastive_loss = F.cross_entropy(student_logits, labels)

        loss = contrastive_loss + pld_loss

        return {
            "loss": loss,
            "contrastive_loss": contrastive_loss.detach(),
            "kd_loss": pld_loss.detach(),
        }
