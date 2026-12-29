import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from typing import List
from scipy.optimize import linear_sum_assignment

class RademacherProjection(nn.Module):
    def __init__(self, param_dim: int, proj_dim: int = 512,
                 seed: int = 42, block_size: int = 4096):
        super().__init__()
        self.param_dim  = param_dim
        self.proj_dim   = proj_dim
        self.seed       = seed
        self.block_size = block_size
        self.scale      = proj_dim ** -0.5

    def forward(self, grads) -> torch.Tensor:
        if isinstance(grads, torch.Tensor):
            grads = (grads,)
        B = grads[0].shape[0]
        device = grads[0].device
        out = torch.zeros(B, self.proj_dim, device=device, dtype=torch.float32)
        rng = torch.Generator(device=device)
        offset = 0
        for g in grads:
            g2d = g.reshape(B, -1)
            D = g2d.shape[1]
            for start in range(0, D, self.block_size):
                end = min(start + self.block_size, D)
                rng.manual_seed(self.seed + offset + start)
                Pi = torch.randint(
                    0, 2, (end - start, self.proj_dim),
                    generator=rng, device=device, dtype=g2d.dtype
                )
                Pi.mul_(2).sub_(1)
                out = out + (g2d[:, start:end] @ Pi).float()
            offset += D
        return out * self.scale

class GVENDILoss(nn.Module):
    def __init__(self, args):
        super(GVENDILoss, self).__init__()
        self.args = args
        self.loss_fn = nn.CrossEntropyLoss()
        self.kd_loss_weight = self.args.kd_weight
        self.teacher_grads = False
        self.teacher_grad_params = []
        self.student_grad_params = []

        self.grad_dim = 512

        self.grad_stu_proj = nn.Linear(self.grad_dim, self.grad_dim, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.grad_stu_proj.weight)

        if dist.is_initialized():
            self.world_size = dist.get_world_size()
            self.process_rank = dist.get_rank()
        else:
            self.world_size = 1
            self.process_rank = 0
            
    def _dist_gather_tensor(self, t: Tensor):
        t = t.contiguous()
        t_detached = t.detach()
        all_tensors = [torch.empty_like(t_detached) for _ in range(self.world_size)]
        dist.all_gather(all_tensors, t_detached)
        all_tensors[self.process_rank] = t
        all_tensors = torch.cat(all_tensors, dim=0)
        return all_tensors
    
    def _tail_params(self, model: nn.Module) -> List[nn.Parameter]:
        named = [(n, p) for n, p in model.named_parameters()
                if p.requires_grad and any(k in n for k in self.extracted_layer_ids)]

        params = []
        for _, p in reversed(named):
            params.append(p)
        return params


    def _extract_grads(
        self,
        losses: Tensor,
        params: List[nn.Parameter],
        create_graph: bool = False,
    ):
        """
        losses: [B] - per-anchor InfoNCE losses

        Returns:
            tuple of per-parameter gradient tensors, each with leading dim B
        """
        B = losses.size(0)

        grad_outputs = torch.eye(B, device=losses.device, dtype=losses.dtype)

        grads = torch.autograd.grad(
            outputs=losses,
            inputs=params,
            grad_outputs=grad_outputs,
            is_grads_batched=True,
            create_graph=create_graph,
            retain_graph=create_graph,
            allow_unused=False,
        )

        return grads

    
    def get_num_layers(self,model):
        config = model.config

        if hasattr(config, "text_config"):
            text_config = config.text_config
            if isinstance(text_config, dict):
                return text_config["num_hidden_layers"]
            return text_config.num_hidden_layers

        return config.num_hidden_layers

    def _init_grad_(self, distiller):
        teacher_model = distiller.teacher
        student_model = distiller.student
        # Extract LoRA parameters for teacher and student models
        if not self.teacher_grads:
            num_teacher_layers = self.get_num_layers(teacher_model.encoder)
            # print(f"Number of teacher layers: {num_teacher_layers}")
            self.extracted_layer_ids = [f"layers.{num_teacher_layers - 1 - i}."
                for i in range(self.args.num_layers)]

            teacher_named_params = list(teacher_model.named_parameters())
            teacher_has_lora = any(
                "lora" in name.lower()
                for name, _ in teacher_named_params
            )

            self.teacher_grad_params = []

            for name, param in teacher_named_params:
                if not any(k in name for k in self.extracted_layer_ids):
                    continue

                if teacher_has_lora:
                    if "lora" not in name.lower():
                        continue
                else:
                    if "o_proj" not in name:
                        continue

                param.requires_grad_(True)
                self.teacher_grad_params.append(param)

            if not self.teacher_grad_params:
                raise ValueError(
                    f"No teacher parameters selected for {self.extracted_layer_ids}"
                )

            tea_grad_dim = sum(p.numel() for p in self.teacher_grad_params)
            self._tea_rademacher_proj = RademacherProjection(param_dim=tea_grad_dim, proj_dim=self.grad_dim)

            num_student_layers = self.get_num_layers(student_model.encoder)
            # print(f"Number of student layers: {num_student_layers}")
            self.extracted_layer_ids = [f"layers.{num_student_layers - 1 - i}."
                for i in range(self.args.num_layers)]

            for name, param in student_model.named_parameters():
                if ("lora" in name.lower() and any(k in name for k in self.extracted_layer_ids)):
                    self.student_grad_params.append(param)
            stu_grad_dim = sum(p.numel() for p in self.student_grad_params)
            self._stu_rademacher_proj = RademacherProjection(param_dim=stu_grad_dim, proj_dim=self.grad_dim)

            device = self.student_grad_params[0].device
            self.grad_stu_proj = self.grad_stu_proj.to(device)

            self.teacher_grads = True

    def cross_model_infonce(self, sq, sp, tq, tp, tau=0.02):
        tq = F.normalize(tq.float(), dim=-1)
        tp = F.normalize(tp.float(), dim=-1)

        sq = F.normalize(sq.float(), dim=-1)
        sp = F.normalize(sp.float(), dim=-1)

        labels = torch.arange(sq.size(0), device=sq.device)

        loss_q = F.cross_entropy(sq @ tp.T / tau, labels)
        loss_p = F.cross_entropy(tq @ sp.T / tau, labels)

        return (loss_q + loss_p) / 2


    def _find_final_norm(self, model: nn.Module):
        root = getattr(model, "module", model)
        root = getattr(root, "encoder", root)
        while hasattr(root, "get_base_model"):
            base = root.get_base_model()
            if base is root:
                break
            root = base
        for path in (
            ("model", "language_model", "model", "norm"),
            ("model", "language_model", "norm"),
            ("language_model", "model", "norm"),
            ("language_model", "norm"),
            ("model", "norm"),
            ("norm",),
        ):
            cur = root
            for attr in path:
                if not hasattr(cur, attr):
                    cur = None
                    break
                cur = getattr(cur, attr)
            if isinstance(cur, nn.Module) and not isinstance(cur, nn.Identity):
                return cur
        return None

    def _pool_eos(self, hidden_state: Tensor, attention_mask: Tensor, final_norm=None) -> Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            reps = hidden_state[:, -1, :]
        else:
            max_length = hidden_state.size(1)
            num_padding_tokens = (attention_mask == 0).long().sum(dim=1)
            eos_indices = max_length - num_padding_tokens - 1
            reps = hidden_state[torch.arange(hidden_state.size(0), device=hidden_state.device), eos_indices]
        if final_norm is not None:
            param = next(final_norm.parameters(), None)
            if param is not None and reps.dtype != param.dtype:
                reps = final_norm(reps.to(dtype=param.dtype)).to(dtype=reps.dtype)
            else:
                reps = final_norm(reps)
        return reps

    def cosine_matrix_kd_loss(self, S1, S2, T1, T2):
        S1 = F.normalize(S1.float(), p=2, dim=-1)
        S2 = F.normalize(S2.float(), p=2, dim=-1)
        with torch.no_grad():
            T1 = F.normalize(T1.float(), p=2, dim=-1)
            T2 = F.normalize(T2.float(), p=2, dim=-1)
            t_sim = T1 @ T2.transpose(0, 1)
        s_sim = S1 @ S2.transpose(0, 1)
        return F.mse_loss(s_sim, t_sim)

    def distillcse_kd_loss(self, S1, S2, T1, T2, tau=0.02):
        """
        Distill teacher similarity distribution over in-batch negatives.

        Student and teacher dimensions do not need to match because
        distillation is applied to pairwise similarity matrices.
        """
        S1 = F.normalize(S1.float(), p=2, dim=-1)

        S2 = F.normalize(S2.float(), p=2, dim=-1)

        T1 = F.normalize(T1.float(), p=2, dim=-1)

        T2 = F.normalize(T2.float(), p=2, dim=-1,)

        s_logits = (S1 @ S2.transpose(0, 1)) / tau

        t_logits = (T1 @ T2.transpose(0, 1)) / tau

        # Positive query-passage pairs are on the diagonal.
        # DistillCSE KD here focuses on the negative distribution.
        mask = torch.eye(s_logits.size(0), device=s_logits.device, dtype=torch.bool,)

        s_logits = s_logits.masked_fill(mask, torch.finfo(s_logits.dtype).min,)

        t_logits = t_logits.masked_fill( mask,torch.finfo(t_logits.dtype).min,)

        teacher_probs = F.softmax(t_logits,dim=1,).detach()

        student_log_probs = F.log_softmax(s_logits,dim=1,)

        return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean",)

    def forward(self, distiller, input_data):
        self.distiller = distiller
        student_model = distiller.student
        teacher_model = distiller.teacher
        
        student_qry_input = input_data['student_inputs']['qry']
        student_pos_input = input_data['student_inputs']['pos']
        
        teacher_qry_input = input_data['teacher_inputs']['qry']
        teacher_pos_input = input_data['teacher_inputs']['pos']

        
        if self.args.use_distill_grad_loss:
            self._init_grad_(distiller)

        teacher_model.eval()
        with torch.set_grad_enabled(bool(self.args.use_distill_grad_loss)):
            teacher_qry_reps = teacher_model.encode_input(teacher_qry_input)[0]
            teacher_pos_reps = teacher_model.encode_input(teacher_pos_input)[0]

            if self.world_size > 1:
                all_teacher_qry_reps = self._dist_gather_tensor(teacher_qry_reps)
                all_teacher_pos_reps = self._dist_gather_tensor(teacher_pos_reps)
            else:
                all_teacher_qry_reps = teacher_qry_reps
                all_teacher_pos_reps = teacher_pos_reps

            Kt = None
            if self.args.use_distill_grad_loss:
                teacher_scores = teacher_model.compute_similarity(all_teacher_qry_reps, all_teacher_pos_reps)
                teacher_scores = teacher_scores.view(all_teacher_qry_reps.size(0), -1) / self.distiller.temperature
                teacher_target = torch.arange(teacher_scores.size(0), device=teacher_scores.device, dtype=torch.long)
                teacher_target = teacher_target * (all_teacher_qry_reps.size(0) // all_teacher_pos_reps.size(0))
                teacher_losses = F.cross_entropy(teacher_scores, teacher_target, reduction="none")

                local_b = teacher_qry_reps.size(0)
                start = self.process_rank * local_b
                end = start + local_b
                local_teacher_losses = teacher_losses[start:end]

                teacher_grads = tuple(
                    g.detach() for g in self._extract_grads(
                        local_teacher_losses,
                        self.teacher_grad_params,
                        create_graph=False
                    )
                )

                with torch.no_grad():
                    projected_teacher_grads = self._tea_rademacher_proj(teacher_grads)
                    local_Gt = F.normalize(
                        projected_teacher_grads.detach().float(),
                        p=2, dim=-1, eps=1e-8
                    )
                    if self.world_size > 1:
                        Gt = self._dist_gather_tensor(local_Gt)
                    else:
                        Gt = local_Gt
                    Kt = Gt @ Gt.T

                del teacher_scores, teacher_target, teacher_losses, local_teacher_losses, teacher_grads, projected_teacher_grads, local_Gt, Gt

        all_teacher_qry_reps = all_teacher_qry_reps.detach()
        all_teacher_pos_reps = all_teacher_pos_reps.detach()
        del teacher_qry_reps, teacher_pos_reps

        num_self_kd_layers = getattr(self.args, "num_self_kd_layers", 0)
        student_qry_out = student_model.encode_input(student_qry_input)
        student_pos_out = student_model.encode_input(student_pos_input)
        student_qry_reps = student_qry_out[0]
        student_pos_reps = student_pos_out[0]
        student_qry_hs = student_qry_out[3] if num_self_kd_layers > 0 else None
        student_pos_hs = student_pos_out[3] if num_self_kd_layers > 0 else None
        del student_qry_out, student_pos_out

        if self.world_size > 1:
            all_student_qry_reps = self._dist_gather_tensor(student_qry_reps)
            all_student_pos_reps = self._dist_gather_tensor(student_pos_reps)
        else:
            all_student_qry_reps = student_qry_reps
            all_student_pos_reps = student_pos_reps

        scores = student_model.compute_similarity(all_student_qry_reps, all_student_pos_reps)
        scores = scores.view(all_student_qry_reps.size(0), -1) / self.distiller.temperature
        target = torch.arange(scores.size(0), device=scores.device, dtype=torch.long)
        target = target * (all_student_qry_reps.size(0) // all_student_pos_reps.size(0))
        student_losses = F.cross_entropy(scores, target, reduction="none")
        contrastive_loss = student_losses.mean()

        grad_loss = torch.zeros_like(contrastive_loss)

        if self.args.use_distill_grad_loss:
            local_b = student_qry_reps.size(0)
            start = self.process_rank * local_b
            end = start + local_b
            local_student_losses = student_losses[start:end]

            student_grads = self._extract_grads(
                local_student_losses,
                self.student_grad_params,
                create_graph=True
            )

            # Project the gradients
            projected_student_grads = self._stu_rademacher_proj(student_grads)
            local_Gs = F.normalize(
                projected_student_grads.float(), p=2, dim=-1, eps=1e-8
            )

            if self.world_size > 1:
                Gs = self._dist_gather_tensor(local_Gs)
            else:
                Gs = local_Gs

            # Gradient Gram matrices
            Ks = Gs @ Gs.T

            B = Ks.size(0)

            if B > 1:
                mask = ~torch.eye(B, device=Ks.device, dtype=torch.bool)
                grad_loss = ((Ks - Kt).square()[mask].mean())
            else:
                grad_loss = Ks.sum() * 0.0


        tau = getattr(self.args, "d_cse_temperature", 0.02)
        kd_loss = torch.zeros_like(contrastive_loss)
        if self.args.use_distill_cse_loss:
            # projectors = distiller.projectors
            # proj_student_qry_reps = projectors['s2t'](all_student_qry_reps)
            # proj_student_pos_reps = projectors['s2t'](all_student_pos_reps)

            kd_loss = self.distillcse_kd_loss(
                all_student_qry_reps, all_student_pos_reps,
                all_teacher_qry_reps, all_teacher_pos_reps,
                tau=tau,
            )

        self_kd_loss = torch.zeros_like(contrastive_loss)
        if num_self_kd_layers > 0 and student_qry_hs is not None and student_pos_hs is not None:
            qry_hs = getattr(student_qry_hs, "hidden_states", student_qry_hs)
            pos_hs = getattr(student_pos_hs, "hidden_states", student_pos_hs)
            qry_layers = qry_hs[1:] if len(qry_hs) > 1 else qry_hs
            pos_layers = pos_hs[1:] if len(pos_hs) > 1 else pos_hs
            k_pairs = min(num_self_kd_layers, len(qry_layers) - 1, len(pos_layers) - 1)
            if k_pairs > 0:
                final_norm = self._find_final_norm(student_model)

                layer_reps = []
                start_idx = len(qry_layers) - 1 - k_pairs
                for l_idx in range(start_idx, len(qry_layers) - 1):
                    q_l = self._pool_eos(qry_layers[l_idx], student_qry_input["attention_mask"], final_norm)
                    p_l = self._pool_eos(pos_layers[l_idx], student_pos_input["attention_mask"], final_norm)
                    if self.world_size > 1:
                        q_l = self._dist_gather_tensor(q_l)
                        p_l = self._dist_gather_tensor(p_l)
                    layer_reps.append((q_l, p_l))
                layer_reps.append((all_student_qry_reps, all_student_pos_reps))

                for i in range(k_pairs):
                    q_low, p_low = layer_reps[i]
                    q_high, p_high = layer_reps[i + 1]
                    self_kd_loss = self_kd_loss + self.cosine_matrix_kd_loss(
                        q_low, p_low, q_high, p_high
                    )
                self_kd_loss = self_kd_loss / k_pairs

        self_kd_weight = getattr(self.args, "eos_kd_weight", 1.0) if num_self_kd_layers > 0 else 0.0
        loss = (
            contrastive_loss
            + self.args.grad_weight * grad_loss
            + self.args.kd_weight * kd_loss
            + self_kd_weight * self_kd_loss
        )

        return {
            'loss': loss,
            'contrastive_loss': contrastive_loss,
            'grad_loss': grad_loss,
            'kd_loss': kd_loss,
            'self_kd_loss': self_kd_loss,
        }
                        