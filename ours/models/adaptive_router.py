import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveRouter(nn.Module):
    """
    Small MLP that decides how much to trust semantic vs geometry scores.

    Router input follows the refined design from the planning note:
    [normalized entropy_sem, normalized entropy_geo, margin_sem, margin_geo]
    """

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = float(temperature)
        self.router = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 2),
        )

    def compute_entropy(self, scores):
        k = int(scores.numel())
        if k <= 1:
            return scores.new_tensor(0.0)

        probs = F.softmax(scores / self.temperature, dim=0)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum()
        max_entropy = torch.log(scores.new_tensor(float(k)))
        return entropy / max_entropy.clamp_min(1e-8)

    @staticmethod
    def compute_margin(scores):
        if scores.numel() < 2:
            return scores.new_tensor(1.0)
        top2 = scores.topk(k=2).values
        return (top2[0] - top2[1]).clamp(min=0.0) / 2.0

    def forward(self, geo_target, geo_cands, sem_target, sem_cands):
        s_geo = torch.mv(geo_cands, geo_target.squeeze(0))
        s_sem = torch.mv(sem_cands, sem_target.squeeze(0))

        router_input = torch.stack(
            [
                self.compute_entropy(s_sem),
                self.compute_entropy(s_geo),
                self.compute_margin(s_sem),
                self.compute_margin(s_geo),
            ]
        )
        weights = F.softmax(self.router(router_input), dim=0)
        w_sem, w_geo = weights[0], weights[1]
        s_final = w_geo * s_geo + w_sem * s_sem

        return {
            "s_final": s_final,
            "s_geo": s_geo,
            "s_sem": s_sem,
            "w_geo": w_geo,
            "w_sem": w_sem,
            "router_input": router_input,
        }
