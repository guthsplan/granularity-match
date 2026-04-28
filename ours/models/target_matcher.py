import torch
import torch.nn as nn
import torch.nn.functional as F


class TargetMatcher(nn.Module):
    """
    1 x (K + 1) softmax matcher with a learnable dustbin score for occlusion.
    """

    def __init__(self, dustbin_score_init=0.0, temperature_init=0.1353):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(dustbin_score_init)))
        self.log_temp = nn.Parameter(torch.log(torch.tensor(float(temperature_init))))

    @property
    def temperature(self):
        return self.log_temp.exp().clamp(min=0.01, max=1.0)

    def forward(self, s_final):
        logits = torch.cat([s_final, self.alpha.unsqueeze(0)], dim=0)
        return F.softmax(logits / self.temperature, dim=0)

    @staticmethod
    def predict(probabilities, candidate_masks):
        idx = int(probabilities.argmax().item())
        confidence = float(probabilities[idx].item())
        is_dustbin = idx == (len(probabilities) - 1)
        matched_mask = None if is_dustbin else candidate_masks[idx]
        return matched_mask, confidence, is_dustbin, idx
