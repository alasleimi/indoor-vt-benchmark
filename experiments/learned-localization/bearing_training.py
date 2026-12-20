"""W24 bearing correction used to initialize the recurrent model."""

from torch import nn
from network import StageNet


class BearingCorrection(nn.Module):
    def __init__(self, width, depth, scale):
        super().__init__()
        self.encoder = StageNet("lea", width, depth, scale)
        del self.encoder.proj, self.encoder.edge, self.encoder.bin
        self.radial = nn.Sequential(
            nn.LayerNorm(width + 8), nn.Linear(width + 8, width), nn.SiLU(), nn.Linear(width, 1)
        )
        nn.init.zeros_(self.radial[-1].weight)
        nn.init.zeros_(self.radial[-1].bias)

    def forward(self, aps, iterations=1):
        total = aps[0]["a"].new_zeros(len(aps[0]["a"]), 3)
        count = total[:, :1].clone()
        for d in aps:
            tokens = self.encoder(d["a"], d["b"], d["ma"], d["mb"], u=d["u"], return_vt_tokens=True)
            dr = self.radial(tokens) * d["mb"][:, :, None]
            total = total + (dr * d["u"]).sum(1)
            count = count + d["mb"].sum(1, keepdim=True)
        return (self.encoder.scale * total / count.clamp_min(1))[None], None
