"""Next play for one player: which kind of play, to whom, and how quickly."""
import torch, torch.nn as nn
PLAYS = ("simple", "forward", "through", "long", "keep", "finish", "lose")

class PlayNet(nn.Module):
    def __init__(s, features, d=96, layers=3, heads=4, drop=.15):
        super().__init__(); s.features = list(features); f = len(s.features)
        s.inp = nn.Sequential(nn.Linear(f, d), nn.GELU(), nn.Linear(d, d)); s.g = nn.Sequential(nn.Linear(9, d), nn.GELU(), nn.Linear(d, d))
        l = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, "gelu", batch_first=True, norm_first=True); s.enc = nn.TransformerEncoder(l, layers, enable_nested_tensor=False); s.norm = nn.LayerNorm(d)
        s.play = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, len(PLAYS))); s.quick = nn.Linear(2 * d, 1); s.recv = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))
    def forward(s, X, g):
        """X (batch, players, all features), g (batch, 9). Empty rows are padding. Nothing in them may come from after the moment they are from: tests/test_known_in_time.py."""
        pad = X.abs().sum(-1) == 0; x = X[..., s.features]; me = X[..., 11] > .5; mate = (X[..., 9] > .5) & ~me & ~pad
        h = s.inp(x); c = s.g(g)[:, None]; h = s.norm(s.enc(torch.cat([c, h + c], 1), src_key_padding_mask=torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)))
        c, h = h[:, 0], h[:, 1:]; q = (h * me[..., None]).sum(1); z = torch.cat([q, c], 1); to = s.recv(torch.cat([h, z[:, None].expand(-1, h.shape[1], -1)], -1))[..., 0].masked_fill(~mate, -1e4); return s.play(z), to, s.quick(z)[:, 0]

# HAS-BALL SHIM: delete everything marked like this once new weights are taught. The weights of 2026-12-23 were taught with a tenth number, 1 for the player who has the ball, and need it.
# In teaching that number knew what came later, and it did not help even when it was true. So no network is taught with it any more.
class OldPlayNet(PlayNet):
    def __init__(s, features): super().__init__(features); s.g[0] = nn.Linear(10, s.g[0].out_features)

def save(nets, path): torch.save(dict(features=nets[0].features, nets=[n.state_dict() for n in nets]), path)
def load(path, device="cpu"):
    z = torch.load(path, map_location=device, weights_only=True); out = []
    for w in z["nets"]:
        n = (OldPlayNet if w["g.0.weight"].shape[1] == 10 else PlayNet)(z["features"])              # HAS-BALL SHIM: always PlayNet
        n.load_state_dict(w); out.append(n.to(device).eval())
    return out

def play_inputs(s, gk, old=False):              # HAS-BALL SHIM: without `old`
    """The same question for every player on the pitch: what would you do next?"""
    import numpy as np
    from .features import tokens
    b, v = np.asarray(s["ball"]["xy"], float), np.nan_to_num(np.asarray(s["ball"]["v"], float)); n = len(s["id"])
    if not np.isfinite(b).all() or n < 6: return None
    R = [tokens(s["P"], s["V"], s["team"], gk[s["id"]], b, v, q, np.asarray(s["attack"], float), s["ang"], s["face_conf"]) for q in range(n)]
    X, g = (torch.from_numpy(np.stack([r[i] for r in R])) for i in (0, 1))
    if old: g = torch.cat([g, torch.tensor([[1.0 if s["has"] is not None and i == s["has"] else 0.0] for i in s["id"]])], 1)              # HAS-BALL SHIM
    return X, g
