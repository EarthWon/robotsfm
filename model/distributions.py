from typing import Dict

import torch
import torch.nn.functional as F


N_DIST_PARAMS = 12  # 4 weights + 4 loc + 4 scale

PI_KEYS = ('pi_a', 'pi_b', 'pi_c', 'pi_d')
COMPONENT_NAMES = ('A', 'B', 'C', 'D')
MIN_SIGMA_A = 0.05
MIN_SIGMA_B = 0.05
MIN_SIGMA_C = 0.05
MIN_SIGMA_D = 0.05


def _pi_dict(pi):
    vals = {name: pi[i].item() for i, name in enumerate(PI_KEYS)}
    vals['pi_total'] = sum(vals[name] for name in PI_KEYS)
    return vals


def _pi_zero_dict():
    vals = {name: 0.0 for name in PI_KEYS}
    vals['pi_total'] = 0.0
    return vals


def _component_balance_loss(pi_g, mask_g_exp):
    """MoE-style load-balancing loss over selected prediction points."""
    K = pi_g.shape[-1]
    mpi = mask_g_exp.unsqueeze(-1).expand_as(pi_g)
    if not bool(mpi.any()):
        return torch.tensor(0.0, device=pi_g.device)
    pi_sel = pi_g[mpi].reshape(-1, K)
    selected = pi_sel.argmax(dim=-1)
    f = F.one_hot(selected, num_classes=K).float().mean(dim=0)
    r = pi_sel.mean(dim=0)
    return K * (f * r).sum()


class MoiraiMixtureDistribution:
    def __init__(self, raw, loc=None, scale=None):
        # 4-component MDN output. Each component uses a Normal likelihood.
        self.log_w  = raw[..., :4]
        self._loc   = raw[..., 4:8]
        self._lsc   = raw[..., 8:12]
        self.aff_loc, self.aff_scale = loc, scale

    @property
    def pi(self): return F.softmax(self.log_w, -1)

    def _loc_final(self):
        l = self._loc
        if self.aff_scale is not None:
            return l * self.aff_scale.unsqueeze(-1) + self.aff_loc.unsqueeze(-1)
        return l

    def _sigma_final(self):
        sig_a = F.softplus(self._lsc[..., 0:1]) + MIN_SIGMA_A
        sig_b = F.softplus(self._lsc[..., 1:2]) + MIN_SIGMA_B
        sig_c = F.softplus(self._lsc[..., 2:3]) + MIN_SIGMA_C
        sig_d = F.softplus(self._lsc[..., 3:4]) + MIN_SIGMA_D
        s = torch.cat([sig_a, sig_b, sig_c, sig_d], dim=-1)
        if self.aff_scale is not None:
            return s * self.aff_scale.abs().unsqueeze(-1)
        return s

    def log_prob(self, x):
        from torch.distributions import Normal
        loc, sig = self._loc_final(), self._sigma_final()
        lp = torch.stack([
            Normal(loc[...,0], sig[...,0]).log_prob(x),
            Normal(loc[...,1], sig[...,1]).log_prob(x),
            Normal(loc[...,2], sig[...,2]).log_prob(x),
            Normal(loc[...,3], sig[...,3]).log_prob(x),
        ], dim=-1)
        return torch.logsumexp(torch.log(self.pi.clamp(1e-8)) + lp, dim=-1)

    def mean(self):
        loc = self._loc_final()
        return (self.pi * loc).sum(-1)

    def sample(self, n=500):
        from torch.distributions import Normal
        loc, sig = self._loc_final(), self._sigma_final()
        comps = torch.stack([
            Normal(loc[...,0], sig[...,0]).rsample((n,)),
            Normal(loc[...,1], sig[...,1]).rsample((n,)),
            Normal(loc[...,2], sig[...,2]).rsample((n,)),
            Normal(loc[...,3], sig[...,3]).rsample((n,)),
        ], dim=-1)
        idx = torch.distributions.Categorical(self.pi).sample((n,)).unsqueeze(-1)
        return torch.gather(comps, -1, idx).squeeze(-1)

    def quantile(self, q, n=500): return self.sample(n).quantile(q, 0)

    def median(self, n=500): return self.quantile(0.5, n)

def make_distribution(out: Dict) -> MoiraiMixtureDistribution:
    return MoiraiMixtureDistribution(
        out['raw'], loc=out['aff_loc'], scale=out['aff_scale'])


def prediction_mean(out: Dict) -> torch.Tensor:
    return make_distribution(out).mean()


def prediction_median(out: Dict) -> torch.Tensor:
    return make_distribution(out).median()


def prediction_center(out: Dict) -> torch.Tensor:
    return prediction_mean(out)
