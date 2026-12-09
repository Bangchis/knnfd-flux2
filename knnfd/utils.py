import torch
import torch.nn.functional as F
import yaml


class Cfg(dict):
    __getattr__ = dict.get

    @staticmethod
    def load(path, overrides=()):
        cfg = yaml.safe_load(open(path))
        for o in overrides:                      # key.sub=value
            k, v = o.split("=", 1)
            d = cfg
            *ks, last = k.split(".")
            for kk in ks:
                d = d[kk]
            d[last] = yaml.safe_load(v)
        return Cfg._wrap(cfg)

    @staticmethod
    def _wrap(d):
        return Cfg({k: Cfg._wrap(v) if isinstance(v, dict) else v for k, v in d.items()})


def search_vec(img_feat, txt_feat, text_weight):
    """Joint search space z = [normalize(img) ; lambda * normalize(txt)]."""
    z = F.normalize(img_feat.float(), dim=-1)
    if text_weight > 0:
        z = torch.cat([z, text_weight * F.normalize(txt_feat.float(), dim=-1)], -1)
    return z


def load_trainable(transformer, path):
    sd = torch.load(path, map_location="cpu")
    missing = [k for k in sd if k not in dict(transformer.named_parameters())]
    assert not missing, f"unknown keys: {missing[:3]}"
    transformer.load_state_dict(sd, strict=False)


def save_trainable(transformer, path):
    torch.save({k: p.detach().cpu() for k, p in transformer.named_parameters() if p.requires_grad}, path)
