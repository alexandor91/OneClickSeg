"""Reference PTv3 click-conditioned mask baseline; not original ClickSeg3D."""
import argparse
import runpy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def scene(path, grid, device):
    xyz = np.load(path / 'coord.npy').astype('float32')
    rgb = np.load(path / 'color.npy').astype('float32') / 127.5 - 1
    sem = np.load(path / 'segment40.npy').reshape(-1)
    ins = np.load(path / 'instance.npy').reshape(-1)
    if not (len(xyz) == len(rgb) == len(sem) == len(ins)):
        raise ValueError(f'Inconsistent point counts: {path}')
    if not np.isin(sem, np.arange(-1, 40)).all():
        raise ValueError('segment40 must contain zero-based NYU40 IDs or -1')
    vox = np.floor((xyz - xyz.min(0)) / grid).astype('int32')
    _, idx, inverse = np.unique(vox, axis=0, return_index=True, return_inverse=True)
    t = lambda x: torch.as_tensor(x, device=device)
    data = dict(coord=t(xyz[idx]), grid_coord=t(vox[idx]),
                feat=t(np.concatenate([rgb[idx], xyz[idx]], 1)), offset=t([len(idx)]))
    valid = t((sem >= 0) & (ins >= 0))
    return data, t(xyz), t(ins), valid, t(inverse.reshape(-1))


class ReferenceModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from pointcept.models import build_model
        self.backbone = build_model(cfg['backbone'])
        d = cfg['embedding_dim']
        self.head = nn.Linear(d, d)
        self.bias = nn.Parameter(torch.zeros(()))

    def encode(self, data, inverse):
        return F.normalize(self.head(self.backbone(data).feat), dim=-1)[inverse]

    def masks(self, feat, positive, negative):
        pos = feat[positive].mean(0)
        logits = 10 * (feat @ pos) + self.bias
        if negative:
            logits = logits - 10 * (feat @ feat[negative].mean(0))
        return logits


def load_backbone(model, path):
    raw = torch.load(path, map_location='cpu')
    state = raw.get('state_dict', raw)
    state = {k.removeprefix('module.').removeprefix('backbone.'): v for k,v in state.items()}
    target = model.backbone.state_dict()
    matched = {k:v for k,v in state.items() if k in target and v.shape == target[k].shape}
    if set(target) - set(matched):
        raise RuntimeError(f'Backbone mismatch: {len(matched)}/{len(target)} tensors matched; use exact official PTv3 architecture')
    model.backbone.load_state_dict(matched, strict=True)


def center(xyz, mask):
    ids = mask.nonzero().flatten()
    pts = xyz[ids]
    return ids[((pts - pts.mean(0))**2).sum(1).argmin()].item()


def run_scene(model, path, cfg, device, training):
    data, xyz, ins, valid, inverse = scene(path, cfg['grid_size'], device)
    ids = torch.unique(ins[valid])
    if not len(ids): return None
    feat = model.encode(data, inverse)
    targets = [(ins == i) & valid for i in ids]
    clicks = [([center(xyz, gt)], []) for gt in targets]
    if training:
        return torch.stack([F.binary_cross_entropy_with_logits(model.masks(feat,p,n)[valid],gt[valid].float()) for gt,(p,n) in zip(targets,clicks)]).mean()
    scores = {k: [] for k in (1,3,5,7,10)}
    for step in range(1,11):
        for gt,(p,n) in zip(targets,clicks):
            pred = (model.masks(feat,p,n) > 0) & valid
            if step in scores:
                scores[step].append(((pred & gt).sum() / (pred | gt).sum()).item())
            fn, fp = gt & ~pred, pred & ~gt
            if fn.any() or fp.any():
                if fn.sum() >= fp.sum(): p.append(center(xyz,fn))
                else: n.append(center(xyz,fp))
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True); p.add_argument('--data-root', required=True)
    p.add_argument('--checkpoint', required=True); p.add_argument('--output', default='reference.pth')
    p.add_argument('--train', action='store_true'); p.add_argument('--scene'); p.add_argument('--device', default='cuda')
    args = p.parse_args(); cfg = runpy.run_path(args.config)
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    model = ReferenceModel(cfg).to(args.device)
    paths = sorted((Path(args.data_root) / ('train' if args.train else 'val')).glob('*'))
    paths = [x for x in paths if x.is_dir() and (not args.scene or x.name == args.scene)]
    if not paths: raise RuntimeError('No matching scene directories')
    if args.train:
        load_backbone(model,args.checkpoint); model.train()
        opt = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'])
        for epoch in range(cfg['epochs']):
            for path in paths:
                opt.zero_grad(); loss = run_scene(model,path,cfg,args.device,True)
                if loss is not None: loss.backward(); opt.step()
            print(f'Epoch {epoch+1} completed',flush=True)
            torch.save(model.state_dict(),args.output)
    else:
        model.load_state_dict(torch.load(args.checkpoint,map_location='cpu'),strict=True); model.eval()
        scores = {k: [] for k in (1,3,5,7,10)}
        with torch.no_grad():
            for path in paths:
                result = run_scene(model,path,cfg,args.device,False)
                if result:
                    for k in scores: scores[k].extend(result[k])
        for k,v in scores.items(): print(f'Clicks={k}: instance mIoU={100*np.mean(v):.2f}% (n={len(v)})' if v else f'Clicks={k}: no valid instances')

if __name__ == '__main__': main()
