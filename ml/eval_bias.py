"""Error against the reference renderer, per GI mode.

    python eval_bias.py ../Run/Data/DenoiseSet_ref_gi0:runs/kpcn_gi0.pt ../Run/Data/DenoiseSet_ref_gi5:runs/kpcn_gi5.pt ...

Each set comes from denoise_capture with ref=<frames> (RT_CAPTURE_REF), so a
pose has the 1-frame noisy input, the 512-frame ReSTIR mean ("clean") and the
reference mean. Sky pixels are left out. The ReSTIR mean has almost no variance
left, so its error against the reference is the bias of the real-time path
(reuse normalization, the firefly clamp at 4, GI path shortening).

PSNRs are on pixels whose reference is <= 1 (peak 1, as in train_kpcn), where
the clamp rarely bites. Energy columns are mean luminance over the reference:
E restir / E kpcn on all pixels; E cl.ref = min(ref, 4) / ref, the part the
clamp alone would remove if every sample equalled the mean (exact for mode 0,
whose reference has no noise); E<=4 = restir / ref on pixels with ref <= 4.
"""
import sys

import numpy as np
import torch

from export_kpcn import KPCN

LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def load(d):
    w, h = map(int, open(f"{d}/info.txt").read().split()[:2])
    n = len(open(f"{d}/poses.txt").read().splitlines())
    for i in range(n):
        p = f"{d}/{i:04d}"
        noisy = np.fromfile(p + "_noisy.f16", np.float16).reshape(h, w, 4)[..., :3].astype(np.float32)
        clean = np.fromfile(p + "_clean.f32", np.float32).reshape(h, w, 3)
        ref = np.fromfile(p + "_ref.f32", np.float32).reshape(h, w, 3)
        albedo = np.fromfile(p + "_albedo.u8", np.uint8).reshape(h, w, 4)
        yield noisy, clean, ref, albedo


@torch.no_grad()
def denoise(model, noisy, albedo):
    x = np.concatenate([noisy, albedo[..., :3].astype(np.float32) / 255.0], -1)
    x = torch.from_numpy(x.transpose(2, 0, 1).copy())[None].cuda()
    return model(x)[0].cpu().numpy().transpose(1, 2, 0)


def psnr(mse):
    return 10 * np.log10(1.0 / mse)


def main():
    print(f"{'set':<22}{'noisy':>7}{'restir':>7}{'kpcn':>7}{'kpcn/cl':>8}"
          f"{'E restir':>9}{'E kpcn':>8}{'E cl.ref':>9}{'E<=4':>7}{'px>4':>7}")
    for arg in sys.argv[1:]:
        d, pt = arg.rsplit(":", 1) if arg.endswith(".pt") else (arg, None)
        model = None
        if pt:
            model = KPCN().cuda().eval()
            model.load_state_dict(torch.load(pt, map_location="cuda"))
        se = np.zeros(4)   # squared error on pixels with ref <= 1: noisy, clean, kpcn vs ref; kpcn vs clean
        en = np.zeros(6)   # luminance: clean, kpcn, ref, min(ref,4), clean and ref on ref<=4 pixels
        cnt = npx = nbig = 0
        for noisy, clean, ref, albedo in load(d):
            m = albedo[..., 3] > 0
            out = denoise(model, noisy, albedo) if model else clean
            rl = ref @ LUM
            lo = m & (ref.max(-1) <= 1.0)
            for k, (a, b) in enumerate([(noisy, ref), (clean, ref), (out, ref), (out, clean)]):
                se[k] += ((a - b)[lo] ** 2).sum()
            cnt += lo.sum() * 3
            ok = m & (ref.max(-1) <= 4.0)
            en += [(clean[m] @ LUM).sum(), (out[m] @ LUM).sum(), rl[m].sum(),
                   (np.minimum(ref, 4.0)[m] @ LUM).sum(), (clean[ok] @ LUM).sum(), rl[ok].sum()]
            npx += m.sum()
            nbig += (m & ~ok).sum()
        p = psnr(se / cnt)
        name = d.rstrip("/").split("/")[-1]
        print(f"{name:<22}{p[0]:7.2f}{p[1]:7.2f}{p[2]:7.2f}{p[3]:8.2f}"
              f"{en[0] / en[2]:9.3f}{en[1] / en[2]:8.3f}{en[3] / en[2]:9.3f}{en[4] / en[5]:7.3f}"
              f"{100 * nbig / npx:6.1f}%")


if __name__ == "__main__":
    main()
