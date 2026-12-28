"""One denoising step in the X-VLA RT2 domain, with GAR constraints.

Import in the 183 X-VLA runtime. Size conventions: [batch, 160, 20] for
noise/guide/mask, [batch, 16] for RT2 endpose and [batch, 3, h, w, 3] for RGB.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.transform import Rotation

WINDOW, DOMAIN = 160, 6
FINGERS = (9, 19)


def encode(ee):
    """Use the upstream RT2 client's quaternion slots as-is, grippers 1=closed."""
    x = np.asarray(ee)
    assert x.shape[-1] == 16
    pair = x.reshape(-1, 8)
    # Robot uses wxyz physically. This network encodes the same slots with
    # SciPy's default convention, which is undone in the 183 decoder.
    axes = Rotation.from_quat(pair[:, 3:7]).as_matrix()[:, :, :2]
    cols = np.column_stack((pair[:, :3], axes.reshape(-1, 6), 1 - pair[:, 7].clip(0, 1)))
    return cols.astype('f4').reshape(x.shape[:-1] + (20,))


def load(weights):
    from models.modeling_xvla import XVLA
    from models.processing_xvla import XVLAProcessor
    proc = XVLAProcessor.from_pretrained(str(weights), local_files_only=True)
    m = XVLA.from_pretrained(str(weights), torch_dtype=torch.float32, local_files_only=True)
    assert m.num_actions == 30 and m.action_mode == 'ee6d' and not m.transformer.use_hetero_proj
    m.num_actions = m.config.num_actions = WINDOW
    m.vlm.requires_grad_(False).eval()
    return proc, m


class GAR(nn.Module):
    """Trainable partition only. Preserve the domain prompt, input and output rows."""
    def __init__(self, base, context_len):
        super().__init__()
        self.tr = base.transformer
        old = self.tr.pos_emb.detach().clone()
        assert old.shape[1] >= WINDOW+context_len
        with torch.no_grad():
            p = F.interpolate(old[:, :30].transpose(1, 2), size=WINDOW, mode='linear', align_corners=True)
            self.tr.pos_emb[:, :WINDOW].copy_(p.transpose(1, 2))
            self.tr.pos_emb[:, WINDOW:WINDOW+context_len].copy_(old[:, 30:30+context_len])
        self.mask_proj = nn.Linear(20, old.shape[-1], bias=False)
        nn.init.zeros_(self.mask_proj.weight)

    def forward(self, context, state, noise, guide, mask):
        from models.transformer import timestep_embedding
        t = self.tr
        b, n, dim = noise.shape
        assert (n, dim) == (WINDOW, 20) and state.shape == (b, 20)
        assert noise.shape == mask.shape == guide.shape
        d = torch.full((b,), DOMAIN, device=noise.device, dtype=torch.long)
        state, x = state.clone(), noise.clone()
        state[..., FINGERS] = 0.
        x[..., FINGERS] = 0.
        x = torch.where(mask, guide, x)
        tau = timestep_embedding(torch.ones(b, device=x.device), t.dim_time)
        tok = torch.cat((x, state[:, None].expand(-1, n, -1), tau[:, None].expand(-1, n, -1)), -1)
        a = t.action_encoder(tok, d) + self.mask_proj(mask.to(x.dtype))
        h = torch.cat((a, t.vlm_proj(context[0]), t.aux_visual_proj(context[1])), 1)
        h = h + t.pos_emb[:, :h.shape[1]]
        h = torch.cat((h, t.soft_prompt_hub(d).view(b, t.len_soft_prompts, t.hidden_size)), 1)
        for block in t.blocks:
            h = block(h)
        return t.action_decoder(t.norm(h[:, :n]), d)


def loss_parts(pred, target, mask, valid):
    """Restore the public X-VLA loss exactly for full windows without prompts."""
    m = (mask & valid[..., None]).float()

    def neighbor(i):
        return torch.maximum(F.pad(m[:, i:], (0, 0, 0, i)), F.pad(m[:, :-i], (0, 0, i, 0)))

    w = valid[..., None] * (1 + torch.maximum(m, torch.maximum(.75*neighbor(1), .25*neighbor(2))))
    err = (pred.float()-target.float()).square()

    def mean(value, weights):
        return ((value * weights).sum((1, 2))/weights.sum((1, 2)).clamp_min(1)).mean()

    def both(i, j):
        return sum(mean(err[..., k+i:k+j], w[..., k+i:k+j]) for k in (0, 10))

    grip = F.binary_cross_entropy_with_logits(pred.float()[..., FINGERS],
                                              target.float()[..., FINGERS], reduction='none')
    return torch.stack((500 * both(0, 3), 10 * both(3, 9),
                        .5 * sum(mean(grip[..., i:i+1], w[..., k:k+1]) for i, k in enumerate(FINGERS))))


def features(base, ids, images):
    mask = torch.ones(images.shape[:2], dtype=torch.bool, device=images.device)
    ctx = base.forward_vlm(ids, images, mask)
    return ctx['vlm_features'], ctx['aux_visual_inputs']


class Engine:
    def __init__(self, weights, checkpoint, device='cuda:0'):
        self.device = torch.device(device)
        self.proc, self.base = load(weights)
        ck = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        assert ck['version'] == 185 and ck['window'] == WINDOW
        self.step = ck['step']
        self.net = GAR(self.base, sum(ck['context']))
        self.net.load_state_dict(ck['model'], strict=True)
        self.base.eval().to(self.device)
        self.net.eval().to(self.device)

    @torch.inference_mode()
    def predict(self, rgb, ee, text, noise, guide=None, mask=None):
        from PIL import Image
        images = [[Image.fromarray(v) for v in row] for row in rgb]
        inputs = self.proc(images, list(text))
        ids, pix = (inputs[k].to(self.device) for k in ('input_ids', 'image_input'))
        assert inputs['image_mask'].all() and pix.shape[1] == 3
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            ctx = features(self.base, ids, pix)
            return self.from_features(ctx, ee, noise, guide, mask)

    @torch.inference_mode()
    def from_features(self, ctx, ee, noise, guide=None, mask=None):
        x = torch.as_tensor(noise, dtype=torch.float32, device=self.device)
        state = torch.as_tensor(encode(ee), device=self.device)
        if guide is None:
            assert mask is None
            g, m = torch.zeros_like(x), torch.zeros_like(x, dtype=torch.bool)
        else:
            g = torch.as_tensor(guide, dtype=torch.float32, device=self.device)
            m = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            y = self.net(ctx, state, x, g, m).float()
        y[..., FINGERS] = y[..., FINGERS].sigmoid()
        return y.cpu().numpy()
