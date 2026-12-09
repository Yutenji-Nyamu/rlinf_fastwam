"""Rank-local deterministic SigLIP features for the immutable size-task frame pool."""
from contextlib import contextmanager

import torch
import torch.distributed as dist


class FrameFeatures:
    def __init__(self, model, limit_gib, shared=None, agreed_shared=False):
        if getattr(model.config, 'sft_image_augmentation', True):
            raise ValueError('Frozen image features require disabled image augmentation')
        tower = model.paligemma_with_expert
        if any(p.requires_grad for p in tower.paligemma.parameters()):
            raise ValueError('Expected frozen PaliGemma vision encoder and projector')
        self.original = tower.embed_image
        self.shared = shared
        self.check_shared_ranks = agreed_shared
        self.limit = int(limit_gib * 2**30)
        self.data = {}
        self.keys = None
        self.batch_count = self.warm_batches = self.stored_bytes = self.h2d_bytes = 0
        self.disabled = False
        tower.embed_image = self.embed

    @contextmanager
    def batch(self, keys):
        if self.check_shared_ranks:
            ready = torch.tensor(int(self.shared is not None), device=torch.cuda.current_device(), dtype=torch.int32)
            dist.all_reduce(ready, op=dist.ReduceOp.MIN)
            self.disabled = not bool(ready.item())
            self.check_shared_ranks = False
        if self.disabled:
            yield
            return
        self.keys = tuple(int(k) for k in torch.as_tensor(keys).tolist())
        self.view = 0
        try:
            # FSDP must enter exactly the same sequence of vision-module collectives on every rank.
            # Preserve the native batch shape and algorithms even on a partial cache miss.
            local_missing = (not self.shared.all_present(self.keys) if self.shared is not None else
                             any((k, view) not in self.data for k in self.keys for view in range(3)))
            control = torch.tensor(int(local_missing), device=torch.cuda.current_device(), dtype=torch.int32)
            dist.all_reduce(control, op=dist.ReduceOp.MAX)
            self.warm = int(control.item()) == 0
            stager = getattr(self, "stager", None)
            self.staged = stager.take(self.keys) if self.warm and stager else None
            self.batch_count += 1
            self.warm_batches += int(self.warm)
            yield
            if self.view != 3:
                raise ValueError(f'Expected three camera feature calls, received {self.view}')
            if not self.warm:
                # Exceeding the limit on one rank turns the cache off for the whole run.
                control.fill_(int(self.disabled))
                dist.all_reduce(control, op=dist.ReduceOp.MAX)
                self.disabled = bool(control.item())
                if self.disabled:
                    self.data.clear()
                    self.stored_bytes = 0
        finally:
            self.keys = None
            self.staged = None

    def embed(self, image):
        if self.keys is None:
            return self.original(image)
        view = self.view
        self.view += 1
        if image.shape[0] != len(self.keys) or image.requires_grad:
            raise ValueError('Unexpected image batch size or trainable image input')
        if self.warm:
            if self.staged is not None:
                value = self.staged[view]
                self.h2d_bytes += value.numel() * value.element_size()
                return value
            host = (self.shared.fetch(self.keys, view) if self.shared is not None else
                    torch.stack([self.data[(k, view)] for k in self.keys]))
            self.h2d_bytes += host.numel() * host.element_size()
            return host.to(image.device)
        features = self.original(image)
        if self.shared is not None:
            self.shared.publish(self.keys, view, features)
            return features
        missing = {k: i for i, k in enumerate(self.keys) if (k, view) not in self.data}
        size = features[0].numel() * features.element_size() * len(missing)
        if self.stored_bytes + size > self.limit:
            self.disabled = True
        if missing and not self.disabled:
            # Only new rows share this CPU allocation; old rows never retain a duplicate batch.
            rows = features[list(missing.values())].detach().to('cpu')
            self.data.update({(k, view): row for k, row in zip(missing, rows.unbind())})
            self.stored_bytes += size
        return features

    def stats(self):
        if self.shared is not None:
            return dict(frames=self.shared.complete_frames(), total=self.shared.total, bank=self.shared.key,
                        opened_frames=self.shared.initial_frames, published_views=self.shared.written,
                        shared=True, batches=self.batch_count, warm_batches=self.warm_batches,
                        h2d_bytes=self.h2d_bytes, disabled=self.disabled)
        return dict(frames=len(self.data)//3, stored_bytes=self.stored_bytes, batches=self.batch_count,
                    warm_batches=self.warm_batches, h2d_bytes=self.h2d_bytes, disabled=self.disabled)
