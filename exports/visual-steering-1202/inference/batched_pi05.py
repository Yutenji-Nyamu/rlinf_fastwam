"""Shared RPent policy service: concurrent B=1 RPC requests, one batched Pi05 worker.

Reuses the accepted model, transforms and H50/M10 ODE sampler. Each request owns
its initial noise seed; batching order does not change its random input.
"""
from __future__ import annotations
import argparse
from concurrent.futures import Future
import json
from pathlib import Path
import queue
import threading
import time
import numpy as np

from robots.robotwin.pi05 import Pi05VLAFacade
from robots.robotwin.visual_guidance import RECEIPT_KEY

REQUEST_KEY = '_collection_request'


class BatchQueue:
    def __init__(self, process, max_batch=32, wait_ms=15):
        self.process, self.max_batch, self.wait_s = process, max_batch, wait_ms / 1000
        self.requests = queue.Queue()
        self.closed = False
        self.thread = threading.Thread(target=self._run, name='pi05-batch-worker', daemon=True)
        self.thread.start()

    def submit(self, obs):
        if self.closed:
            raise RuntimeError('Policy service is closed')
        future = Future()
        self.requests.put((obs, future))
        return future.result(timeout=115)

    def _run(self):
        while True:
            first = self.requests.get()
            if first is None:
                return
            group = [first]
            deadline = time.monotonic() + self.wait_s
            while len(group) < self.max_batch:
                try:
                    item = self.requests.get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if item is None:
                    self.requests.put(None)
                    break
                group.append(item)
            try:
                results = self.process([obs for obs, _ in group])
                if len(results) != len(group):
                    raise RuntimeError('Policy batch returned a different number of rows')
                for (_, future), result in zip(group, results):
                    future.set_result(result)
            except Exception as error:
                for _, future in group:
                    future.set_exception(error)

    def close(self):
        self.closed = True
        self.requests.put(None)
        self.thread.join(timeout=120)


def pack_requests(rows):
    keys = ('main_images', 'wrist_images', 'extra_view_images', 'states', 'task_descriptions')
    out = {}
    for key in keys:
        values = [row[key] for row in rows]
        if all(v is None for v in values):
            out[key] = None
        elif key == 'task_descriptions':
            out[key] = [text for value in values for text in value]
        else:
            out[key] = np.concatenate(values, axis=0)
    if len(out['states']) != len(rows) or len(out['task_descriptions']) != len(rows):
        raise ValueError('Shared service expects one observation per request')
    return out


class BatchedPi05(Pi05VLAFacade):
    def __init__(self, model_path, rlinf_repo, seed, max_batch, wait_ms, metrics):
        super().__init__(model_path, rlinf_repo, seed)
        self.metrics = Path(metrics)
        self.metrics.parent.mkdir(parents=True, exist_ok=True)
        self.batch_id = 0
        self.active_noise = None
        self.original_sampler = self.model.sample_actions

        def sample_with_request_noise(observation, *args, **kwargs):
            if self.active_noise is not None:
                kwargs['noise'] = self.active_noise
            return self.original_sampler(observation, *args, **kwargs)

        self.model.sample_actions = sample_with_request_noise
        self.batches = BatchQueue(self._predict_group, max_batch, wait_ms)

    def _dispatch(self, method, args, kwargs, **context):
        # The queue owns all model mutation. Do not hold RPent's exclusive RPC
        # lock while waiting, which would serialize arrivals before batching.
        if method == 'vla.predict':
            return self.predict(*args, **kwargs)
        return super()._dispatch(method, args, kwargs, **context)

    def predict(self, obs, options=None):
        if options:
            raise ValueError('H50/M10 policy options remain fixed')
        if REQUEST_KEY not in obs:
            raise ValueError('Shared collection requests require a recorded noise seed')
        return self.batches.submit(obs)

    def _predict_group(self, rows):
        import torch
        torch.cuda.set_device(0)
        started = time.monotonic()
        packed = pack_requests(rows)
        inputs = {k: torch.as_tensor(v, device='cuda:0') if isinstance(v, np.ndarray) else v
                  for k, v in packed.items()}
        noise = []
        for row in rows:
            generator = torch.Generator(device='cuda:0')
            generator.manual_seed(int(row[REQUEST_KEY]['noise_seed']))
            noise.append(torch.randn((self.model.config.action_horizon, self.model.config.action_dim),
                                     generator=generator, device='cuda:0', dtype=torch.float32))
        self.active_noise = torch.stack(noise)
        try:
            with torch.inference_mode():
                actions, _ = self.model.predict_action_batch(inputs, mode='eval', compute_values=False)
            actions = actions.detach().cpu().numpy()
        finally:
            self.active_noise = None
        if actions.shape != (len(rows), 50, 14) or not np.isfinite(actions).all():
            raise RuntimeError(f'Invalid policy batch shape/values: {actions.shape}')
        self.batch_id += 1
        elapsed = time.monotonic() - started
        with self.metrics.open('a') as log:
            log.write(json.dumps(dict(time=time.time(), batch_id=self.batch_id, batch_size=len(rows),
                seconds=elapsed, allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                requests=[row[REQUEST_KEY] for row in rows])) + '\n')
        return [dict(action=action, batch_id=self.batch_id, batch_size=len(rows),
                     request=row[REQUEST_KEY]) for row, action in zip(rows, actions)]

    def close(self):
        self.batches.close()
        super().close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--rlinf-repo', type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--max-batch', type=int, default=32)
    p.add_argument('--wait-ms', type=float, default=15)
    p.add_argument('--metrics', type=Path, required=True)
    a = p.parse_args()
    from rpent.utils.rpc.http_rpc import HttpRpcServer
    HttpRpcServer.request_queue_size = 128
    service = BatchedPi05(a.model_path, a.rlinf_repo, a.seed, a.max_batch, a.wait_ms, a.metrics)
    service.serve(transport='http', host='127.0.0.1', port=a.port)


if __name__ == '__main__':
    main()
