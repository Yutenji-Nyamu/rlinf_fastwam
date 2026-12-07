"""Lightweight loopback client. One shared SAM model serves many episode IDs."""
import io
import json
import urllib.request

import numpy as np


class SizeSAMClient:
    def __init__(self, url, timeout_s=60):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s

    def _call(self, operation, meta, **arrays):
        b = io.BytesIO()
        np.savez(b, meta=np.asarray(json.dumps(meta)),
                 **{k: np.asarray(v) for k,v in arrays.items() if v is not None})
        req = urllib.request.Request(self.url+"/"+operation, data=b.getvalue(),
                                     headers={"Content-Type":"application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
            return json.load(response)

    def observe(self, episode_id, rgb, depth=None, K=None, E=None, boxes_xyxy=None):
        return self._call("observe", {"episode_id":str(episode_id),"boxes":boxes_xyxy},
                          rgb=rgb, depth=depth, K=K, E=E)["blocks"]

    def refine(self, rgb, box_xyxy, direct_uv=None):
        """Genuine box prompt. Optionally records the agent's original click alongside it."""
        return self._call("refine", {"box":list(box_xyxy),"direct_uv":direct_uv}, rgb=rgb)

    def reset(self, episode_id):
        return self._call("reset",{"episode_id":str(episode_id)})
