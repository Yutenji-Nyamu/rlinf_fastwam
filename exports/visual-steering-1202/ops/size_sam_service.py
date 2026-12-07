"""Loopback RPC for the size-ranking harness. CUDA_VISIBLE_DEVICES pins a physical GPU."""
import argparse
import io
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"inference"))
from size_block_vision import SizeBlockVision, make_predictor, world_from_depth


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--port",type=int,required=True)
    args=parser.parse_args()
    predictor=make_predictor(args.checkpoint, "cuda")
    trackers={}
    lock=Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self,code,data):
            raw=json.dumps(data,allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply(200 if self.path=="/health" else 404,{"model":"SAM2.1-Hiera-Tiny",
                       "tracker_version":4,"episodes":len(trackers)})

        def do_POST(self):
            if self.path not in ("/observe","/refine","/reset"):
                self.reply(404,{"error":"unknown operation"})
                return
            try:
                size=int(self.headers["Content-Length"])
                if not 0<size<=16*1024*1024:
                    raise ValueError("invalid body size")
                with np.load(io.BytesIO(self.rfile.read(size)),allow_pickle=False) as arrays:
                    meta=json.loads(str(arrays["meta"]))
                    with lock, torch.inference_mode():
                        start=perf_counter()
                        if self.path=="/reset":
                            trackers.pop(meta["episode_id"],None)
                            data={"reset":True}
                        elif self.path=="/observe":
                            episode=meta["episode_id"]
                            if episode not in trackers:
                                trackers[episode]=SizeBlockVision(predictor)
                            world=None
                            if "depth" in arrays:
                                world=world_from_depth(arrays["depth"],arrays["K"],arrays["E"])
                            blocks=trackers[episode].observe(arrays["rgb"],meta["boxes"],world)
                            data={"blocks":blocks}
                        else:
                            item=SizeBlockVision(predictor).observe(arrays["rgb"],{"large":meta["box"]})["large"]
                            data={"direct_uv":meta.get("direct_uv"),"point":item,"box":meta["box"]}
                        data["model_ms"]=round(1000*(perf_counter()-start),2)
            except (ValueError, TypeError, KeyError, OSError) as e:
                self.reply(400,{"error":str(e)})
                return
            self.reply(200,data)

        def log_message(self, *args):
            pass

    print(f"SAM2.1 Hiera Tiny listening on 127.0.0.1:{args.port}",flush=True)
    ThreadingHTTPServer(("127.0.0.1",args.port), Handler).serve_forever()

if __name__=="__main__":
    main()
