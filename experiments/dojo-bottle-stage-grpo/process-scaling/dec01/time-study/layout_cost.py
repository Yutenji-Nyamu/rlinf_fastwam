"""Time the installed layout loader and a read of the equivalent cached index on CPU."""
import importlib.util
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    deploy = Path.home() / "deployment-20261201/bottle-time256-56"
    native_cfg = json.loads((deploy / "native-g5.json").read_bytes())
    module = deploy / "source/rlinf/envs/robodojo/protocol.py"
    spec = importlib.util.spec_from_file_location("native_protocol", module)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    rebuild, read = [], []
    with TemporaryDirectory() as cache_dir:
        path = Path(cache_dir) / "pools.json"
        for idx in range(5):
            start = perf_counter()
            result = protocol.layout_pools(native_cfg["layout_root"],native_cfg["task"])
            rebuild.append(perf_counter()-start)
            if idx == 0:
                path.write_text(json.dumps(result))
            start = perf_counter()
            cached = json.loads(path.read_bytes())
            read.append(perf_counter()-start)
            assert cached == result
    print(json.dumps(dict(iterations=len(read), sizes={m:len(p) for m,p in result.items()},
                          scan_median_s=median(rebuild), read_median_s=median(read),
                          gross_savings_per_start_s=median(rebuild)-median(read),
                          all_entries_and_order_equal=True)))
