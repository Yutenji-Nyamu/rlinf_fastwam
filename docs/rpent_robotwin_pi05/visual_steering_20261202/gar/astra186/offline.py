"""No model calls. Verify both interfaces on all panel IDs with a synthetic clock."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from direct import as_goals, interpolate, parse, planner, play, tcp_xyz
import panel as runner

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"x185"))
from goals186 import sparse

HOME = np.array([[0,0,.9,1,0,0,0,1],[.2,0,.9,1,0,0,0,1]],float)
A = "move(4, 'left', xyz=[0.04,0,0.9])"
B = "move(2, 'left', opening=0)"
BOTH = A+"\nmove(6, 'left', opening=0)"


class Clock:
    def __init__(self):
        self.take_action_cnt = 0
        self.eval_success = False
        self.ee = HOME.copy()
        self.scene = self
        self.settle = 0

    def take_action(self, u, action_type):
        assert u.shape == (16,) and action_type == "ee"
        self.ee = u.reshape(2,8)
        self.take_action_cnt += 1
        self.eval_success = self.take_action_cnt == 6 and abs(u[0]-.04)<1e-8 and u[7]==0

    def step(self):
        self.settle += 1

    def check_success(self):
        assert self.settle == 200
        return self.eval_success


def case(seed):
    return SimpleNamespace(task=Clock(),step=0,limit=160,seed=seed)


def observe(task):
    return np.zeros((3,3,4,3),np.uint8),task.ee,[]


def test_panel(root):
    """Keep panel IDs. Synthetic banks, images, planner and simulator only."""
    p = runner.read(runner.PANEL)
    def digest(d):
        return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
    tasks = []
    for entry in p["tasks"]:
        tasks.append(entry["task"])
        path = root/"tasks"/entry["task"]
        path.mkdir(parents=True)
        data = {}
        for c in entry["cases"]:
            c[2] = digest([c[0]])
            data[str(c[0])] = dict(layout=[c[0]],text="Test",training_episode=c[1])
        entry["bank_sha256"] = digest(data)
        runner.save(path/"bank.json",dict(task=entry["task"],by_seed=data,sha256=digest(data),
                    seeds=list(map(int,data))+list(range(-144,0))))
    runner.save(root/"synthetic.json",p)
    worker = SimpleNamespace(D=root,tasks=tasks,scene=lambda i,s,r,b:case(s),close=lambda ep:None)
    kw = dict(model="offline",effort="mock",single=False,max_turns=1,observe=observe,read_ee=lambda t:t.ee)
    with patch.object(runner,"PANEL",root/"synthetic.json"):
        m = runner.run_panel(worker,lambda obs:BOTH,root/"test",**kw)
        assert m["n"]==240 and m["totals"]["turns"]==240 and m["totals"]["targets"]==480
        assert m["totals"]["stable_success"]==240
        def no_more_calls(obs):
            raise AssertionError("resumed a completed case")
        assert runner.run_panel(worker,no_more_calls,root/"test",**kw)["cases"] == m["cases"]
        with np.load(next((root/"test").rglob("turn-001.npz")),allow_pickle=False) as tape:
            assert tape["rgb"].shape==(3,3,4,3)
            np.testing.assert_allclose(tape["commands"],tape["measured"].reshape(6,16))


def main():
    panel = json.loads((ROOT/"x185/native48.json").read_bytes())["tasks"]
    assert len(panel) == 5
    keys = [(t["task"],r[0]) for t in panel for r in t["cases"]]
    assert all(len(t["cases"])==48 for t in panel) and len(set(keys))==240
    for task,seed in keys:
        for single in [True,False]:
            answers = iter([A,B] if single else [BOTH])
            def probe(config, *, prompt, model, image_bytes, timeout_s, output_schema):
                assert len(image_bytes)==3 and all(im.startswith(b"\x89PNG") for im in image_bytes)
                assert model=="offline" and output_schema["required"]==["code"] and task in prompt
                return json.dumps({"code":next(answers)})
            m = play(case(seed),task,planner(probe,None,"offline"),observe,single=single,max_turns=3)
            assert m["success"] and m["stable"] and m["steps"]==6 and m["targets"]==2
            assert m["turns"] == (2 if single else 1)
    p = parse(A+"\nmove(4,'right',wxyz=[0,1,0,0])\nmove(6,'left',opening=0)",6)
    tape = interpolate(HOME,p)
    np.testing.assert_allclose(tcp_xyz(HOME)[0],[.12,0,.9])
    np.testing.assert_allclose(tcp_xyz(tape[1])[1],[.32,0,.9])
    rotated = HOME.copy()
    rotated[0,3:7]=[2**-.5,0,0,2**-.5]
    np.testing.assert_allclose(tcp_xyz(rotated)[0],[0,.12,.9],atol=1e-8)
    assert (tape[:-1,7]==1).all()
    np.testing.assert_allclose(tape[1,11:15], [2**-.5,2**-.5,0,0])
    np.testing.assert_allclose(tape[-1,[0,7,8,12,15]], [.04,0,.2,1,1])
    # Rotation codec is supplied by xmodel on the server. Exercise xyz and opening as-is here.
    values, mask = sparse(None, list(as_goals([p[0],p[2]],None)))
    assert mask.sum()==4 and np.isclose(values[3,0],.04) and values[5,9]==1
    for bad in ["import os", "move(0,'left',opening=0)", "move(2,'left',xyz=[0,0,1e500])",
                "move(5,'left',opening=2)", "move(2,'right',wxyz=[0,0,0,0])",
                "move(2,'left',xyz=get_truth())", A+"\n"+A, "move(161,'left',opening=0)"]:
        try:
            parse(bad,160)
            raise AssertionError(bad)
        except (ValueError, SyntaxError):
            pass
    rejected = play(case(0),"test",lambda obs:BOTH,observe,single=True,max_turns=1)
    assert rejected["steps"]==0 and rejected["events"][0]["invalid"]
    def timeout(obs):
        raise TimeoutError()
    assert play(case(0),"test",timeout,observe,single=True,max_turns=1)["stop"]=="planner_timeout"
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
        test_panel(Path(folder))
    print("5 x 48 panel IDs x 2 modes. Synthetic timing, motion and parser checks passed. "
          "No Astra requests or simulator episodes.")


if __name__ == "__main__":
    main()
