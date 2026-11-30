"""Make this training job's reset variant from the installed Dojo method."""
import ast
from textwrap import dedent

def setup_module(source):
    nodes = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef) and n.name == "EvalEnv"]
    methods = [m for n in nodes for m in n.body if isinstance(m, ast.FunctionDef) and m.name == "setup_scene"]
    if len(methods) != 1:
        raise ValueError("Could not locate the native Dojo scene setup")
    body = dedent("\n".join(source.splitlines()[methods[0].lineno - 1:methods[0].end_lineno]))
    cadence = "if idx % 5 == 0:"
    if body.count(cadence) != 1 or "for idx in range(200):" not in body:
        raise ValueError("Dojo camera warmup differs from the measured version")
    body = body.replace("def setup_scene(self):", "def setup_scene(self, camera_stride):").replace(cadence, "if idx % camera_stride == 0:")
    return ('"""Generated from the installed RoboDojo EvalEnv.setup_scene by camera_config.py."""\n'
            'from utils.cluttered_generator import UnStableError\n\n' + body + '\n')

def with_camera_setting(entry):
    anchor = "        self.mode = None\n"
    install = '''        if "train_reset_camera_stride" in cfg or "eval_reset_camera_stride" in cfg:
            from camera_warmup import setup_scene
            native_setup = env.setup_scene

            def prepare_scene():
                stride = cfg.get(f"{self.mode}_reset_camera_stride", 5)
                if stride == 5:
                    return native_setup()
                print(f"[dojo-grpo] {self.mode} reset camera stride={stride}", flush=True)
                return setup_scene(env, stride)

            env.setup_scene = prepare_scene
'''
    if install in entry:
        return entry
    if entry.count(anchor) != 1:
        raise ValueError("Expected one native loop mode initializer")
    return entry.replace(anchor, anchor + install, 1)
