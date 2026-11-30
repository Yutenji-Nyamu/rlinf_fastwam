"""Generate the two measured optimizations for a Dojo training checkout."""
import argparse
import ast
from pathlib import Path
import shutil


def replace_one(source, before, after):
    if source.count(before) != 1:
        raise ValueError("Unexpected native entry: " + before)
    return source.replace(before, after, 1)


def native_fast(original):
    reset = '        self.mode = request["mode"]\n'
    first = '        assert request["mode"] == self.mode, "Mode must be selected by a full reset"\n'
    source = replace_one(original, reset, reset + '''        if self.mode == "train":
            from train_native_fast import prepare_training
            prepare_training(self)
''')
    return replace_one(source, first, first + '''        if self.mode == "train" and getattr(self, "_set_training_velocity", False):
            from train_native_fast import begin_training_actions
            begin_training_actions(self)
''')


def control_methods(patched):
    manager = next(n for n in ast.parse(patched).body if isinstance(n, ast.ClassDef) and n.name == "RobotManager")
    names = {"get_joint", "get_end_effector_real_val", "control_robot"}
    methods = [n for n in manager.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(methods) != 3:
        raise ValueError("Missing measured control methods")
    for function in methods:
        if not any(isinstance(node, ast.Name) and node.id == "_CONTROL_STATE_REUSE" for node in ast.walk(function)):
            raise ValueError(f"The RoboScope control patch is absent from {function.name}")
    return ast.unparse(ast.Module(body=methods, type_ignores=[])) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path, help="Current job's unmodified native_entry.py")
    parser.add_argument("manager", type=Path, help="Copy of the installed robot_manager.py with the measured upstream control patch")
    parser.add_argument("output", type=Path, help="Separate staging directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = native_fast(args.entry.read_text())
    methods = control_methods(args.manager.read_text())
    for name, body in (("training_control_methods.py", methods), ("native_entry.py", source)):
        compile(body, name, "exec")
        (args.output / name).write_text(body)
    shutil.copyfile(Path(__file__).with_name("train_native_fast.py"), args.output / "train_native_fast.py")
