"""Compare the pinned support checkout with the installed simulator's actual task and helpers."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def audit(checkout, runtime):
    head = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    result = {'repository': 'RoboTwin-Platform/RoboTwin', 'commit': head, 'sources': {}}
    compare = {
        'script/collect_data.py': [],
        'envs/put_object_cabinet.py': ['play_once','check_success'],
        'envs/_base_task.py': ['move','grasp_actor','choose_grasp_pose','get_grasp_pose',
                              'choose_best_pose','move_by_displacement','place_actor','get_place_pose'],
        'envs/robot/robot.py': ['create_target_pose_list']
    }
    def functions(raw):
        return {node.name: ast.dump(node) for node in ast.walk(ast.parse(raw))
                if isinstance(node, ast.FunctionDef)}
    for name, names in compare.items():
        expected = subprocess.check_output(['git','-C',str(checkout),'show','HEAD:'+name])
        on_disk = (checkout/name).read_bytes()
        assert expected == on_disk
        info = {'original_sha256': sha256(on_disk).hexdigest()}
        result['sources'][name] = info
        if names:
            actual = (runtime/name).read_bytes()
            info['installed_sha256'] = sha256(actual).hexdigest()
            left, right = functions(expected), functions(actual)
            info['matching_function_AST'] = [k for k in names if left[k] == right[k]]
            assert info['matching_function_AST'] == names
    return result


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
