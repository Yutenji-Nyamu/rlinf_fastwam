"""Install the optional stage-time advantage in an isolated Dojo RLinf source tree."""
from pathlib import Path
import shutil
import sys


def substitute(text, original, updated):
    if updated in text:
        return text
    if text.count(original) != 1:
        raise ValueError(f"Expected one matching source block: {original!r}")
    return text.replace(original, updated)


def install(source):
    algorithms = source / "rlinf/algorithms"
    stage_file = algorithms / "bottle_stages.py"
    registry = algorithms / "registry.py"
    stage = stage_file.read_text()
    stage = substitute(stage,
        "def stage_advantages(rewards, loss_mask, group_size):",
        "def stage_advantages(rewards, loss_mask, group_size, *, completion_time=False):")
    stage = substitute(stage,
        "    mixed = []\n",
        "    mixed = []\n"
        "    if completion_time:\n"
        "        from .timing_credit import action_progress, completion_time_credit\n"
        "        progress = action_progress(rewards, valid)\n"
        "        timing_groups = []\n")
    stage = substitute(stage,
        "        advantages += chunks * score.reshape(1, batch)",
        "        if completion_time:\n"
        "            extra = completion_time_credit(progress, target, eligible & achieved, score, has_signal)\n"
        "            score = score + extra\n"
        "            timing_groups.append(extra.ne(0).any(-1).sum())\n"
        "        advantages += chunks * score.reshape(1, batch)")
    stage = substitute(stage,
        "    return advantages.unsqueeze(-1), torch.stack(mixed)",
        "    if completion_time:\n"
        "        print('BOTTLE_STAGE_TIME timing_groups=' + str(torch.stack(timing_groups).tolist()), flush=True)\n"
        "    return advantages.unsqueeze(-1), torch.stack(mixed)")

    route = registry.read_text()
    route = substitute(route,
        'if adv_type == "grpo" and kwargs.get("advantage_mode") == "bottle_stages":',
        'if adv_type == "grpo" and kwargs.get("advantage_mode") in ("bottle_stages", "bottle_stage_time"):')
    route = substitute(route,
        'stage_advantages(kwargs["rewards"], kwargs["loss_mask"], kwargs["group_size"])',
        'stage_advantages(kwargs["rewards"], kwargs["loss_mask"], kwargs["group_size"], '
        'completion_time=kwargs["advantage_mode"] == "bottle_stage_time")')
    compile(stage, str(stage_file), "exec")
    compile(route, str(registry), "exec")
    shutil.copyfile(Path(__file__).with_name("timing_credit.py"), algorithms / "timing_credit.py")
    stage_file.write_text(stage)
    registry.write_text(route)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
