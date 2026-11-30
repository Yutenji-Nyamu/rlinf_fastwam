"""Enable Dojo's native planner switch only when the run configuration requests it."""
OLD="        env = factory(config, app, **kwargs)"
NEW="""        if cfg.get("need_planner") is False:
            from omegaconf import OmegaConf
            for robot in config.robot.robots:
                OmegaConf.update(robot, "need_planner", False, force_add=True)
        env = factory(config, app, **kwargs)
        if cfg.get("need_planner") is False:
            print(f"[dojo-grpo] joint policy, active cuRobo planners={len(env.robot_manager.planner)}", flush=True)"""

def configured_entry(source):
    if NEW in source:
        return source
    if source.count(OLD)!=1:
        raise ValueError("Expected one native environment constructor")
    return source.replace(OLD,NEW,1)

