"""Opt-in, collection-only position (and optional lighting) overrides; --print-plan never imports Isaac.

The supplied generate.py accepts only its three registered task IDs. This
adapter leaves that script, state machine and evaluation files unchanged.
Its simulation path is prepared but has not been runtime-validated.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

TASK = "HCIS-ToyBlocksCollection-SingleArm-v0"
OBJECTS = ("green_block", "blue_block", "red_block")


def read_profile(path: Path) -> dict:
    profile = json.loads(path.read_text(encoding="utf-8"))
    if profile["task_id"] != TASK or set(profile["objects"]) != set(OBJECTS):
        raise ValueError("Profile must retain the Toy Blocks task and all three objects")
    if profile["min_distance_m"] != 0.08:
        raise ValueError("Keep the supplied 8 cm separation setting")
    for obj in profile["objects"].values():
        assert len(obj["position"]) == 3 and all(math.isfinite(x) for x in obj["position"])
        assert set(obj["offset_ranges"]) == {"x", "y", "z"}
        for axis, bounds in obj["offset_ranges"].items():
            assert len(bounds) == 2 and all(math.isfinite(x) for x in bounds)
            assert bounds[0] <= bounds[1]
        assert obj["offset_ranges"]["z"] == [0.0, 0.0]
    lighting = profile.get("lighting")
    if lighting is not None:
        if set(lighting) != {"intensity_range", "color_temperature_range"}:
            raise ValueError("lighting needs exactly intensity_range and color_temperature_range")
        for bounds in lighting.values():
            assert len(bounds) == 2 and all(math.isfinite(x) for x in bounds) and 0 < bounds[0] <= bounds[1]
    return profile


def apply_positions(cfg, profile: dict):
    """Mutate one freshly created collection cfg, never an evaluation cfg/file."""
    if set(cfg.tracked_object_names) != set(OBJECTS) or cfg.episode_length_s != 60:
        raise ValueError("Unexpected Toy Blocks configuration; inspect before using adapter")
    events = [getattr(cfg.events, name) for name in dir(cfg.events) if not name.startswith("_")]
    resets = [event for event in events
              if getattr(getattr(event, "func", None), "__name__", "") == "reset_objects_apart"
              and set(getattr(event, "params", {}).get("pose_ranges", {})) == set(OBJECTS)]
    if len(resets) != 1:
        raise ValueError("Expected exactly one three-object position reset event")
    reset = resets[0]
    if reset.params["min_distance"] != profile["min_distance_m"]:
        raise ValueError("Unexpected separation setting; do not silently replace it")
    for name, values in profile["objects"].items():
        getattr(cfg.scene, name).init_state.pos = tuple(values["position"])
    reset.params["pose_ranges"] = {
        name: {axis: tuple(bounds) for axis, bounds in values["offset_ranges"].items()}
        for name, values in profile["objects"].items()
    }
    lighting = profile.get("lighting")
    if lighting is not None:
        lights = [event for event in events
                  if getattr(getattr(event, "func", None), "__name__", "") == "randomize_light"
                  and getattr(event.params.get("asset_cfg"), "name", None) == "rect_light"]
        if len(lights) != 1:
            raise ValueError("Expected exactly one rect_light randomization event")
        lights[0].params["intensity_range"] = tuple(lighting["intensity_range"])
        lights[0].params["color_temperature_range"] = tuple(lighting["color_temperature_range"])
        print(f"[generate_positions] rect_light set to {lighting}", flush=True)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("collection_eval_positions_v1.json"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print-plan", action="store_true", help="Read/validate JSON only; no simulator import")
    mode.add_argument("--execute-sim", action="store_true", help="Future runtime only, after consent/renderer setup")
    parser.add_argument("--recovery", action="store_true", help="Use toy_blocks/recovery_state_machine.py: miss the green bridge on purpose, then re-grasp it")
    parser.add_argument("generate_args", nargs=argparse.REMAINDER, help="Original generate.py arguments after --")
    args = parser.parse_args()
    profile = read_profile(args.config)
    print(json.dumps({"profile": profile, "sha256": hashlib.sha256(args.config.read_bytes()).hexdigest()}, indent=2), flush=True)
    if args.print_plan:
        return
    forwarded = args.generate_args
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    task_index = forwarded.index("--task") if "--task" in forwarded else -1
    if task_index < 0 or task_index + 1 >= len(forwarded) or forwarded[task_index + 1] != TASK:
        parser.error("Pass --task HCIS-ToyBlocksCollection-SingleArm-v0 after --")
    repo = Path(__file__).resolve().parents[1]  # this file lives in <repo>/toy_blocks/
    if Path.cwd().resolve() != repo:
        parser.error(f"Run from the repository root: {repo}")
    script = repo / "scripts" / "datagen" / "generate.py"
    sys.argv = [str(script), *forwarded]
    spec = importlib.util.spec_from_file_location("_toy_blocks_prepared_generate", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # The following line boots the original AppLauncher. This branch is never
    # reached by help, print-plan or offline preparation checks.
    spec.loader.exec_module(module)
    original = module.parse_env_cfg
    if args.recovery:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from recovery_state_machine import ToyBlocksRecoveryStateMachine

        module.TASK_REGISTRY[TASK] = (ToyBlocksRecoveryStateMachine, module.TASK_REGISTRY[TASK][1])
        print("[generate_positions] recovery state machine: deliberate miss + re-grasp of green_block", flush=True)

    def prepared_cfg(task, *rest, **kwargs):
        if task != TASK:
            raise ValueError("This collection adapter cannot run another task")
        return apply_positions(original(task, *rest, **kwargs), profile)

    module.parse_env_cfg = prepared_cfg
    try:
        module.main()
    except BaseException:
        module.simulation_app.close()
        raise


if __name__ == "__main__":
    main()
