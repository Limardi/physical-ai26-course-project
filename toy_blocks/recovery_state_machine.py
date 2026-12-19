"""Recovery demos: the scripted teacher misses the green bridge on purpose, then re-grasps it.

Our ACT policies fail mostly at the first grasp: the gripper lands a few cm off,
nudges or turns the bridge, then hovers. The course teacher never misses, so the
demos never show what to do next. Here the green block's timeline is

    hover -> approach a point 2-3.5 cm off the grasp anchor -> close (a miss that
    may nudge or turn the bridge) -> open and rise -> re-read the bridge pose ->
    approach -> grasp -> lift -> move -> lower -> release

and blue and red run as in the course state machine. All envs share one
timeline (as in the base class), so the miss and the retry are scheduled, not
detected. Recorded actions are the executed ones (the recorder stores what
env.step got), so the miss itself is in the labels too: keep recovery demos a
minority of the training mix.
"""

from __future__ import annotations

import math

import torch

from simulator.datagen.state_machine import toy_blocks_collection as base

MISS_OFFSET_RANGE = (0.02, 0.035)  # m, horizontal offset of the deliberate miss, random direction
RISE_Z = 0.12  # m above the bridge after the miss
CLOSE_MISS_STEPS = 30
OPEN_RISE_STEPS = 90

_NORMAL = ("hover", "approach", "grasp", "lift", "move", "lower", "release")


def recovery_timeline() -> list[tuple[int, str, int]]:
    """(object index, phase, steps) for one episode."""
    hover, approach, grasp, *rest = base._PHASE_DURATIONS_PER_OBJECT
    events = [
        (0, "hover", hover),
        (0, "approach_miss", approach),
        (0, "close_miss", CLOSE_MISS_STEPS),
        (0, "open_rise", OPEN_RISE_STEPS),
        (0, "approach", approach),
        (0, "grasp", grasp),
    ]
    events += [(0, kind, steps) for kind, steps in zip(_NORMAL[3:], rest)]
    for obj_idx in range(1, len(base._OBJECT_NAMES)):
        events += [(obj_idx, kind, steps) for kind, steps in zip(_NORMAL, base._PHASE_DURATIONS_PER_OBJECT)]
    return events


class ToyBlocksRecoveryStateMachine(base.ToyBlocksCollectionStateMachine):
    _TIMELINE = recovery_timeline()
    MAX_STEPS: int = sum(steps for _, _, steps in _TIMELINE) + 100

    def __init__(self) -> None:
        super().__init__()
        self._events_dt = [steps for _, _, steps in self._TIMELINE]
        self._miss_offset_xy: torch.Tensor | None = None

    def reset(self) -> None:
        super().reset()
        self._miss_offset_xy = None

    def _miss_offset(self, num_envs: int, device) -> torch.Tensor:
        if self._miss_offset_xy is None:
            radius = torch.empty(num_envs, device=device).uniform_(*MISS_OFFSET_RANGE)
            angle = torch.empty(num_envs, device=device).uniform_(0.0, 2.0 * math.pi)
            self._miss_offset_xy = torch.stack((radius * torch.cos(angle), radius * torch.sin(angle)), dim=1)
        return self._miss_offset_xy

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        device, num_envs = env.device, env.num_envs
        obj_idx, kind, _ = self._TIMELINE[self._event]
        obj_name = base._OBJECT_NAMES[obj_idx]
        obj_pos_w = env.scene[obj_name].data.root_pos_w.clone()
        obj_quat_w = env.scene[obj_name].data.root_quat_w.clone()
        box_pos_w = env.scene[base._STORAGE_BOX_NAME].data.root_pos_w.clone()

        if self._step_count == 0 and self._event == 0:
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()

        target_quat_w = self._gripper_down_quat_w(
            obj_quat_w, num_envs, device, obj_quat_w.dtype,
            yaw_offset=base._GRASP_YAW_OFFSET_PER_OBJECT.get(obj_name, 0.0),
        )
        # Same grasp anchor and drop point as the base class.
        anchor = base._retreat_xy_toward(obj_pos_w, robot.data.root_pos_w.clone(), base._GRASP_RETREAT_PER_OBJECT.get(obj_name, 0.0))
        dx, dy = base._GRASP_XY_OFFSET_PER_OBJECT.get(obj_name, (0.0, 0.0))
        anchor[:, 0] += dx
        anchor[:, 1] += dy
        drop = box_pos_w.clone()
        ddx, ddy = base._DROP_XY_OFFSET_PER_OBJECT.get(obj_name, (0.0, 0.0))
        drop[:, 0] += ddx
        drop[:, 1] += ddy
        z_close = base._GRASP_Z_AT_CLOSE_PER_OBJECT.get(obj_name, 0.0)

        if kind in ("approach_miss", "close_miss"):
            missed = anchor.clone()
            missed[:, :2] += self._miss_offset(num_envs, device).to(missed.dtype)
            if kind == "approach_miss":
                target, grip = self._phase_approach_object(missed, num_envs, device)
            else:
                target, grip = self._phase_grasp(missed, num_envs, device, z_offset=z_close)
        elif kind == "open_rise":
            target = obj_pos_w.clone()
            target[:, 2] += RISE_Z
            grip = base._constant_gripper(num_envs, device, base._GRIPPER_OPEN)
        elif kind == "hover":
            target, grip = self._phase_move_above_object(obj_pos_w, num_envs, device)
        elif kind == "approach":
            target, grip = self._phase_approach_object(anchor, num_envs, device)
        elif kind == "grasp":
            target, grip = self._phase_grasp(anchor, num_envs, device, z_offset=z_close)
        elif kind == "lift":
            target, grip = self._phase_lift(obj_pos_w, num_envs, device)
        elif kind == "move":
            target, grip = self._phase_move_above_box(drop, num_envs, device)
        elif kind == "lower":
            target, grip = self._phase_lower_to_release(drop, num_envs, device)
        else:
            target, grip = self._phase_retreat(drop, num_envs, device)
        return self._joint_position_franka_action(env, target, target_quat_w, grip)

    def advance(self) -> None:
        if self._episode_done:
            return
        self._step_count += 1
        if self._step_count < self._events_dt[self._event]:
            return
        self._event += 1
        self._step_count = 0
        if self._event >= len(self._events_dt):
            self._episode_done = True
            return
        obj_idx, kind, _ = self._TIMELINE[self._event]
        # New block, or re-grasp after the miss: re-read the (possibly turned) block's yaw.
        if obj_idx != self._current_object_idx or kind == "open_rise":
            self._current_object_idx = obj_idx
            self._initial_ee_pos_w = None
            self._gripper_down_yaw_w = None
            self._gripper_down_yaw_offset_w = None


if __name__ == "__main__":
    # Self-check of the timeline only (no simulator needed beyond importing the base module).
    tl = recovery_timeline()
    assert [k for o, k, _ in tl if o == 0][:6] == ["hover", "approach_miss", "close_miss", "open_rise", "approach", "grasp"]
    assert [k for o, k, _ in tl if o == 1] == list(_NORMAL) and [k for o, k, _ in tl if o == 2] == list(_NORMAL)
    total = sum(s for _, _, s in tl)
    assert total < 60 * 60, total  # fits the 60 s episode at 60 Hz
    print(f"timeline ok: {len(tl)} events, {total} steps = {total / 60:.1f} s")
