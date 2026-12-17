"""Run the course's scripts/rollout.py unchanged and save one MP4 per evaluated episode.

Usage (inside the simulator container, from the repository root):

    python toy_blocks/rollout_video.py [--video_every 2] [--video_dir outputs/rollout_videos] -- \
        <the normal rollout.py arguments>

Each video shows the policy's own camera inputs, front | wrist side by side, and is
named ep<NNN>_<status>.mp4, where NNN is the 0-based "episode" of the rollout log
(outputs/rollout/<timestamp>.jsonl) and status is succeeded / failed / aborted.
Videos go to <video_dir>/<timestamp of the rollout log>/.

What this changes, and what it does not:
- Scoring, seeds, positions, policy inference and the rollout log are untouched:
  rollout.py's own main() runs; the wrapper only reads the observations it already
  passes to the policy.
- rollout.py always opens a keyboard listener (R = manual reset), which needs an
  app window and crashes with --headless. If no window exists, the wrapper swaps in
  a listener that never resets. That only removes the manual R key.
- Use --num_envs 1. With more envs, an env that finishes early is auto-reset by
  Isaac Lab and its video keeps running until the round ends.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import os
import sys
import traceback
from pathlib import Path

CODECS = ("libx264", "h264", "libopenh264", "mpeg4")
CAMERAS = ("front", "wrist")


def pick_codec() -> str:
    """Return the first encoder that can actually write an MP4 here (checked before Isaac Sim boots)."""
    import av
    import numpy as np

    for name in CODECS:
        try:
            container = av.open(io.BytesIO(), "w", format="mp4")
            stream = container.add_stream(name, rate=30)
            stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
            frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
            container.close()
            return name
        except Exception:
            continue
    raise RuntimeError(f"No working MP4 encoder among {CODECS} in this PyAV build")


class Mp4Writer:
    def __init__(self, path: Path, width: int, height: int, fps: int, codec: str):
        import av

        self._av = av
        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream(codec, rate=fps)
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"
        if codec == "libx264":
            self.stream.options = {"crf": "23", "preset": "veryfast"}
        else:
            self.stream.bit_rate = 6_000_000

    def write(self, rgb) -> None:
        frame = self._av.VideoFrame.from_ndarray(rgb, format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def to_rgb_uint8(image):
    """One env's camera image (torch or numpy, HWC or CHW, uint8 or float) -> contiguous HxWx3 uint8."""
    import numpy as np

    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
        image = image.transpose(1, 2, 0)
    image = image[..., :3]
    if image.dtype != np.uint8:
        scale = 255.0 if float(image.max(initial=0.0)) <= 1.0 else 1.0
        image = np.clip(image * scale, 0, 255).astype(np.uint8)
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    return np.ascontiguousarray(image)


class EpisodeVideos:
    def __init__(self, root: Path, every: int, codec: str, num_envs: int):
        self.root, self.every, self.codec, self.num_envs = root, every, codec, num_envs
        self.fps = max(1, round(60 / every))
        self.dir: Path | None = None
        self.writers: dict[int, tuple[Mp4Writer, Path]] = {}
        self.calls = 0
        self.warned = False

    def start(self, rollout_log_path) -> None:
        self.dir = self.root / Path(rollout_log_path).stem
        self.dir.mkdir(parents=True, exist_ok=True)
        print(f"[rollout_video] videos: {self.dir} (codec {self.codec}, {self.fps} fps)", flush=True)

    def capture(self, obs: dict) -> None:
        if self.dir is None:
            return
        self.calls += 1
        if (self.calls - 1) % self.every:
            return
        images = [obs[name] for name in CAMERAS if name in obs]
        if not images:
            if not self.warned:
                print(f"[rollout_video] no {CAMERAS} images in the observation; keys: {list(obs)}", flush=True)
                self.warned = True
            return
        import numpy as np

        for slot in range(min(int(images[0].shape[0]), self.num_envs)):
            frame = np.concatenate([to_rgb_uint8(image[slot]) for image in images], axis=1)
            if slot not in self.writers:
                part = self.dir / f"slot{slot}.part.mp4"
                height, width = frame.shape[:2]
                self.writers[slot] = (Mp4Writer(part, width - width % 2, height - height % 2, self.fps, self.codec), part)
            writer, _ = self.writers[slot]
            writer.write(np.ascontiguousarray(frame[: frame.shape[0] - frame.shape[0] % 2, : frame.shape[1] - frame.shape[1] % 2]))

    def finish(self, episode: int, status: str) -> None:
        entry = self.writers.pop(episode % self.num_envs, None)
        if entry is None or self.dir is None:
            return
        writer, part = entry
        writer.close()
        final = self.dir / f"ep{episode:03d}_{status}.mp4"
        os.replace(part, final)
        print(f"[rollout_video] saved {final}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video_every", type=int, default=2,
                        help="Keep every Nth policy step (60 Hz); 2 -> 30 fps videos.")
    parser.add_argument("--video_dir", type=Path, default=Path("outputs/rollout_videos"))
    args, forwarded = parser.parse_known_args()
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    if args.video_every < 1:
        parser.error("--video_every must be >= 1")

    repo = Path(__file__).resolve().parents[1]  # this file lives in <repo>/toy_blocks/
    if Path.cwd().resolve() != repo:
        parser.error(f"Run from the repository root: {repo}")
    codec = pick_codec()  # fail now, not after a 2-minute Isaac Sim boot

    script = repo / "scripts" / "rollout.py"
    sys.argv = [str(script), *forwarded]
    spec = importlib.util.spec_from_file_location("_toy_blocks_rollout", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # boots Isaac Sim; rollout.py's main() is not run by this

    num_envs = int(getattr(module.args_cli, "num_envs", 1) or 1)
    if num_envs != 1:
        print("[rollout_video] warning: use --num_envs 1; envs that finish early keep recording", flush=True)
    videos = EpisodeVideos(args.video_dir, args.video_every, codec, num_envs)

    class VideoRolloutLogWriter(module.RolloutLogWriter):
        def __init__(self, path, header):
            super().__init__(path, header)
            videos.start(self.path)

        def write_episode(self, episode, status, *rest, **kwargs):
            super().write_episode(episode, status, *rest, **kwargs)
            videos.finish(episode, status)

    original_preprocess = module.preprocess_obs_dict

    def preprocess_obs_dict(obs_dict, language_instruction):
        videos.capture(obs_dict)
        return original_preprocess(obs_dict, language_instruction)

    class NoKeyboardController:
        reset_state = False

        def reset(self):
            self.reset_state = False

    original_controller = module.Controller

    def controller():
        if module.omni.appwindow.get_default_app_window() is None:
            print("[rollout_video] no app window (headless): manual R reset disabled", flush=True)
            return NoKeyboardController()
        return original_controller()

    original_viewports = module.setup_dual_viewports

    def setup_dual_viewports():
        try:
            original_viewports()
        except Exception as exc:  # viewports are display-only
            print(f"[rollout_video] viewport setup skipped: {exc}", flush=True)

    module.RolloutLogWriter = VideoRolloutLogWriter
    module.preprocess_obs_dict = preprocess_obs_dict
    module.Controller = controller
    module.setup_dual_viewports = setup_dual_viewports

    try:
        module.main()
    except Exception:
        traceback.print_exc()
        # Same as rollout.py: Isaac Sim can hang on shutdown after an error.
        os._exit(1)


if __name__ == "__main__":
    main()
