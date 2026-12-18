"""Create a tiny fake EchoNet-Dynamic folder (pulsing ellipse "hearts") for smoke tests.

    python tests/make_fake_echonet.py /tmp/fake_echonet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd

from echodiff.data import save_video


def make(root, n_videos=12, n_frames=200, fps=50.0, size=112, seed=0):
    rng = np.random.default_rng(seed)
    root = Path(root)
    (root / "Videos").mkdir(parents=True, exist_ok=True)
    files, tracings = [], []
    splits = ["TRAIN"] * (n_videos - 4) + ["VAL"] * 2 + ["TEST"] * 2
    for i in range(n_videos):
        name = f"0XFAKE{i:04d}"
        hr = rng.uniform(60, 100)
        r_max = rng.uniform(22, 28)
        r_min = r_max * rng.uniform(0.6, 0.9)
        ef = 100 * (1 - (r_min / r_max) ** 3)
        t = np.arange(n_frames) / fps
        phase = 0.5 * (1 + np.cos(2 * np.pi * hr / 60 * t))                  # 1 at ED, 0 at ES
        radii = r_min + (r_max - r_min) * phase
        frames = []
        for r in radii:
            img = (rng.normal(40, 10, (size, size))).clip(0, 255).astype(np.uint8)
            cv2.ellipse(img, (56, 56), (int(r * 1.6), int(r * 1.6)), 0, 0, 360, 200, 6)   # "myocardium"
            cv2.ellipse(img, (56, 56), (int(r * 0.8), int(r * 1.4)), 0, 0, 360, 20, -1)   # "LV cavity"
            frames.append(img)
        save_video(root / "Videos" / f"{name}.avi", np.stack(frames), fps)
        files.append({"FileName": name, "EF": ef, "ESV": 0, "EDV": 0, "FrameHeight": size, "FrameWidth": size,
                      "FPS": fps, "NumberOfFrames": n_frames, "Split": splits[i]})
        ed, es = int(np.argmax(radii[:50])), int(np.argmin(radii[:50]))
        for frame in (ed, es):
            a, b = radii[frame] * 0.8, radii[frame] * 1.4
            tracings.append({"FileName": f"{name}.avi", "X1": 56, "Y1": 56 - b, "X2": 56, "Y2": 56 + b, "Frame": frame})
            for y in np.linspace(56 - b * 0.95, 56 + b * 0.95, 20):
                half = a * np.sqrt(max(0.0, 1 - ((y - 56) / b) ** 2))
                tracings.append({"FileName": f"{name}.avi", "X1": 56 - half, "Y1": y, "X2": 56 + half, "Y2": y,
                                 "Frame": frame})
    pd.DataFrame(files).to_csv(root / "FileList.csv", index=False)
    pd.DataFrame(tracings).to_csv(root / "VolumeTracings.csv", index=False)
    return root


if __name__ == "__main__":
    print(make(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake_echonet"))
