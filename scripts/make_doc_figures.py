"""
Picture for the documentation (Figure 4): the log-mel image the network
"sees" for one real cough from app/samples/sample.wav (Coswara, CC BY 4.0).

    python scripts/make_doc_figures.py     -> docs/source/figures/logmel.png

The image is computed by the SAME front end that is inside the ONNX models
(tynys.frontend.LogMelFrontend), so it is exactly the network's input.
"""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tynys.audio import load_audio                  # noqa: E402
from tynys.frontend import LogMelFrontend           # noqa: E402
from tynys.segment import extract_clips             # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    x = load_audio(ROOT / "app" / "samples" / "sample.wav")
    _, clips, _ = extract_clips(x)
    energy = [float(np.sqrt(np.mean(c ** 2))) for c in clips]
    clip = clips[int(np.argmax(energy))]                       # the loudest cough
    with torch.no_grad():
        image = LogMelFrontend()(torch.from_numpy(clip[None, :].astype(np.float32)))[0, 0].numpy()

    # one hue, light -> dark (teal of the app); low energy = light
    cmap = LinearSegmentedColormap.from_list("tynys", ["#f6f7f7", "#7cc4bb", "#0f766e", "#062e2b"])
    fig = plt.figure(figsize=(86 / 25.4 * 1.4, 72 / 25.4 * 1.4), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image, origin="lower", aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_axis_off()
    out = ROOT / "docs" / "source" / "figures" / "logmel.png"
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out, image.shape)


if __name__ == "__main__":
    main()
