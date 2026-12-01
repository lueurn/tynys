import numpy as np
import onnxruntime as ort
import torch

from tynys import config as C
from tynys.export import export_onnx
from tynys.models import TynysNet, count_parameters
from tynys.training import load_checkpoint, save_checkpoint


def test_network_shape_and_size():
    net = TynysNet().eval()
    with torch.no_grad():
        out = net(torch.zeros(3, C.CLIP_SAMPLES))
    assert out.shape == (3, 1)
    assert count_parameters(net) < 200_000          # small enough for any phone


def test_checkpoint_round_trip(tmp_path):
    net = TynysNet().eval()
    save_checkpoint(net, tmp_path / "m.pt", {"threshold_logit": 0.25})
    loaded, extra = load_checkpoint(tmp_path / "m.pt")
    x = torch.randn(2, C.CLIP_SAMPLES) * 0.1
    with torch.no_grad():
        assert torch.allclose(net(x), loaded(x), atol=1e-6)
    assert extra["threshold_logit"] == 0.25


def test_onnx_file_gives_the_same_numbers_as_pytorch(tmp_path):
    torch.manual_seed(0)
    save_checkpoint(TynysNet().eval(), tmp_path / "m.pt", {})
    info = export_onnx(tmp_path / "m.pt", tmp_path / "m.onnx")     # asserts parity inside
    assert info["parity_max_abs_diff"] < 1e-3
    session = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    for batch in (1, 10):                                          # batch size is dynamic
        out = session.run(None, {"audio": np.zeros((batch, C.CLIP_SAMPLES), np.float32)})[0]
        assert out.shape == (batch, 1)
