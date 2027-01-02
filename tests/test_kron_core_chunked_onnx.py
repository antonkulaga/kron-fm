"""Numerical parity and streaming state for the CPU/ONNX chunked KronLSTM."""
import pytest
import torch

from kron_core.blocks import kronlstm_mixer
from kron_core.onnx import ChunkedKronMixer, PlainKronMixer


def layer_and_inputs():
    torch.manual_seed(13)
    layer = kronlstm_mixer(32, 2, 0).eval()
    x = torch.randn(1, 1, 32).expand(1, 128, 32).contiguous()
    state = torch.zeros(1, 2, 16, 16)
    conv = torch.zeros(1, 96, 4)
    return layer, x, state, conv


@pytest.mark.parametrize("chunk", [16, 32, 64])
@pytest.mark.parametrize("negative,normalize", [(False, True), (True, True), (False, False)])
@torch.no_grad()
def test_repeated_inputs_in_fp32(chunk, negative, normalize):
    layer, x, state, conv = layer_and_inputs()
    layer.allow_neg_eigval, layer.normalize_v = negative, normalize
    # Strong writes and slow decay make the old repeated-squaring inverse lose precision.
    layer.b_proj.weight.zero_()
    if layer.b_proj.bias is not None:
        layer.b_proj.bias.fill_(3.)
    layer.dt_bias.fill_(-9)
    expected = PlainKronMixer(layer)(x, None, state, conv)
    got = ChunkedKronMixer(layer, chunk)(x, state, conv)
    for result, reference in zip(got, expected, strict=True):
        torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_padded_stream_continues_from_last_valid_step():
    layer, _, state, conv = layer_and_inputs()
    stream = torch.randn(2, 23, 32)
    state, conv = state.expand(2, -1, -1, -1), conv.expand(2, -1, -1)
    plain = PlainKronMixer(layer)
    mixer = ChunkedKronMixer(layer, 16)
    valid = torch.arange(16)[None, :] < torch.tensor([[7], [15]])
    first = stream[:, :16].masked_fill(~valid.unsqueeze(2), float("nan"))
    _, memory, cache = mixer(first, state, conv, valid)
    _, kept, kept_conv = mixer(first, memory, cache, torch.zeros_like(valid))
    torch.testing.assert_close(kept, memory)
    torch.testing.assert_close(kept_conv, cache)
    actual = mixer(stream[:, 16:], kept, kept_conv)
    for i, cut in enumerate([7, 15]):
        row = slice(i, i + 1)
        seq = torch.cat((stream[row, :cut], stream[row, 16:]), dim=1)
        y, rec, hist = plain(seq, None, state[row], conv[row])
        for result, reference in zip(actual, (y[:, cut:], rec, hist), strict=True):
            torch.testing.assert_close(result[row], reference, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_exported_padding_mask_changes_with_inputs(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    layer, x, state, conv = layer_and_inputs()
    mixer = ChunkedKronMixer(layer, 32).eval()
    x = x[:, :32]
    valid = torch.ones(1, 32, dtype=torch.bool)
    graph = tmp_path / "masked.onnx"
    names = ["x", "state", "conv", "valid"]
    torch.onnx.export(mixer, (x, state, conv, valid), graph, input_names=names,
                      opset_version=17, dynamo=False)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(graph), opts, providers=["CPUExecutionProvider"])
    valid[:, 19:] = False
    padded = x.masked_fill(~valid.unsqueeze(2), float("nan"))
    inputs = [padded, state, conv, valid]
    got = session.run(None, {k: v.numpy() for k, v in zip(names, inputs, strict=True)})
    expected = PlainKronMixer(layer)(x[:, :19], None, state, conv)
    got[0] = got[0][:, :19]
    for result, reference in zip(got, expected, strict=True):
        torch.testing.assert_close(torch.from_numpy(result), reference, atol=1e-5, rtol=1e-5)
