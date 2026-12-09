"""Classify Indian Pines and Pavia University from compressed HINER++ reconstructions."""
import argparse
from contextlib import contextmanager
from functools import partial
import hashlib
import importlib
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import shlex
import struct
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
import warnings
from zipfile import ZipFile

import constriction
import numpy as np
from scipy.io import loadmat, savemat, whosmat
import torch
from torch import nn
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[1]
LEGACY = PROJECT.parent / "hiner"
sys.path.insert(0, str(PROJECT))
sys.path.insert(1, str(LEGACY))

from hnerv_utils import loss_fn
# The shared models also support older timm releases through this import path.
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Importing from timm\.models\.layers is deprecated",
        category=FutureWarning,
        module=r"^timm\.models\.layers$",
    )
    from models.hiner2 import HINER2
    from models.layers import OutImg
from quantization.model_opt import LinearTempDecay
from quantization.quant_model import QuantModule
from quantization.quantizer import AdaRoundQuantizer

# Decoder strides, feature grid, and target 16-bit compression ratio.
SCENES = {
    "indian": ((5, 3, 2, 2), (3, 3), 71),
    "pavia": ((5, 4, 3, 2), (6, 3), 109),
}
SCENE_SHAPES = {"indian": (145, 145, 200), "pavia": (610, 340, 103)}
MODEL_SIZES = {"indian": "0.11", "pavia": "0.46"}
CLASSIFIER_SETTINGS = {"indian": ("Indian", 300, 3), "pavia": ("Pavia", 500, 7)}
STREAM_HEADER = struct.Struct("<4s9H4B2I")
STREAM_MAGIC = b"HAR1"

def load_source(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_scene(path, scene):
    cube = loadmat(path, variable_names=["input"])["input"]
    if cube.shape != SCENE_SHAPES[scene]:
        raise ValueError(f"{path} has shape {cube.shape}, expected {SCENE_SHAPES[scene]}.")
    raw = torch.from_numpy(cube.astype(np.float32)).permute(2, 0, 1).contiguous()
    low = raw.amin((1, 2), keepdim=True)
    span = raw.amax((1, 2), keepdim=True) - low
    if (span <= 0).any() or not torch.isfinite(raw).all():
        raise ValueError(f"{path} must contain finite, nonconstant spectral bands.")
    return (raw - low) / span, low, span


def stock_loader_input(path, output):
    """Give the existing MAT loaders a file with the classification cube last."""
    variables = [name for name, _, _ in whosmat(path)]
    if "input" not in variables:
        raise ValueError(f"{path} must contain an input hyperspectral cube.")
    if variables[-1] == "input":
        return path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    prepared = output / "input" / f"scene-{digest[:16]}.mat"
    if not prepared.exists():
        data = loadmat(path, variable_names=["input", "TR", "TE"])
        ordered = {key: data[key] for key in ("TR", "TE", "input") if key in data}
        prepared.parent.mkdir(parents=True, exist_ok=True)
        pending = prepared.with_suffix(".tmp")
        savemat(pending, ordered, appendmat=False, do_compression=True)
        pending.replace(prepared)
    return prepared


def layout(scene, height, width):
    strides, grid, _ = SCENES[scene]
    factor = math.prod(strides)
    dh, dw = grid[0] * factor - height, grid[1] * factor - width
    return dw // 2, dw - dw // 2, dh // 2, dh - dh // 2


def model_config(scene, bands, width):
    strides, grid, _ = SCENES[scene]
    return SimpleNamespace(
        arch="hiner_modulate", data_type="HSI", embed="pe_1.25_80", ks="0_1_5",
        fc_hw=f"{grid[0]}_{grid[1]}", enc_dim="64_16",
        dec_strds=list(strides), enc_strds=list(strides), reduce=1.2,
        lower_width=8, batchSize=1, quant_embed_bit=6, norm="none",
        act="gelu", conv_type=["convnext", "pshuffel"], out_bias="tanh",
        max_channel=bands - 1, num_blks="1_1", fc_dim=width,
    )


def build_model(scene, bands, width):
    return HINER2(model_config(scene, bands, width))


def transmitted_parameters(model):
    return [
        weight for name, weight in model.named_parameters()
        if name.startswith(("decoder.", "head_layer."))
    ]


def training_annotations(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            data = archive.read("MLRsub_Newdemo/PaviaU_trainall.mat")
        return loadmat(BytesIO(data), variable_names=["trainall"])["trainall"]
    return loadmat(path, variable_names=["trainall"])["trainall"]


def prepare_pavia(args, parser):
    cube = loadmat(args.cube, variable_names=["paviaU"])["paviaU"]
    ground_truth = loadmat(args.ground_truth, variable_names=["paviaU_gt"])["paviaU_gt"]
    annotations = training_annotations(args.training_annotations)
    if cube.shape != (610, 340, 103) or ground_truth.shape != cube.shape[:2]:
        parser.error("Expected a 610 × 340 × 103 Pavia University cube and its 610 × 340 labels.")
    if annotations.shape != (2, 3921) or not np.equal(annotations, np.floor(annotations)).all():
        parser.error("Expected 3,921 integer index and label pairs from PaviaU_trainall.mat.")
    indices, labels = annotations.astype(np.int64)
    if (not ((1 <= indices) & (indices <= ground_truth.size)).all()
            or len(np.unique(indices)) != len(indices) or not ((1 <= labels) & (labels <= 9)).all()):
        parser.error("Training indices must be unique, 1-based positions and labels must be in 1–9.")

    train = np.zeros(ground_truth.size, dtype=np.uint8)
    train[indices - 1] = labels
    train = train.reshape(ground_truth.shape, order="F")
    shared = (ground_truth > 0) & (train > 0)
    if np.any(ground_truth[shared] != train[shared]):
        parser.error("The training annotations conflict with the public ground truth.")
    test = np.where(train == 0, ground_truth, 0).astype(np.uint8)
    if np.count_nonzero(test) != 40002:
        parser.error("Expected 40,002 test pixels after removing the overlapping training positions.")
    args.data.parent.mkdir(parents=True, exist_ok=True)
    savemat(args.data, {"TE": test, "TR": train, "input": cube.astype(np.uint16)}, do_compression=True)
    print(f"Wrote {args.data} with 3,921 training and 40,002 test pixels.")


# Quantization and stream I/O

def decode_embeddings(model, img_embed, t_embed):
    """Decode stored spatial embeddings using the HINER++ decoder layers."""
    output = model.decoder[1](img_embed)
    batch, _, height, width = output.shape
    fc_h, fc_w = model.fc_h, model.fc_w
    output = output.view(batch, -1, fc_h, fc_w, height, width).permute(0, 1, 4, 2, 5, 3)
    output = output.reshape(batch, -1, fc_h * height, fc_w * width)
    for layer in model.decoder[2:]:
        output = layer((output, t_embed))
    return OutImg(model.head_layer(output), model.out_bias)


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.decoder
        self.head = model.head_layer
        # Keep the shared decode implementation without registering the encoder.
        self.decode_bands = partial(decode_embeddings, model)
        self.position = model.pe_embed_t

    def forward(self, positions, embeddings):
        shape = (positions.shape[0], -1, 1, 1)
        spectral = self.decoder[0](self.position(positions[:, None]).float().reshape(shape))
        return self.decode_bands(embeddings, spectral)


def entropy_model(counts):
    return constriction.stream.model.Categorical(counts.astype(np.float32), perfect=False)


def range_pack(symbols, levels):
    counts = np.bincount(symbols, minlength=levels).astype("<u4")
    encoder = constriction.stream.queue.RangeEncoder()
    encoder.encode(symbols, entropy_model(counts))
    return counts, encoder.get_compressed().astype("<u4")


def psnr_from_error(errors):
    return (-10 * errors.clamp_min(1e-12).log10()).mean().item()


def decode_cube(decoder, coordinates, embeddings, spatial, scene):
    height, width = spatial
    left, _, top, _ = layout(scene, height, width)
    latents = embeddings.permute(1, 0, 2, 3)
    with torch.no_grad():
        cubes = [decoder(coord, latent)[:, 0, top:top + height, left:left + width]
                 for coord, latent in zip(coordinates.split(8), latents.split(8), strict=True)]
    return torch.cat(cubes)


def calibrate_cuda_graph(model, gt, outf, loss, iters, weight, b_range, warmup, p, lr):
    """Run the upstream AdaRound objective and calibration order in a CUDA graph."""
    model.set_quant_state(True)
    model.train()
    model.requires_grad_(False)
    weight_quantizers = []
    alphas = []
    for layer in model.modules():
        if not isinstance(layer, QuantModule):
            continue
        for name, tensor in (("weight", layer.org_weight), ("bias", layer.bias)):
            key = f"{name}_quantizer"
            quantizer = AdaRoundQuantizer(getattr(layer, key), tensor.detach(), round_mode="learned_hard_sigmoid")
            quantizer.soft_targets = True
            setattr(layer, key, quantizer)
            alphas.append(quantizer.alpha)
            if name == "weight":
                weight_quantizers.append(quantizer)

    device = alphas[0].device
    model.model.pe_embed.pe_bases = model.model.pe_embed.pe_bases.to(device)
    model.model.pe_embed_t.pe_bases = model.model.pe_embed_t.pe_bases.to(device)
    opt = torch.optim.Adam(alphas, lr=lr, capturable=True, fused=True)
    assert gt.batch_size == 1 and list(gt.dataset.indices) == list(range(len(gt.dataset)))
    ordered = [gt.dataset[i] for i in range(len(gt.dataset))]
    images = torch.stack([sample["img"] for sample in ordered]).to(device).contiguous()
    coordinates = torch.tensor([sample["norm_idx"] for sample in ordered], device=device, dtype=torch.float64)
    image = images[0:1].clone()
    coord = torch.zeros(1, dtype=torch.float64, device=device)
    idx = torch.zeros(1, dtype=torch.long)
    step_index = torch.zeros(1, dtype=torch.long, device=device)
    steps = (iters // len(gt)) * len(gt)
    decay = LinearTempDecay(iters, rel_start_decay=warmup, start_b=b_range[0], end_b=b_range[1])
    exponents = torch.tensor([decay(n) for n in range(1, steps + 1)], device=device)
    factors = torch.tensor([weight if n >= iters * warmup else 0 for n in range(1, steps + 1)], device=device)

    def update():
        opt.zero_grad(set_to_none=True)
        reconstruction = model(image, coord, idx)[0]
        distortion = loss_fn(reconstruction, image, loss)
        b = exponents.index_select(0, step_index).squeeze()
        factor = factors.index_select(0, step_index).squeeze()
        rounding = sum((1 - ((q.get_soft_targets() - 0.5).abs() * 2).pow(b)).sum()
                       for q in weight_quantizers) * factor
        total = distortion + rounding
        total.backward()
        opt.step()
        step_index.add_(1)
        return total, distortion, rounding

    def samples():
        for _ in range(iters // len(gt)):
            yield from gt

    def set_input(batch):
        band = batch["idx"].item()
        image.copy_(images[band:band + 1])
        coord.copy_(coordinates[band:band + 1])

    batches = iter(samples())
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with patch("torch.cuda.synchronize", lambda *args, **kwargs: None):
        with torch.cuda.stream(stream):
            for _ in range(3):
                set_input(next(batches))
                update()
        torch.cuda.current_stream().wait_stream(stream)
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            measured = update()
        for step, batch in enumerate(batches, start=4):
            set_input(batch)
            graph.replay()
            if step % 500 == 0 or step == steps:
                total, rec, rounding = [x.detach().item() for x in measured]
                assert torch.isfinite(measured[0]).item()
                message = f"Total loss: {total:.6f} (rec:{rec:.6f}, round:{rounding:.6f}) count={step} [CUDA graph]"
                print(message, flush=True)
                with (Path(outf) / "eval.txt").open("a") as log:
                    log.write(message + "\n")
    assert step_index.item() == steps
    for quantizer in weight_quantizers:
        quantizer.soft_targets = False


def calibrated_embeddings(args, embeddings, qnn, huffman_runner):
    huffman = importlib.import_module("quantization.huffman")
    captured = []
    underlying = huffman.quant_tensor

    def capture(*values, **kwargs):
        output = underlying(*values, **kwargs)
        width = kwargs.get("bits", values[1] if len(values) > 1 else underlying.__defaults__[0])
        captured.append((output, width))
        return output

    with patch.object(huffman, "quant_tensor", side_effect=capture):
        rate = float(huffman_runner(args, embeddings, qnn))
    (embedding,) = captured
    return rate, embedding


@torch.no_grad()
def hard_symbols(qnn, official):
    entries = []
    for module in (layer for layer in qnn.modules() if isinstance(layer, official.QuantModule)):
        for name, parameter in (("weight", module.org_weight), ("bias", module.bias)):
            quantizer = getattr(module, f"{name}_quantizer")
            quantizer.soft_targets = False
            quantizer(parameter)
            values = quantizer.x_quant
            if not torch.equal(values, values.round()):
                raise ValueError("AdaRound produced a non-integer symbol for the range stream.")
            entries.append((quantizer.n_bits, values.reshape(-1).int().cpu().numpy(),
                            quantizer.delta.flatten().cpu().numpy().astype("<f2"),
                            quantizer.zero_point.flatten().cpu().numpy().astype("u1")))
    return entries


def pack(scene_shape, width, entries, embedding, low, span):
    bands, height, image_width = scene_shape
    bitwidths = {bits for bits, _, _, _ in entries}
    (weight_bits,) = bitwidths
    embedded, embed_bits = embedding
    slots = tuple(embedded["min"].shape) or (1, 1, 1, 1)
    embed_low = embedded["min"].detach().cpu().numpy()
    embed_span = embedded["scale"].detach().cpu().numpy()
    lo_dtype = np.dtype(f"<f{embed_low.dtype.itemsize}")
    scale_dtype = np.dtype(f"<f{embed_span.dtype.itemsize}")
    weights = np.concatenate([symbols for _, symbols, _, _ in entries])
    eindices = embedded["quant"].reshape(-1).int().cpu().numpy()
    counts_w, words_w = range_pack(weights, 2**weight_bits)
    counts_e, words_e = range_pack(eindices, 2**embed_bits)
    header = STREAM_HEADER.pack(STREAM_MAGIC, height, image_width, bands, width, len(entries), *slots, weight_bits, embed_bits,
                         lo_dtype.itemsize, scale_dtype.itemsize, len(words_w), len(words_e))
    side = torch.cat((low.flatten(), span.flatten())).numpy().astype("<f4").tobytes()
    chunks = [header, side, embed_low.astype(lo_dtype).tobytes(), embed_span.astype(scale_dtype).tobytes()]
    for _, _, scales, zero_points in entries:
        chunks.extend((scales.tobytes(), zero_points.tobytes()))
    chunks.extend((counts_w.tobytes(), counts_e.tobytes(), words_w.tobytes(), words_e.tobytes()))
    return b"".join(chunks), weights, eindices


@torch.no_grad()
def read_stream(blob, scene):
    magic, h, w, bands, width, count, e0, e1, e2, e3, wb, eb, ld, sd, nw, ne = STREAM_HEADER.unpack_from(blob)
    if magic != STREAM_MAGIC:
        raise ValueError("Unrecognized official PTQ stream.")
    model = build_model(scene, bands, width).cuda().eval()
    model.pe_embed.pe_bases = model.pe_embed.pe_bases.cuda()
    model.pe_embed_t.pe_bases = model.pe_embed_t.pe_bases.cuda()
    parameters = transmitted_parameters(model)
    if len(parameters) != count:
        raise ValueError("Packed parameter count does not match the decoder.")
    offset = STREAM_HEADER.size

    def read(dtype, size):
        nonlocal offset
        data = np.frombuffer(blob, dtype=dtype, count=size, offset=offset)
        offset += data.nbytes
        return data

    def tensor(dtype, size):
        return torch.from_numpy(read(dtype, size).astype(np.float32)).cuda()

    normalization = read("<f4", 2 * bands).copy()
    shape = (e0, e1, e2, e3)
    embed_low = tensor(f"<f{ld}", math.prod(shape)).reshape(shape)
    embed_scale = tensor(f"<f{sd}", math.prod(shape)).reshape(shape)
    parameter_stats = []
    for parameter in parameters:
        groups = parameter.shape[0] if parameter.ndim > 1 else 1
        parameter_stats.append((tensor("<f2", groups), tensor("u1", groups)))
    wcounts, ecounts = read("<u4", 2**wb), read("<u4", 2**eb)
    weights = constriction.stream.queue.RangeDecoder(read("<u4", nw).astype(np.uint32)).decode(
        entropy_model(wcounts), sum(p.numel() for p in parameters))
    latents = constriction.stream.queue.RangeDecoder(read("<u4", ne).astype(np.uint32)).decode(
        entropy_model(ecounts), bands * 16 * model.fc_h_arg * model.fc_w_arg)
    if offset != len(blob):
        raise ValueError("The official PTQ stream has unused bytes.")
    index = 0
    for parameter, (scale, zero) in zip(parameters, parameter_stats, strict=True):
        size = parameter.numel()
        values = torch.from_numpy(weights[index:index + size].copy()).cuda().reshape(len(scale), -1)
        parameter.copy_(((values - zero[:, None]) * scale[:, None]).reshape_as(parameter))
        index += size
    embedded = torch.from_numpy(latents.copy()).cuda().reshape(bands, 16, model.fc_h_arg, model.fc_w_arg)
    return model, (embedded * embed_scale + embed_low).permute(1, 0, 2, 3).contiguous(), (
        embed_low, embed_scale, eb), weights, latents, normalization, (bands, h, w)


def load_regression_checkpoint(path, scene):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = checkpoint["state_dict"]
    width = weights.get("decoder.1.conv.downconv.weight")
    if (checkpoint.get("codec", "hiner2") != "hiner2" or checkpoint.get("scene", scene) != scene
            or "decoder.0.2.weight" not in weights or width is None or checkpoint["epoch"] < 1):
        raise ValueError("An HINER2 regression checkpoint for the selected scene is required.")
    return {"width": width.shape[0], "official_regression": "codec" not in checkpoint, **checkpoint}


def export_compressed_checkpoint(args, official, state, original, low, span):
    bands, height, width = original.shape
    strides, grid, target_cr = SCENES[args.scene]
    checkpoint = args.checkpoint.resolve()
    checkpoint_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    official_builder = official.HINER2
    official_evaluate = official.evaluate
    official_huffman = official.huffman_coding
    fp32_psnr = None

    def build(cli):
        cli.fc_dim = state["width"]
        model = official_builder(cli)
        model.register_load_state_dict_post_hook(verify_keys)
        reference = [p.shape for p in transmitted_parameters(build_model(args.scene, bands, state["width"]))]
        if [p.shape for p in transmitted_parameters(model)] != reference:
            raise ValueError("Official compression geometry differs from the regression checkpoint.")
        return model

    def verify_keys(_model, status):
        if status.missing_keys or status.unexpected_keys:
            raise ValueError(f"Incompatible regression checkpoint: {status}.")

    def evaluate(model, loader, *settings):
        nonlocal fp32_psnr
        if fp32_psnr is not None:
            return official_evaluate(model, loader, *settings)
        predictions = []

        def capture(_model, _inputs, outputs):
            predictions.append(outputs[0].detach())

        with model.register_forward_hook(capture):
            result = official_evaluate(model, loader, *settings)
        left, _, top, _ = layout(args.scene, height, width)
        crop = torch.cat(predictions)[:, 0, top:top+height, left:left+width]
        fp32_psnr = psnr_from_error((crop - original.cuda()).square().mean((1, 2)))
        return result

    @torch.no_grad()
    def export(cli, embeddings, qnn):
        reported, embedding = calibrated_embeddings(cli, embeddings, qnn, official_huffman)
        entries = hard_symbols(qnn, official)
        huffman_bpp = float(official_huffman(cli, embeddings, qnn))
        stream, expected_w, expected_e = pack(original.shape, state["width"], entries, embedding, low, span)
        path = args.output / f"{args.scene}-hiner2.official-range"
        pending_stream = path.with_suffix(".official-range.tmp")
        pending_stream.write_bytes(stream)
        restored, latents, _, symbols_w, symbols_e, normalization, shape = read_stream(pending_stream.read_bytes(), args.scene)
        np.testing.assert_array_equal(symbols_w, expected_w)
        np.testing.assert_array_equal(symbols_e, expected_e)
        np.testing.assert_array_equal(normalization, torch.cat((low.flatten(), span.flatten())).numpy())
        if shape != original.shape:
            raise ValueError("Stored geometry disagrees with the original scene.")
        coordinates = torch.arange(bands, device="cuda", dtype=torch.float64) / bands
        reconstructed = decode_cube(Decoder(restored), coordinates, latents, (height, width), args.scene)
        ref = qnn.model
        ref.pe_embed_t.pe_bases = ref.pe_embed_t.pe_bases.cuda()
        reference = decode_cube(Decoder(ref), coordinates, latents, (height, width), args.scene)
        torch.testing.assert_close(reconstructed, reference, rtol=2e-4, atol=2e-5)
        file_bytes = pending_stream.stat().st_size
        summary = dict(scene=args.scene, codec="hiner2", codec_epoch=state["epoch"], codec_width=state["width"],
                       quantization="official HINER++ channelwise MinMax and AdaRound",
                       entropy_coder="range coding", raw_bits=16, target_cr=target_cr,
                       target_bytes=int(2*original.numel()/target_cr), stream_bytes=file_bytes,
                       checkpoint_sha256=checkpoint_digest, stream_sha256=hashlib.sha256(stream).hexdigest(),
                       bpppb=8*file_bytes/original.numel(), cr=2*original.numel()/file_bytes,
                       decoder_bits=entries[0][0], embedding_bits=embedding[1],
                       decoder_params=len(expected_w), embedding_params=len(expected_e),
                       calibration_steps=(5000 // bands) * bands,
                       calibration_execution="cuda_graph" if args.cuda_graph else "released_eager",
                       official_regression_coordinates=state.get("official_regression", False),
                       official_huffman_padded_bpppb_as_reported=reported,
                       official_huffman_padded_bpppb_hard_symbols=huffman_bpp,
                       psnr_fp32=fp32_psnr, psnr_regression_checkpoint_log=state.get("psnr"),
                       psnr_quantized=psnr_from_error((reconstructed-original.cuda()).square().mean((1, 2))))
        destination = path.with_suffix(".json")
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        pending_stream.replace(path)
        temporary.replace(destination)
        print(summary, flush=True)
        return huffman_bpp

    factor = math.prod(strides)
    model_count = sum(p.numel() for p in transmitted_parameters(build_model(args.scene, bands, state["width"])))
    total = (model_count + bands * 16 * math.prod(grid)) / 1e6
    argv = [str(official.__file__), "--data_path", str(args.data.resolve()),
            "--weight", str(checkpoint), "--outf", str((args.output / "official-logs").resolve()),
            "--vid", args.scene, "--data_type", "HSI", "--embed", "pe_1.25_80",
            "--crop_list", f"{grid[0]*factor}_{grid[1]*factor}", "--ori_shape", f"{height}_{width}_{bands}",
            "--resize_list", "-1", "--arch", "hiner_modulate", "--conv_type", "convnext", "pshuffel",
            "--act", "gelu", "--norm", "none", "--loss", "Fusion10_freq", "--enc_dim", "64_16",
            "--fc_hw", f"{grid[0]}_{grid[1]}", "--reduce", "1.2", "--dec_strds", *map(str, strides),
            "--ks", "0_1_5", "--data_norm", "-1", "--modelsize", str(total), "--lower_width", "8",
            "--print-freq", "1000", "-e", str(state["epoch"]), "-b", "1", "-j", "0"]
    overrides = dict(HINER2=build, evaluate=evaluate, huffman_coding=export)
    if args.cuda_graph:
        overrides["model_reconstruction"] = calibrate_cuda_graph
    with patch.object(sys, "argv", argv), patch.multiple(official, **overrides):
        official.main()


# Shared Header and SpectralFormer training

@contextmanager
def module_aliases(**aliases):
    previous = {name: sys.modules.get(name) for name in aliases}
    sys.modules.update(aliases)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name)
            else:
                sys.modules[name] = module


def package(name, path):
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py", submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def upstream_classifier():
    try:
        from timm.layers import helpers
    except ImportError:
        from timm.models.layers import helpers

    models = package("github_hiner_models", LEGACY / "models")
    data = package("github_hiner_data", LEGACY / "data")
    with module_aliases(models=models, data=data, **{"timm.models.layers.helpers": helpers}):
        return load_source("github_train_hiner_cls", LEGACY / "train_hiner_cls.py")


def fast_train_hat(input_normalize, height, width, band, train_point, patch=5, band_patch=3):
    positions = torch.as_tensor(train_point, device=input_normalize.device)
    indices = patch_indices(positions, height, width, patch)
    radius = band_patch // 2
    left = range(-radius, 0) if patch == 1 else range(-1, -radius - 1, -1)
    offsets = [*left, 0, *range(1, radius + 1)]
    pixels = input_normalize.reshape(height * width, band)[indices]
    return spectral_patches(pixels, offsets).transpose(1, 2).contiguous()


def patch_indices(positions, height, width, patch_size):
    offsets = torch.arange(patch_size, device=positions.device) - patch_size // 2
    rows = positions[:, 0, None] + offsets
    cols = positions[:, 1, None] + offsets
    rows = torch.where(rows < 0, -rows - 1, torch.where(rows >= height, 2 * height - rows - 1, rows))
    cols = torch.where(cols < 0, -cols - 1, torch.where(cols >= width, 2 * width - cols - 1, cols))
    return (rows[:, :, None] * width + cols[:, None, :]).flatten(1)


def spectral_patches(pixels, offsets):
    bands = [pixels.roll(-offset, dims=-1) if offset else pixels for offset in offsets]
    return torch.cat(bands, dim=1).transpose(1, 2).contiguous()


class LegacyHINER2(HINER2):
    """Adapt the legacy coder call and cache fixed integer-band reconstructions."""
    def __init__(self, args, compressed, use_isi):
        super().__init__(args)
        self.bands = args.max_channel + 1
        self.compressed = compressed
        self.use_isi = use_isi
        self.cache = {}

    def load_state_dict(self, state_dict, *args, **kwargs):
        self.cache.clear()
        return super().load_state_dict({**state_dict, **self.compressed[0]}, *args, **kwargs)

    def forward(self, image, positions, input_embed=None):
        position = float(positions.item())
        band = min(self.bands - 1, max(0, round(position * self.bands)))
        nominal = not self.use_isi or position == band / self.bands
        key = (band, input_embed is not None)
        if nominal and key in self.cache:
            return self.cache[key]
        _, latents, minimum, step, levels = self.compressed
        start = time.perf_counter()
        if nominal:
            embedding = latents[band:band + 1]
            if not self.use_isi:
                positions = positions.new_full(positions.shape, band / self.bands)
        else:
            value = self.encoder(self.pe_embed(positions[:, None]).float())
            value = value.reshape(1, 16, self.fc_h_arg, self.fc_w_arg)
            lower = minimum if minimum.size(0) == 1 else minimum[band:band + 1]
            delta = step if step.size(0) == 1 else step[band:band + 1]
            embedding = ((value - lower) / delta.clamp_min(1e-10)).round().clamp(0, levels - 1) * delta + lower
        spectral = self.decoder[0](self.pe_embed_t(positions[:, None]).float().reshape(1, -1, 1, 1))
        prediction = decode_embeddings(self, embedding, spectral)
        result = prediction, [embedding], time.perf_counter() - start
        if nominal:
            self.cache[key] = result
        return result


def stream_inputs(path, scene, checkpoint_path, checkpoint):
    blob = path.read_bytes()
    stream_digest = hashlib.sha256(blob).hexdigest()
    metadata = path.with_suffix(".json")
    if metadata.is_file():
        stats = json.loads(metadata.read_text())
        if (stats.get("stream_sha256", stream_digest) != stream_digest
                or (checkpoint_path is not None and "checkpoint_sha256" in stats and stats["checkpoint_sha256"] !=
                    hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest())):
            raise ValueError("The stream metadata does not match the selected stream or regression checkpoint.")
    decoder, embeddings, (minimum, scale, bits), _, _, _, shape = read_stream(blob, scene)
    params = {name: tensor for name, tensor in decoder.state_dict().items() if not name.startswith("encoder.")}
    height, width, bands = SCENE_SHAPES[scene]
    if shape != (bands, height, width):
        raise ValueError("The code stream geometry does not match the selected scene.")
    if checkpoint is not None and any(name not in checkpoint or checkpoint[name].shape != tensor.shape
                                      for name, tensor in params.items()):
        raise ValueError("The code stream does not match the selected regression checkpoint.")
    return (params, embeddings.permute(1, 0, 2, 3), minimum, scale, 2 ** bits), stream_digest


def classifier_models(upstream, args, bands, classes):
    header = upstream.Header(in_features=bands, out_features=bands)
    classifier = upstream.ViT(
        image_size=args.patches, near_band=args.band_patches, num_patches=bands,
        num_classes=classes, dim=64, depth=5, heads=4, mlp_dim=8, dropout=0.1,
        emb_dropout=0.1, mode=args.mode,
    )
    return header, classifier


def spatial_patch_orientations(patch, device):
    grid = torch.arange(patch * patch, device=device).reshape(patch, patch)
    return torch.stack([
        torch.rot90(view, turns) for view in (grid, grid.flip(-1)) for turns in range(4)
    ]).flatten(1)


@torch.no_grad()
def test_spatial_evaluation(best, last, output, upstream, args):
    upstream.seed_all(args.seed)
    cube = torch.load(best.with_name("test_cube.pth"), map_location="cpu", weights_only=True).cuda()
    mask = upstream.loadmat(LEGACY / args.data_path, variable_names=["TE", "TR"])
    test = mask["TE"] > 0
    labels = mask["TE"][test].astype(int) - 1
    test = torch.as_tensor(test, device=cube.device)
    height, width = test.shape
    bands = cube.shape[0]
    classes = int(mask["TR"].max())
    header, classifier = classifier_models(upstream, args, bands, classes)
    header.cuda().eval()
    classifier.cuda().eval()
    orientations = spatial_patch_orientations(args.patches, cube.device)
    points = torch.arange(height * width, device=cube.device)
    points = torch.stack((points // width, points % width), dim=1)
    result = dict(test_samples=len(labels), checkpoints={})
    method_labels = {
        "plain": "Plain inference",
        "plain_smooth3x3": "3 x 3 smoothing",
        "tta8": "8-direction TTA",
        "tta8_smooth3x3": "8-direction TTA + smoothing",
    }
    columns = f"{'Method':<30} {'OA':>8} {'AA':>8} {'Kappa':>8}"
    print(f"Evaluating {len(labels):,} labeled test pixels.\n", flush=True)
    for role, title, path in (("best", "Best checkpoint", best), ("last", "Final checkpoint", last)):
        if path is None:
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        header.load_state_dict(state["header"])
        classifier.load_state_dict(state["classifier"])
        reconstructed = upstream.crop(header(cube, lambda_rd=cube.new_tensor([2e-5])), height, width)
        reconstructed = reconstructed.squeeze(1).permute(1, 2, 0)
        plain, tta = [], []
        for batch in points.split(args.batch_size):
            patches = fast_train_hat(reconstructed, height, width, bands, batch, args.patches, args.band_patches)
            patches = patches.transpose(1, 2).contiguous()
            base = classifier(patches).softmax(1)
            total = base.clone()
            groups = patches.unflatten(-1, (args.band_patches, args.patches ** 2))
            for orientation in orientations[1:]:
                transformed = groups.index_select(-1, orientation).flatten(-2)
                total.add_(classifier(transformed).softmax(1))
            plain.append(base)
            tta.append(total / len(orientations))
        metrics = {}
        for name, chunks in (("plain", plain), ("tta8", tta)):
            field = torch.cat(chunks).reshape(height, width, classes)
            smooth = F.avg_pool2d(field.permute(2, 0, 1)[None], 3, stride=1, padding=1, count_include_pad=False)
            for method, values in ((name, field), (f"{name}_smooth3x3", smooth[0].permute(1, 2, 0))):
                prediction = values[test].argmax(1).cpu().numpy()
                oa, aa, kappa, per_class = upstream.output_metric(labels, prediction)
                metrics[method] = dict(oa=float(oa), aa=float(aa), kappa=float(kappa),
                                       per_class=per_class.tolist())
        report = dict(path=str(path), epoch=state["epoch"], logged_oa=state.get("oa"), metrics=metrics)
        result["checkpoints"][role] = report
        rows = [f"{title} (epoch {report['epoch']})", columns, "-" * len(columns)]
        for method, scores in metrics.items():
            rows.append(
                f"{method_labels[method]:<30} {scores['oa']:>8.2%} {scores['aa']:>8.2%} {scores['kappa']:>8.4f}"
            )
        print("\n".join(rows), end="\n\n", flush=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output)
    print(f"Saved full results to {output}", flush=True)


def stable_content_angle(x, y):
    """Keep the CAM value and use a zero subgradient at its endpoints."""
    x = x.view(x.size(0), -1)
    y = y.view(y.size(0), -1)
    cosine = torch.sum(x * y, dim=1) / (torch.norm(x, dim=1) * torch.norm(y, dim=1))
    cosine = cosine.clamp(-1, 1)
    endpoint = cosine.abs() == 1
    angle = torch.where(endpoint, cosine.detach().acos(), cosine.masked_fill(endpoint, 0.0).acos())
    return (angle * (180.0 / math.pi)).mean()


@torch.no_grad()
def reconstruct_epoch(coder, loader, bands, use_isi):
    clean, perturbed, indices = [], [], []
    for sample in loader:
        position = sample["norm_idx"].cuda()
        apply_noise = torch.tensor(1, dtype=float).uniform_(0, 1) > 0.5
        noise = position.clone().uniform_(-0.1 / bands, 0.1 / bands).clamp_(0, 1)
        indices.append(sample["idx"])
        prediction = coder(None, position)[0]
        clean.append(prediction)
        if use_isi:
            perturbed.append(coder(None, position + noise)[0] if apply_noise else prediction)
    band_ids, order = torch.cat(indices).sort()
    if not torch.equal(band_ids, torch.arange(bands)):
        raise ValueError("The classification cube must contain each spectral band exactly once.")
    order = order.cuda()
    nominal = torch.cat(clean).index_select(0, order)
    return nominal, torch.cat(perturbed).index_select(0, order) if use_isi else nominal


class TestPatches(torch.utils.data.Dataset):
    def __init__(self, cube, points, labels, args):
        self.cube = cube
        self.points = points
        self.labels = labels
        self.args = args

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        features = fast_train_hat(self.cube, *self.cube.shape, self.points[indices],
                                  self.args.patches, self.args.band_patches).transpose(1, 2)
        return list(zip(features.unbind(), self.labels[indices].unbind(), strict=True))


def save_checkpoint(state, path):
    pending = path.with_suffix(".pending")
    torch.save(state, pending)
    pending.replace(path)


def train_classifier(scene, data, checkpoint_path, stream, output, args):
    upstream = upstream_classifier()
    regression = load_regression_checkpoint(checkpoint_path, scene) if checkpoint_path is not None else None
    if args.isi_cutoff > 1 and regression is None:
        raise ValueError("ISI requires a matching regression checkpoint.")
    weights = regression["state_dict"] if regression is not None else None
    compressed, digest = stream_inputs(stream, scene, checkpoint_path, weights)
    height, width, bands = SCENE_SHAPES[scene]
    left, right, top, bottom = layout(scene, height, width)
    upstream.seed_all(args.seed)
    dataset = upstream.HSIDataSet(SimpleNamespace(
        data_path=str(data), crop_list=f"{height + top + bottom}_{width + left + right}",
        resize_list="-1", shuffle=False,
    ))
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=4, pin_memory=True,
                                         worker_init_fn=upstream.worker_init_fn)
    masks = loadmat(data, variable_names=["TR", "TE"])
    train_mask, test_mask = masks["TR"], masks["TE"]
    classes = int(train_mask.max())
    train_points, test_points, *_ = upstream.chooose_train_and_test_point(
        train_mask, test_mask, train_mask + test_mask, classes,
    )
    y_train = torch.tensor(train_mask[tuple(train_points.T)].astype(np.int64) - 1)
    y_test = torch.tensor(test_mask[tuple(test_points.T)].astype(np.int64) - 1)

    model_width = compressed[0]["decoder.1.conv.downconv.weight"].shape[0]
    coder = LegacyHINER2(model_config(scene, bands, model_width), compressed, args.isi_cutoff > 1)
    status = coder.load_state_dict(weights if weights is not None else {}, strict=weights is not None)
    if status.unexpected_keys or any(not name.startswith("encoder.") for name in status.missing_keys):
        raise ValueError(f"Incomplete decoder in compressed stream: {status}.")
    header, classifier = classifier_models(upstream, args, bands, classes)
    beta = torch.tensor([2e-5], device="cuda")
    coder.cuda().eval()
    header.cuda()
    classifier.cuda()
    criterion = nn.CrossEntropyLoss().cuda()
    optimizer = torch.optim.Adam(
        list(header.parameters()) + list(classifier.parameters()), lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    sampler = torch.Generator().manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
    orientations = spatial_patch_orientations(args.patches, beta.device)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs + 100)

    directory = output / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    last_path = directory / "last.pth"
    best_path = directory / "best_oa.pth"
    cube_path = directory / "test_cube.pth"
    manifest = output / "classification.json"
    config = dict(vars(args), weight=str(checkpoint_path))
    start_epoch, best_oa = 0, -1
    if last_path.is_file():
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        old_manifest = json.loads(manifest.read_text()) if manifest.is_file() else {}
        previous_digest = saved.get("stream_sha256", old_manifest.get("stream_sha256", digest))
        if saved["config"] != config or previous_digest != digest or not 0 <= saved["epoch"] <= args.epochs:
            raise ValueError(f"Classification training state does not match this run: {last_path}.")
        header.load_state_dict(saved["header"])
        classifier.load_state_dict(saved["classifier"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        sampler.set_state(saved["sampler_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        random.setstate(saved["python_rng"])
        np_rng = saved["numpy_rng"]
        np.random.set_state((np_rng[0], np.asarray(np_rng[1], dtype=np.uint32), *np_rng[2:]))
        start_epoch = saved["epoch"]
        if best_path.is_file():
            previous = torch.load(best_path, map_location="cpu", weights_only=True)
            if previous["epoch"] <= start_epoch:
                best_oa = previous["oa"]
        print(f"Resuming classification after epoch {start_epoch}.", flush=True)

    steps = math.ceil(len(y_train) / args.batch_size)
    manifest.write_text(json.dumps(dict(
        scene=scene, regression_epochs=regression["epoch"] if regression is not None else None,
        codec_checkpoint=str(checkpoint_path) if checkpoint_path is not None else None,
        stream=str(stream), stream_sha256=digest, stream_bytes=stream.stat().st_size,
        classification_epochs=args.epochs, classifier_updates_per_epoch=steps,
        start_epoch=start_epoch, config=config,
    ), indent=2) + "\n")
    print(f"Classification batches per epoch: {steps} for {len(y_train)} labeled samples", flush=True)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        evaluate = epoch % args.eval_freq == 0 or args.epochs - epoch + 1 in (1, 3, 5, 7, 10, 15, 20, 25, 35)
        clean, reconstruction = reconstruct_epoch(coder, loader, bands, epoch < args.isi_cutoff)
        header.train()
        classifier.train()
        batches = torch.randperm(len(y_train), generator=sampler).split(args.batch_size)
        for step, batch in enumerate(batches, 1):
            optimizer.zero_grad()
            rec = header(reconstruction, lambda_rd=beta)
            if evaluate and step == steps:
                # Match the reported protocol's Header snapshot before the final batch update.
                with torch.no_grad():
                    test_cube = upstream.crop(header(clean, lambda_rd=beta), height, width).squeeze(1).permute(1, 2, 0)
                    test_header = {name: value.detach().to("cpu", copy=True)
                                   for name, value in header.state_dict().items()}
            cam = stable_content_angle(rec, reconstruction)
            l1 = F.l1_loss(rec, reconstruction, reduction="none").flatten(1).mean(1)
            rec_loss = (0.005 * cam + 0.5 * l1).mean()
            cube = upstream.crop(rec, height, width).squeeze(1).permute(1, 2, 0)
            patches = fast_train_hat(cube, height, width, bands, train_points[batch.numpy()],
                                     args.patches, args.band_patches).transpose(1, 2)
            ids = torch.randint(len(orientations), (len(batch),), device=beta.device)
            groups = patches.unflatten(-1, (args.band_patches, args.patches ** 2))
            transformed = groups.gather(-1, orientations[ids, None, None, :].expand_as(groups)).flatten(-2)
            loss = 0.4 * criterion(classifier(transformed), y_train[batch].cuda()) + rec_loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        scheduler.step()
        print(f"Epoch {epoch}/{args.epochs} | Loss {loss.item():.4f} | LR {optimizer.param_groups[0]['lr']:.3g}",
              flush=True)
        if evaluate:
            classifier.eval()
            test_loader = torch.utils.data.DataLoader(
                TestPatches(test_cube, test_points, y_test, args), batch_size=args.batch_size, shuffle=True,
            )
            with torch.no_grad():
                labels, predictions = upstream.valid_epoch(classifier, test_loader, criterion, optimizer)
            oa, aa, kappa, _ = upstream.output_metric(labels, predictions)
            # Preserve the two CPU draws used to seed the former diagnostic data iterators.
            for _ in range(2):
                torch.empty((), dtype=torch.int64).random_()
            print(f"Epoch {epoch} | OA {oa:.4f} | AA {aa:.4f} | Kappa {kappa:.4f}", flush=True)
            if oa > best_oa:
                if not cube_path.is_file():
                    save_checkpoint(clean.cpu(), cube_path)
                save_checkpoint(dict(epoch=epoch, oa=float(oa), aa=float(aa), kappa=float(kappa),
                                     header=test_header, classifier=classifier.state_dict()), best_path)
                best_oa = oa
                print(f"Saved best OA checkpoint at epoch {epoch}.", flush=True)
        np_rng = np.random.get_state()
        save_checkpoint(dict(
            epoch=epoch, config=config, stream_sha256=digest, header=header.state_dict(),
            classifier=classifier.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            sampler_rng=sampler.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
            python_rng=random.getstate(), numpy_rng=(np_rng[0], np_rng[1].tolist(), *np_rng[2:]),
        ), last_path)


def run_regression(arguments):
    command = [sys.executable, "-u", str(PROJECT / "example" / "regression.py"), *arguments]
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=PROJECT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="indian")
    parser.add_argument("--stage", choices=("all", "prepare-pavia", "regress", "compress", "train", "evaluate"),
                        default="all")
    parser.add_argument("--data", type=Path, help="Scene MAT file with input, TR and TE, or output of prepare-pavia.")
    parser.add_argument("--out-dir", type=Path, help="Directory for training and evaluation outputs.")
    parser.add_argument("--regression-epochs", type=int, choices=(300, 900), default=300)
    parser.add_argument("--regression-checkpoint", type=Path, help="Existing checkpoint for compress or train.")
    parser.add_argument("--compressed-stream", type=Path, help="Existing .official-range file for train.")
    parser.add_argument("--no-isi", action="store_true",
                        help="Train on the stored bands. Allows reuse of a stream without a regression checkpoint.")
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True,
                        help="Replay the official AdaRound calibration as a CUDA graph.")
    parser.add_argument("--cube", type=Path, help="Public PaviaU.mat for prepare-pavia.")
    parser.add_argument("--ground-truth", type=Path, help="Public PaviaU_gt.mat for prepare-pavia.")
    parser.add_argument("--training-annotations", type=Path, help="MLRsub_Newdemo.zip or PaviaU_trainall.mat.")
    args = parser.parse_args()

    if args.stage == "prepare-pavia":
        if any(path is None for path in (args.cube, args.ground_truth, args.training_annotations, args.data)):
            parser.error("prepare-pavia requires --cube, --ground-truth, --training-annotations, and --data.")
        prepare_pavia(args, parser)
        return

    if args.regression_checkpoint and args.stage not in ("compress", "train"):
        parser.error("--regression-checkpoint requires --stage compress or --stage train.")
    if (args.compressed_stream or args.no_isi) and args.stage != "train":
        parser.error("--compressed-stream and --no-isi require --stage train.")
    if args.data is None and args.scene == "indian":
        args.data = LEGACY / "data/IndianPine.mat"
    if args.data is None or not args.data.is_file():
        parser.error("Supply an existing scene MAT file with --data.")
    if args.out_dir is None:
        parser.error("--out-dir is required for regression, compression, training, and evaluation.")

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    torch.set_num_threads(2)
    scene, epochs = args.scene, args.regression_epochs
    strides, grid, _ = SCENES[scene]
    height, width, bands = SCENE_SHAPES[scene]
    factor = math.prod(strides)
    dataset, classifier_epochs, neighbors = CLASSIFIER_SETTINGS[scene]
    output = args.out_dir.resolve()
    codec = output / "codec"
    stream = args.compressed_stream.resolve() if args.compressed_stream else codec / f"{scene}-hiner2.official-range"
    checkpoints = output / "checkpoints"
    training_state = checkpoints / "last.pth"
    data = stock_loader_input(args.data.resolve(), output)
    geometry = [
        "--data_path", str(data), "--vid", scene, "--data_type", "HSI",
        "--crop_list", f"{grid[0] * factor}_{grid[1] * factor}", "--resize_list", "-1",
        "--conv_type", "convnext", "pshuffel", "--act", "gelu", "--norm", "none",
        "--enc_dim", "64_16", "--fc_hw", f"{grid[0]}_{grid[1]}", "--reduce", "1.2",
        "--dec_strds", *map(str, strides), "--ks", "0_1_5", "--lower_width", "8",
        "--modelsize", MODEL_SIZES[scene],
    ]

    if args.stage in ("all", "regress"):
        run_regression([
            *geometry, "--outf", str(output / "regression"), "--ori_shape", f"{height}_{width}_{bands}",
            "--arch", "hiner_modulate", "--embed", "pe_1.25_80", "--data_norm", "-1",
            "--loss", "Fusion10_freq", "-e", str(epochs), "--eval_freq", "30", "-b", "1", "--lr", "0.001",
        ])

    checkpoint = args.regression_checkpoint
    if args.stage in ("all", "compress", "train") and (checkpoint is not None or not args.no_isi):
        if checkpoint is None:
            run_dir = output / "regression" / f"{scene}_regression"
            candidates = list(run_dir.glob(f"*/epoch{epochs}.pth"))
            if len(candidates) != 1:
                message = f"Expected one epoch-{epochs} checkpoint in {run_dir}. Pass --regression-checkpoint."
                if args.stage == "train":
                    message += " For stream-only training, pass --no-isi."
                parser.error(message)
            checkpoint = candidates[0]
        checkpoint = checkpoint.resolve()
        if not checkpoint.is_file():
            parser.error(f"Regression checkpoint does not exist: {checkpoint}")

    if args.stage in ("all", "compress"):
        original, low, span = load_scene(data, scene)
        codec_args = SimpleNamespace(scene=scene, data=data, checkpoint=checkpoint, output=codec,
                                     cuda_graph=args.cuda_graph)
        official = load_source("hinerpp_compress", PROJECT / "example" / "compress.py")
        state = load_regression_checkpoint(checkpoint, scene)
        export_compressed_checkpoint(codec_args, official, state, original, low, span)

    classifier = SimpleNamespace(
        data_path=str(data), dataset=dataset, seed=0, patches=7, band_patches=neighbors, mode="CAF",
        batch_size=64, epochs=classifier_epochs, epoches=classifier_epochs,
        eval_freq=30, learning_rate=0.0005, weight_decay=0.005, loss="CAM",
        full_train_epoch=True, isi_cutoff=1 if args.no_isi else 210,
        ordered_bands=True, signed_isi=False, random_spatial_augmentation=True,
    )
    if args.stage in ("all", "train"):
        if not stream.is_file():
            parser.error(f"Compressed stream does not exist: {stream}. Run compress or pass --compressed-stream.")
        train_classifier(scene, data, checkpoint, stream, output, classifier)

    if args.stage in ("all", "evaluate"):
        upstream = upstream_classifier()
        test_spatial_evaluation(checkpoints / "best_oa.pth", training_state, output / "evaluation.json",
                                upstream, classifier)


if __name__ == "__main__":
    main()
