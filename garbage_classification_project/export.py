# YOLOv11 🚀 by Ultralytics, AGPL-3.0 license
"""
Export a YOLOv11 PyTorch model to other formats.

Format                      | `export.py --include`         | Model
---                         | ---                           | ---
PyTorch                     | -                             | yolo11n.pt
TorchScript                 | `torchscript`                 | yolo11n.torchscript
ONNX                        | `onnx`                        | yolo11n.onnx
OpenVINO                    | `openvino`                    | yolo11n_openvino_model/
TensorRT                    | `engine`                      | yolo11n.engine
CoreML                      | `coreml`                      | yolo11n.mlmodel
TensorFlow SavedModel       | `saved_model`                 | yolo11n_saved_model/
TensorFlow GraphDef         | `pb`                          | yolo11n.pb
TensorFlow Lite             | `tflite`                      | yolo11n.tflite
TensorFlow Edge TPU         | `edgetpu`                     | yolo11n_edgetpu.tflite
TensorFlow.js               | `tfjs`                        | yolo11n_web_model/
PaddlePaddle                | `paddle`                      | yolo11n_paddle_model/

Requirements:
    $ pip install -r requirements.txt coremltools onnx onnx-simplifier onnxruntime openvino-dev tensorflow-cpu

Usage:
    $ python export.py --weights yolo11n.pt --include torchscript onnx openvino engine coreml tflite ...
"""

import argparse
import contextlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import torch
from ultralytics import YOLO

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv11 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH

MACOS = platform.system() == "Darwin"  # macOS environment


def export_formats():
    """Returns a list of supported YOLOv11 model export formats."""
    return [
        ["PyTorch", "-", ".pt", True, True],
        ["TorchScript", "torchscript", ".torchscript", True, True],
        ["ONNX", "onnx", ".onnx", True, True],
        ["OpenVINO", "openvino", "_openvino_model", True, False],
        ["TensorRT", "engine", ".engine", False, True],
        ["CoreML", "coreml", ".mlmodel", True, False],
        ["TensorFlow SavedModel", "saved_model", "_saved_model", True, True],
        ["TensorFlow GraphDef", "pb", ".pb", True, True],
        ["TensorFlow Lite", "tflite", ".tflite", True, False],
        ["TensorFlow Edge TPU", "edgetpu", "_edgetpu.tflite", False, False],
        ["TensorFlow.js", "tfjs", "_web_model", False, False],
        ["PaddlePaddle", "paddle", "_paddle_model", True, True],
    ]


def try_export(inner_func):
    """Decorator for export functions to log success/failure."""

    def outer_func(*args, **kwargs):
        prefix = kwargs.get('prefix', 'Export:')
        try:
            start_time = time.time()
            f, model = inner_func(*args, **kwargs)
            elapsed = time.time() - start_time
            if f:
                file_size = Path(f).stat().st_size / (1024 * 1024)
                print(f"{prefix} export success ✅ {elapsed:.1f}s, saved as {f} ({file_size:.1f} MB)")
                return f, model
            else:
                print(f"{prefix} export failed ❌")
                return None, None
        except Exception as e:
            print(f"{prefix} export error ❌: {e}")
            return None, None

    return outer_func


@try_export
def export_torchscript(model, im, file, optimize, prefix="TorchScript:"):
    """Export to TorchScript format."""
    print(f"\n{prefix} starting export with torch {torch.__version__}...")
    f = file.with_suffix(".torchscript")

    ts = torch.jit.trace(model, im, strict=False)
    d = {"shape": im.shape, "names": model.names}
    extra_files = {"config.txt": json.dumps(d)}
    if optimize:
        from torch.utils.mobile_optimizer import optimize_for_mobile
        optimize_for_mobile(ts)._save_for_lite_interpreter(str(f), _extra_files=extra_files)
    else:
        ts.save(str(f), _extra_files=extra_files)
    return f, None


@try_export
def export_onnx(model, im, file, opset, dynamic, simplify, prefix="ONNX:"):
    """Export to ONNX format."""
    import onnx
    import onnxsim

    print(f"\n{prefix} starting export with onnx {onnx.__version__}...")
    f = str(file.with_suffix(".onnx"))

    # Export
    torch.onnx.export(
        model,
        im,
        f,
        verbose=False,
        opset_version=opset,
        input_names=["images"],
        output_names=["output0"],
        dynamic_axes={"images": {0: "batch", 2: "height", 3: "width"}, "output0": {0: "batch"}} if dynamic else None,
    )

    # Load and check
    model_onnx = onnx.load(f)
    onnx.checker.check_model(model_onnx)

    # Simplify
    if simplify:
        try:
            model_onnx, check = onnxsim.simplify(model_onnx)
            assert check, "simplify check failed"
            onnx.save(model_onnx, f)
        except Exception as e:
            print(f"{prefix} simplifier failure: {e}")

    # Add metadata
    d = {"names": model.names}
    for k, v in d.items():
        meta = model_onnx.metadata_props.add()
        meta.key, meta.value = k, str(v)
    onnx.save(model_onnx, f)

    return f, model_onnx


@try_export
def export_openvino(file, metadata, half, int8, prefix="OpenVINO:"):
    """Export to OpenVINO format."""
    import openvino as ov

    print(f"\n{prefix} starting export with openvino {ov.__version__}...")
    f = str(file).replace(".pt", f"_openvino_model")
    f_onnx = file.with_suffix(".onnx")
    f_ov = str(Path(f) / file.with_suffix(".xml").name)

    if not f_onnx.exists():
        print(f"{prefix} ONNX file not found, please export to ONNX first")
        return None, None

    # Convert
    ov_model = ov.convert_model(f_onnx)
    ov.save_model(ov_model, f_ov)

    return f, None


@try_export
def export_coreml(model, im, file, int8, half, nms, prefix="CoreML:"):
    """Export to CoreML format."""
    import coremltools as ct

    print(f"\n{prefix} starting export with coremltools {ct.__version__}...")
    f = file.with_suffix(".mlmodel")

    # Convert
    model.eval()
    traced_model = torch.jit.trace(model, im, strict=False)
    ct_model = ct.convert(
        traced_model,
        inputs=[ct.ImageType("image", shape=im.shape, scale=1 / 255, bias=[0, 0, 0])]
    )

    # Quantize
    if int8 and MACOS:
        ct_model = ct.models.neural_network.quantization_utils.quantize_weights(ct_model, 8, "kmeans_lut")
    elif half and MACOS:
        ct_model = ct.models.neural_network.quantization_utils.quantize_weights(ct_model, 16, "linear")

    ct_model.save(f)
    return f, ct_model


@try_export
def export_engine(model, im, file, half, dynamic, simplify, workspace=4, verbose=False, prefix="TensorRT:"):
    """Export to TensorRT engine format."""
    import tensorrt as trt

    print(f"\n{prefix} starting export with TensorRT {trt.__version__}...")
    f = file.with_suffix(".engine")

    # First export to ONNX
    f_onnx = file.with_suffix(".onnx")
    if not f_onnx.exists():
        export_onnx(model, im, file, 12, dynamic, simplify, prefix="ONNX (for TensorRT):")

    if not f_onnx.exists():
        return None, None

    # Build TensorRT engine
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.max_workspace_size = workspace * (1 << 30)

    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(f_onnx, "rb") as f:
        if not parser.parse(f.read()):
            print(f"{prefix} failed to parse ONNX file")
            return None, None

    if builder.platform_has_fast_fp16 and half:
        config.set_flag(trt.BuilderFlag.FP16)

    with builder.build_engine(network, config) as engine:
        with open(f, "wb") as f:
            f.write(engine.serialize())

    return f, None


@try_export
def export_saved_model(model, im, file, dynamic, keras=False, prefix="TensorFlow SavedModel:"):
    """Export to TensorFlow SavedModel format."""
    import tensorflow as tf

    print(f"\n{prefix} starting export with tensorflow {tf.__version__}...")
    f = str(file).replace(".pt", "_saved_model")

    # Convert
    import numpy as np
    import onnx
    import onnx2tf

    f_onnx = file.with_suffix(".onnx")
    if not f_onnx.exists():
        export_onnx(model, im, file, 12, dynamic, False, prefix="ONNX (for TF):")

    if not f_onnx.exists():
        return None, None

    # Convert ONNX to TF
    onnx2tf.convert(
        input_onnx_file_path=f_onnx,
        output_folder_path=f,
        output_signaturedefs=True,
        copy_onnx_input_output_names_to_tflite=True,
    )

    return f, None


@try_export
def export_pb(keras_model, file, prefix="TensorFlow GraphDef:"):
    """Export to TensorFlow GraphDef format."""
    import tensorflow as tf

    print(f"\n{prefix} starting export with tensorflow {tf.__version__}...")
    f = file.with_suffix(".pb")

    # Convert to frozen graph
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    m = tf.function(lambda x: keras_model(x))
    m = m.get_concrete_function(tf.TensorSpec(keras_model.inputs[0].shape, keras_model.inputs[0].dtype))
    frozen_func = convert_variables_to_constants_v2(m)
    frozen_func.graph.as_graph_def()
    tf.io.write_graph(graph_or_graph_def=frozen_func.graph, logdir=str(f.parent), name=f.name, as_text=False)

    return f, None


@try_export
def export_tflite(keras_model, im, file, int8, data, prefix="TensorFlow Lite:"):
    """Export to TensorFlow Lite format."""
    import tensorflow as tf

    print(f"\n{prefix} starting export with tensorflow {tf.__version__}...")
    f = str(file).replace(".pt", "-fp16.tflite")

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.target_spec.supported_types = [tf.float16]
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if int8:
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.uint8
        f = str(file).replace(".pt", "-int8.tflite")

    tflite_model = converter.convert()
    with open(f, "wb") as f_out:
        f_out.write(tflite_model)

    return f, None


@try_export
def export_tfjs(file, int8, prefix="TensorFlow.js:"):
    """Export to TensorFlow.js format."""
    import tensorflowjs as tfjs

    print(f"\n{prefix} starting export with tensorflowjs {tfjs.__version__}...")
    f = str(file).replace(".pt", "_web_model")
    f_pb = file.with_suffix(".pb")

    if not f_pb.exists():
        return None, None

    args = [
        "tensorflowjs_converter",
        "--input_format=tf_frozen_model",
        "--quantize_uint8" if int8 else "",
        str(f_pb),
        f,
    ]
    subprocess.run([arg for arg in args if arg], check=True)

    return f, None


@try_export
def export_paddle(model, im, file, metadata, prefix="PaddlePaddle:"):
    """Export to PaddlePaddle format."""
    import paddle
    from paddle.jit import to_static

    print(f"\n{prefix} starting export with paddle {paddle.__version__}...")
    f = str(file).replace(".pt", "_paddle_model")

    # Convert
    # Note: This is a simplified version; actual conversion may require more steps
    paddle_model = to_static(model, input_spec=[paddle.static.InputSpec(shape=im.shape, dtype='float32')])
    paddle.jit.save(paddle_model, f)

    return f, None


@try_export
def export_edgetpu(file, prefix="Edge TPU:"):
    """Export to Edge TPU format."""
    import subprocess

    print(f"\n{prefix} starting export...")
    f = str(file).replace(".pt", "-int8_edgetpu.tflite")
    f_tfl = str(file).replace(".pt", "-int8.tflite")

    if not os.path.exists(f_tfl):
        print(f"{prefix} TFLite file not found, please export to TFLite first")
        return None, None

    subprocess.run(["edgetpu_compiler", "-s", "-d", "-k", "10", f_tfl], check=True)

    return f, None


def run(
        weights=ROOT / "yolo11n.pt",
        imgsz=(640, 640),
        batch_size=1,
        device="cpu",
        include=("torchscript", "onnx"),
        half=False,
        dynamic=False,
        simplify=False,
        opset=12,
        workspace=4,
        verbose=False,
        int8=False,
        nms=False,
):
    """Export YOLOv11 model to various formats."""
    t = time.time()
    include = [x.lower() for x in include]
    fmts = export_formats()
    file = Path(weights)

    # Load model
    print(f"\n📁 Loading YOLOv11 model: {weights}")
    model = YOLO(weights)

    # Prepare input
    im = torch.zeros(batch_size, 3, *imgsz).to(device)

    # Get model metadata
    names = model.names
    metadata = {"names": names}

    print(f"\n📊 Model info:")
    print(f"   Classes: {len(names)}")
    print(f"   Input shape: {im.shape}")

    # Export
    exported_files = []

    for fmt in include:
        if fmt == "torchscript":
            f, _ = export_torchscript(model.model, im, file, optimize=False, prefix=f"{fmt.upper()}:")
            if f:
                exported_files.append(f)

        elif fmt == "onnx":
            f, _ = export_onnx(model.model, im, file, opset, dynamic, simplify, prefix=f"{fmt.upper()}:")
            if f:
                exported_files.append(f)

        elif fmt == "openvino":
            f, _ = export_openvino(file, metadata, half, int8, prefix=f"{fmt.upper()}:")
            if f:
                exported_files.append(f)

        elif fmt == "engine":
            f, _ = export_engine(model.model, im, file, half, dynamic, simplify, workspace, verbose,
                                 prefix=f"{fmt.upper()}:")
            if f:
                exported_files.append(f)

        elif fmt == "coreml":
            f, _ = export_coreml(model.model, im, file, int8, half, nms, prefix=f"{fmt.upper()}:")
            if f:
                exported_files.append(f)

        elif fmt == "saved_model":
            f, _ = export_saved_model(model.model, im, file, dynamic, prefix=f"{fmt.upper()}:")
            if f:
                exported_files.append(f)

        elif fmt == "pb":
            # Requires saved_model first
            saved_model_path = str(file).replace(".pt", "_saved_model")
            if not os.path.exists(saved_model_path):
                print(f"⚠️ {fmt.upper()}: SavedModel not found, exporting first...")
                export_saved_model(model.model, im, file, dynamic)
            if os.path.exists(saved_model_path):
                import tensorflow as tf
                keras_model = tf.keras.models.load_model(saved_model_path)
                f, _ = export_pb(keras_model, file, prefix=f"{fmt.upper()}:")
                if f:
                    exported_files.append(f)

        elif fmt == "tflite":
            saved_model_path = str(file).replace(".pt", "_saved_model")
            if not os.path.exists(saved_model_path):
                print(f"⚠️ {fmt.upper()}: SavedModel not found, exporting first...")
                export_saved_model(model.model, im, file, dynamic)
            if os.path.exists(saved_model_path):
                import tensorflow as tf
                keras_model = tf.keras.models.load_model(saved_model_path)
                f, _ = export_tflite(keras_model, im, file, int8, None, prefix=f"{fmt.upper()}:")
                if f:
                    exported_files.append(f)

        elif fmt == "tfjs":
            f, _ = export_tfjs(file, int8, prefix=f"{fmt.upper()}:")
            if f:
                exported_files.append(f)

        elif fmt == "paddle":
            f, _ = export_paddle(model.model, im, file, metadata, prefix=f"{fmt.upper()}:")
            if f:
                exported_files.append(f)

        elif fmt == "edgetpu":
            f, _ = export_edgetpu(file, prefix=f"{fmt.upper()}:")
            if f:
                exported_files.append(f)

    # Summary
    print(f"\n✅ Export complete ({time.time() - t:.1f}s)")
    print(f"📁 Results saved to: {file.parent}")
    if exported_files:
        print(f"📄 Exported files:")
        for f in exported_files:
            size = Path(f).stat().st_size / (1024 * 1024)
            print(f"   - {f} ({size:.1f} MB)")

    return exported_files


def parse_opt():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='YOLOv11 Model Export')
    parser.add_argument("--weights", type=str, default="yolo11n.pt", help="model.pt path")
    parser.add_argument("--imgsz", "--img", "--img-size", nargs="+", type=int, default=[640, 640], help="image size")
    parser.add_argument("--batch-size", type=int, default=1, help="batch size")
    parser.add_argument("--device", default="cpu", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--half", action="store_true", help="FP16 half-precision export")
    parser.add_argument("--dynamic", action="store_true", help="ONNX/TF/TensorRT: dynamic axes")
    parser.add_argument("--simplify", action="store_true", help="ONNX: simplify model")
    parser.add_argument("--opset", type=int, default=12, help="ONNX: opset version")
    parser.add_argument("--verbose", action="store_true", help="TensorRT: verbose log")
    parser.add_argument("--workspace", type=int, default=4, help="TensorRT: workspace size (GB)")
    parser.add_argument("--int8", action="store_true", help="INT8 quantization")
    parser.add_argument("--nms", action="store_true", help="add NMS to model")
    parser.add_argument(
        "--include",
        nargs="+",
        default=["torchscript", "onnx"],
        help="torchscript, onnx, openvino, engine, coreml, saved_model, pb, tflite, edgetpu, tfjs, paddle",
    )
    opt = parser.parse_args()
    if len(opt.imgsz) == 1:
        opt.imgsz *= 2
    return opt


def main(opt):
    """Main export function."""
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)