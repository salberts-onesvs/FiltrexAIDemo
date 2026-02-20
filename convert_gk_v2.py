"""Convert Gatekeeper V2 Keras 3 model to TF.js graph model."""
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import keras
import tensorflowjs as tfjs
from tensorflowjs.converters.tf_saved_model_conversion_v2 import (
    _freeze_saved_model_v2,
    _build_signature_def,
    optimize_graph,
    extract_weights,
    write_artifacts,
    define_transform_graph_func,
)
from google.protobuf.json_format import MessageToDict

MODEL_PATH = "/mnt/c/Users/salbe/Downloads/FiltrexAIDemo/models/Gatekeeper_V2/photo_quality_gatekeeper.keras"
OUTPUT_DIR = "/mnt/c/Users/salbe/Downloads/FiltrexAIDemo/models/Gatekeeper_V2/graph"

print("Loading Keras 3 model...")
model = keras.models.load_model(MODEL_PATH)

@tf.autograph.experimental.do_not_convert
def _infer(x):
    return model(x, training=False)

infer_fn = tf.function(
    _infer,
    input_signature=[tf.TensorSpec(shape=[None, 224, 224, 3], dtype=tf.float32, name="input")]
)

print("Tracing concrete function (training=False eliminates RandomFlip)...")
concrete_func = infer_fn.get_concrete_function()
print(f"  inputs:  {concrete_func.inputs}")
print(f"  outputs: {concrete_func.outputs}")

print("Freezing graph...")
frozen_graph = _freeze_saved_model_v2(concrete_func, control_flow_v2=True)
print("Frozen OK.")

print("Building signature def...")
signature = _build_signature_def(frozen_graph, concrete_func.inputs, concrete_func.outputs)

define_transform_graph_func()

print("Optimizing graph...")
optimized_graph = optimize_graph(frozen_graph, signature, skip_op_check=False, strip_debug_ops=True)

print("Extracting weights...")
weights = extract_weights(optimized_graph)

os.makedirs(OUTPUT_DIR, exist_ok=True)
output_graph = os.path.join(OUTPUT_DIR, "model.json")

print("Writing TF.js artifacts...")
write_artifacts(
    topology=MessageToDict(optimized_graph),
    weights=weights,
    output_graph=output_graph,
    tf_version=tf.__version__,
    signature_def=signature,
    quantization_dtype_map=None,
    weight_shard_size_bytes=4 * 1024 * 1024,
)

print(f"\nConversion complete! Files written to: {OUTPUT_DIR}")
for f in sorted(os.listdir(OUTPUT_DIR)):
    size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
    print(f"  {f}  ({size / 1024:.1f} KB)")
