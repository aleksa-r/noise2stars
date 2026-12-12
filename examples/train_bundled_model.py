"""Retrain the bundled model with the same recipe (needs PyTorch: pip install -e ".[train]").

Downloads the public training frames (about 100 MB, cached), adds simulated star fields,
trains for 8000 iterations (~20 minutes on a laptop CPU) and exports ONNX.

Run:  python examples/train_bundled_model.py
"""

import time

from noise2stars.train import TrainConfig, export_onnx, recipe_images, train

images = recipe_images(n_synthetic=12, seed=0)
print(f"{len(images)} training images, {sum(i.size for i in images) / 1e6:.1f} megapixels")
t0 = time.time()


def report(iteration: int, loss: float) -> None:
    if iteration % 500 == 0:
        print(f"{iteration:5d}  loss {loss:.3f}  {time.time() - t0:5.0f} s")


net = train(images, TrainConfig(iterations=8000, batch=16), callback=report)
export_onnx(net, "n2v_astro.onnx")
print("model -> n2v_astro.onnx  (copy to src/noise2stars/models/ to replace the bundled one)")
