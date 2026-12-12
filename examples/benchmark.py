"""Compare Noise2Void with classical denoisers on simulated skies with a known answer key.

Run:  python examples/benchmark.py   (about a minute; writes docs/benchmark.csv and docs/benchmark.md)
"""

from pathlib import Path

from noise2stars.baselines import BASELINES, denoise_baseline
from noise2stars.denoise import Denoiser
from noise2stars.evaluate import benchmark

methods = {"noise2void": Denoiser(), "noise2void-bayes": Denoiser(mode="bayes")}
methods.update({m: (lambda z, m=m: denoise_baseline(z, m)) for m in BASELINES})

results = benchmark(methods, seeds=(0, 1, 2))
summary = results.groupby(["regime", "method"], sort=False).mean(numeric_only=True)
summary = summary.drop(columns="seed").round(3).reset_index()
print(summary.to_string(index=False))

docs = Path(__file__).resolve().parents[1] / "docs"
docs.mkdir(exist_ok=True)
summary.to_csv(docs / "benchmark.csv", index=False)
header = "| " + " | ".join(summary.columns) + " |\n|" + "---|" * len(summary.columns) + "\n"
rows = "".join("| " + " | ".join(str(v) for v in row) + " |\n" for row in summary.itertuples(index=False))
(docs / "benchmark.md").write_text(header + rows, encoding="utf-8")
print(f"tables -> {docs}")
