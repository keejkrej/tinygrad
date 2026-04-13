#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("DEV", "CPU")

from tinygrad import Tensor
from tinygrad.dtype import dtypes


def rounded(xs: list[float], digits: int = 8) -> list[float]:
  return [round(float(x), digits) for x in xs]


def flatten(value):
  if isinstance(value, list):
    out = []
    for item in value:
      out.extend(flatten(item))
    return out
  return [value]


def tensor_blob(t: Tensor) -> dict:
  raw = t.tolist()
  return {
    "shape": list(t.shape),
    "dtype": t.dtype.scalar().name,
    "data": rounded(flatten(raw)),
  }


def main() -> None:
  root = Path(__file__).resolve().parents[1]
  out = root / "conformance" / "core_oracle.json"
  out.parent.mkdir(parents=True, exist_ok=True)

  cases: dict[str, dict] = {}

  a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dtypes.float32)
  b = Tensor([10.0, 20.0, 30.0], dtype=dtypes.float32)
  cases["add_broadcast"] = tensor_blob(a + b)

  c = Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtypes.float32)
  d = Tensor([[2.0, 0.0], [1.0, 2.0]], dtype=dtypes.float32)
  cases["matmul"] = tensor_blob(c.matmul(d))

  e = Tensor([[-1.0, 2.0], [3.5, -4.0]], dtype=dtypes.float32)
  cases["relu"] = tensor_blob(e.relu())
  cases["sigmoid"] = tensor_blob(e.sigmoid())
  cases["reshape"] = tensor_blob(a.reshape(3, 2))
  cases["permute"] = tensor_blob(a.reshape(1, 2, 3).permute(2, 1, 0))
  cases["sum"] = tensor_blob(a.sum())
  cases["mean"] = tensor_blob(a.mean())
  cases["max"] = tensor_blob(a.max())

  x = Tensor([[1.0, -2.0], [3.0, -4.0]], dtype=dtypes.float32, requires_grad=True)
  y = (x * x).sum()
  y.backward()
  cases["square_sum_backward"] = {
    "output": tensor_blob(y),
    "grad": tensor_blob(x.grad),
  }

  lhs = Tensor([[1.0, 2.0], [0.0, -1.0]], dtype=dtypes.float32, requires_grad=True)
  rhs = Tensor([[2.0, 1.0], [-3.0, 4.0]], dtype=dtypes.float32, requires_grad=True)
  loss = lhs.matmul(rhs).relu().sum()
  loss.backward()
  cases["matmul_relu_backward"] = {
    "output": tensor_blob(loss),
    "lhs_grad": tensor_blob(lhs.grad),
    "rhs_grad": tensor_blob(rhs.grad),
  }

  pred = Tensor([[0.25, 0.75], [0.8, 0.2]], dtype=dtypes.float32, requires_grad=True)
  target = Tensor([[0.0, 1.0], [1.0, 0.0]], dtype=dtypes.float32)
  mse = ((pred - target) * (pred - target)).mean()
  mse.backward()
  cases["mse_backward"] = {
    "output": tensor_blob(mse),
    "grad": tensor_blob(pred.grad),
  }

  logits = Tensor([[2.0, 1.0, 0.1], [0.5, 1.5, -0.5]], dtype=dtypes.float32, requires_grad=True)
  labels = Tensor([0, 1], dtype=dtypes.int64)
  ce = logits.sparse_categorical_crossentropy(labels)
  ce.backward()
  cases["sparse_categorical_crossentropy_backward"] = {
    "output": tensor_blob(ce),
    "grad": tensor_blob(logits.grad),
  }

  out.write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
  main()
