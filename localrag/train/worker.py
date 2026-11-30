"""Training worker. Runs mlx_lm lora in this process and prints progress as 'LRAG {json}' lines on stdout.

Started by train/manager.py as a subprocess in its own process group, so cancel can stop the whole group.
"""
from __future__ import annotations

import json
import sys
import types


def emit(event: str, payload: dict) -> None:
    sys.stdout.write("LRAG " + json.dumps({"event": event, **payload}, default=float) + "\n")
    sys.stdout.flush()


def main() -> int:

    import numpy as np
    import yaml
    from mlx_lm.lora import CONFIG_DEFAULTS, load_dataset, train_model
    from mlx_lm.tuner.trainer import TrainingCallback
    from mlx_lm.utils import load

    with open(sys.argv[1], encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    args = types.SimpleNamespace(**{**CONFIG_DEFAULTS, **cfg})

    class Cb(TrainingCallback):
        """Saves the weights at each new best validation loss (iteration > 0), so the kept adapter is the
        one the gate measured, not whatever the final step left behind."""

        def __init__(self, model, adapter_dir: str):
            self.model = model
            self.dir = adapter_dir
            self.best = None
            self.best_iter = None

        def on_train_loss_report(self, info: dict) -> None:
            emit("train", info)

        def on_val_loss_report(self, info: dict) -> None:
            loss, it = info.get("val_loss"), info.get("iteration")
            saved = False
            if it and it > 0 and loss is not None and (self.best is None or loss < self.best):
                import mlx.core as mx
                from mlx.utils import tree_flatten

                mx.save_safetensors(f"{self.dir}/best_adapters.safetensors",
                                    dict(tree_flatten(self.model.trainable_parameters())))
                self.best, self.best_iter = loss, it
                saved = True
            emit("val", {**info, "saved_best": saved})

    # Same steps as mlx_lm.lora.run(), but with our callback kept. run() replaces the callback with
    # its own reporting callbacks, which dropped the JSON events the manager depends on.
    emit("start", {"iters": args.iters})
    np.random.seed(args.seed)
    model, tokenizer = load(args.model, tokenizer_config={"trust_remote_code": args.trust_remote_code},
                            trust_remote_code=args.trust_remote_code)
    train_set, valid_set, _ = load_dataset(args, tokenizer)
    cb = Cb(model, args.adapter_path)
    train_model(args, model, train_set, valid_set, cb)
    if cb.best_iter is not None:
        import shutil

        shutil.copy(f"{args.adapter_path}/best_adapters.safetensors", f"{args.adapter_path}/adapters.safetensors")
    emit("best", {"iteration": cb.best_iter, "val_loss": cb.best})
    emit("done", {})
    return 0


if __name__ == "__main__":
    sys.exit(main())
