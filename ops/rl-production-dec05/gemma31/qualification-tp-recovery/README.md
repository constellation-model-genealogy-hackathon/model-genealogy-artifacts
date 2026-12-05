# Gemma 31B recovery after the first Adam update

The original two-host H100 run completed its first optimizer update and failed before the second rollout, when the TP weight plan checked driver-free VRAM after packed scoring. Its last durable state was step zero.

The selected runtime releases inactive cache segments on the current CUDA device and re-reads driver-free bytes if initial TP admission fails. The same capacity bound still applies. The stage option `sync_first_checkpoint: true` writes optimizer, rank RNG, weights and the native pointer synchronously at the first update. Portable exports remain scheduled at 8 and 16, with asynchronous midpoint capture.

Run the operations from the private campaign work directory. The package authenticates the preceding trainer, worker and parent bindings. The activation script requires both assigned hosts to have failed with zero live trainer GPU processes and the verified native step-zero tag. The fixtures exercise actual H100 allocator reclamation and rejection, and a reduced Gloo/CPUAdam three-update run with a synchronous native first update and asynchronous second-update midpoint.

```sh
../../.venv/bin/python qualification-tp-recovery/bind.py
PYTHONPATH=control ../../.venv/bin/python qualification-tp-recovery/stage_transition.py
PYTHONPATH=control ../../.venv/bin/python qualification-tp-recovery/activate.py
```

Prior production timing and worker counts are retained under `1b/attempt-before-draw2-memory-recovery`. The ordinary `--resume` launcher uses the existing 48 native files on their logical owners. The regenerated step 1 is the first additional durable optimizer state. The physical step-2 admission receipt reports required bytes and allocator and driver availability before and after cache release.
