# Gemma 31B cumulative EnvScaler training worker

The 200M and 400M parent launchers select worker `e95d9beacad0a15fb99d39f0ac80c5d9d5374547246749760769878018f91acf` for training. Both use the original `44052552fd850d09933fb2f1c44fd94ddbf3a5daf88b7b228fa14069f502d773` evaluation worker and H100 trainer release `6f3290f26e91c54d71f63e0c58718b86b7202d3c17244941c35cac5ebaa5de45`.

Run the following from the coordinator's private Gemma 31B campaign directory. The preceding runtime, five original worker qualification receipts and the approved native Docker image are inputs to the build.

```sh
PYTHONDONTWRITEBYTECODE=1 ../../.venv/bin/python worker-cumulative/bind.py
PYTHONPATH=control ../../.venv/bin/python worker-cumulative/select_fresh.py
PYTHONPATH=control ../../.venv/bin/python worker-cumulative/stage_live.py
```

The build checks the five consecutive worker identities against the original 31B worker. It exercises the failing meal-date query on that worker and the corrected query on the successor with the same native task. It compares terminal rewards, exercises the original held-out worker, and validates all three unchanged H100 schedules through the normal CLI. The 1,700 training task inputs and the 299 held-out task inputs retain their original checksums. The draw receipt records the 512 scheduled prompt choices for each parent.

The 1B production process still uses `23b0e25daead52eb98c180ada68808591f133a34f0a7548a5ab13db711db62d3`. Both guests have an independently verified inactive cumulative worker archive under `/srv/gemma31-rl/worker-cumulative/`. Its activation requires the current authenticated native checkpoint and resolved recipe digest for the same 16 logical ranks. Preserve the original owner records, checkpoint inventory, optimizer history and both evaluations at that boundary.
