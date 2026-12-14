#!/usr/bin/env bash
# Run from experiments. Alter only a disposable copy, before JAX imports.
set -eu
root=$(git rev-parse --show-toplevel)
copy=$(mktemp -d)
trap 'rm -rf "$copy"' EXIT
cp -r "$root/TinyLensGpu" "$copy/"
target="$copy/TinyLensGpu/utils/inversion/mls_energy.py"
grep -Fq 'influence = jnp.sum(slopes**2, axis=-1)' "$target"
sed -i 's/influence = jnp.sum(slopes\*\*2, axis=-1)$/influence = jnp.sum(slopes**2, axis=-1)**2/' "$target"
grep -Fq 'influence = jnp.sum(slopes**2, axis=-1)**2' "$target"
PYTHONPATH="$copy:$root" python - <<'PY'
import os
from pathlib import Path
import jax
from TinyLensGpu.utils.inversion import mls_energy
from mass_study import aggregation_control, run
assert Path(mls_energy.__file__).is_relative_to(os.environ["PYTHONPATH"].split(":")[0])
with jax.experimental.enable_x64():
    run(aggregation_control())
PY
