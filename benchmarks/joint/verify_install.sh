#!/usr/bin/env bash
# From the repository root in a CUDA-capable environment with dependencies installed.
set -euo pipefail
root=$(mktemp -d)
echo "Isolated build and logs: $root"
mkdir "$root/src" "$root/check"
git ls-files -z TinyLensGpu setup.py README.md LICENSE | tar --null -T - -cf - | tar -C "$root/src" -xf -
mkdir "$root/check/tests"
cp pytest.ini "$root/check/"
cp tests/{__init__,conftest,joint_reference,test_pixelized_inversion}.py \
   tests/test_joint_{model,selection,sampling,batch_gradients}.py "$root/check/tests/"
cd "$root/src"
unset PYTHONPATH JAX_PLATFORMS
python setup.py sdist bdist_wheel > "$root/build.log"
for artifact in dist/*.tar.gz dist/*.whl; do
    target="$root/$(basename "$artifact").install"
    python -m pip install --no-build-isolation --no-index --no-deps --target "$target" "$artifact"
    for file in TinyLensGpu/utils/fast_nnls/{joint,cuda}/*.{cc,cu}; do
        cmp "$file" "$target/$file"
    done
done
cd "$root/check/tests"
export PYTHONPATH="$target" XDG_CACHE_HOME="$root/cache"
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
python - <<'PY'
import os
from pathlib import Path
import TinyLensGpu
print(TinyLensGpu.__file__)
assert Path(TinyLensGpu.__file__).is_relative_to(os.environ['PYTHONPATH'])
PY
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' pytest -q test_joint_selection.py
cache="$XDG_CACHE_HOME/tinylensgpu/nnls"
test ! -e "$cache"
pytest -q test_joint_model.py test_joint_batch_gradients.py test_joint_sampling.py test_joint_selection.py
snapshot() { find "$cache" -type f -printf '%P %s %T@\n' | sort; }
snapshot > "$root/first"
grep '^joint/.*\.cubin ' "$root/first"
grep '^joint/.*\.so ' "$root/first"
pytest -q test_joint_sampling.py
snapshot > "$root/second"
diff -u "$root/first" "$root/second"
echo 'Installed GPU scoring, gradients, sampling and cache reuse passed.'
