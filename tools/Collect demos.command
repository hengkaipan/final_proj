#!/bin/zsh
cd "${0:A:h}/.." || exit 1
if [[ -n "${VIRTUAL_ENV:-}" || "${CONDA_DEFAULT_ENV:-}" == crazyflie-il ]]; then
    exec python -m crazyflie_il.collection_ui "$@"
fi
for conda_bin in "${CONDA_EXE:-}" "$(command -v conda)" "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda"; do
    if [[ -f "$conda_bin" && -x "$conda_bin" ]]; then
        exec "$conda_bin" run --no-capture-output -n crazyflie-il python -m crazyflie_il.collection_ui "$@"
    fi
done
echo 'Open docs/DEPLOYMENT.md to install the environment, then run crazyflie-collect.'
exit 1
