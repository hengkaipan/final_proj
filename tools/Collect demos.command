#!/bin/zsh
cd "${0:A:h}/.." || exit 1
if [[ -n "${VIRTUAL_ENV:-}" || "${CONDA_DEFAULT_ENV:-}" == crazyflie-il || "${CONDA_DEFAULT_ENV:-}" == mae345-il ]]; then
    exec python -m crazyflie_il.collection_ui "$@"
fi
for conda_bin in "${CONDA_EXE:-}" "$(command -v conda)" "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda"; do
    if [[ -f "$conda_bin" && -x "$conda_bin" ]]; then
        for project_env in crazyflie-il mae345-il; do
            if "$conda_bin" run -n "$project_env" python -c 'import crazyflie_il.collection_ui' >/dev/null 2>&1; then
                exec "$conda_bin" run --no-capture-output -n "$project_env" python -m crazyflie_il.collection_ui "$@"
            fi
        done
        break
    fi
done
echo 'Open docs/DEPLOYMENT.md to install the environment, then run crazyflie-collect.'
exit 1
