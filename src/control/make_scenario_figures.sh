#!/usr/bin/env bash
# Regenerate the SUMO scenario figures used in the control section.
#   bash src/control/make_scenario_figures.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

PYTHON="${PYTHON:-python3}"

"$PYTHON" src/control/extract_scenario_state.py
"$PYTHON" src/control/render_scenario_figures.py --layout all --dpi 600
