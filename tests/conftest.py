"""Use the workspace sources without substituting simulation dependencies."""
import sys
from pathlib import Path

for name in ('magma-core-dev', 'magma-scenarios-dev', 'magma-gen-dev'):
    source = Path(__file__).resolve().parents[2] / name / 'src'
    sys.path.insert(0, str(source))
