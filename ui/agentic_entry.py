"""Entry without a sibling pages/ folder: custom routes work on cold start."""
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
# Execute on every Streamlit rerun; a cached module import would render only once.
runpy.run_path(str(ROOT/'app_agentic.py'),run_name='__main__')
