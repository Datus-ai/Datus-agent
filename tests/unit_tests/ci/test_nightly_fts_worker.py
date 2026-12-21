"""Exercise the one-shot Nightly FTS worker's exit contract without loading a native index."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.integration.storage import test_metadata_fts_live as fts

# Stand in for a native shutdown failure without crashing pytest or creating a core dump.
_WORKER = """
import atexit
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

for module in ('datus.configuration.agent_config_loader', 'datus.tools.db_tools.db_manager',
               'datus.tools.func_tool.database', 'datus.storage.registry'):
    sys.modules[module] = MagicMock()

tool = sys.modules['datus.tools.func_tool.database'].DBFuncTool.return_value
tool.search_table.return_value.model_dump_json.return_value = '{"success": 1}'
registry = sys.modules['datus.storage.registry']
if sys.argv[2] == 'cleanup_error':
    registry.clear_storage_registry.side_effect = RuntimeError('cleanup failed')
else:
    registry.clear_storage_registry.side_effect = lambda: Path('released').touch()
    atexit.register(os._exit, 76)
runpy.run_module('tests.integration.storage.test_metadata_fts_live', run_name='__main__')
"""


@pytest.mark.parametrize("mode", ["success", "cleanup_error"])
def test_fts_worker_exits_after_explicit_cleanup_and_result_write(tmp_path, mode):
    output = tmp_path / "result.json"
    result = subprocess.run(
        [sys.executable, "-c", _WORKER, "agent.yml", mode, str(output)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(fts.__file__).resolve().parents[3])},
        capture_output=True,
        text=True,
        timeout=5,
    )
    if mode == "cleanup_error":
        assert result.returncode != 0 and "cleanup failed" in result.stderr
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "released").exists()
        assert json.loads(output.read_text()) == {"success": 1}
