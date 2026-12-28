"""Read image bytes through the SDK tool and reopen the persisted agent session."""

import base64
import io
import json

import pytest
from agents.items import ItemHelpers
from openai.types.responses import ResponseFunctionToolCall
from PIL import Image

from datus.models.sqlite_session import DatusSQLiteSession
from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool
from datus.utils.image_content import image_result_for_display


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.asyncio
async def test_read_image_survives_session_reopen(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    path = workspace / "chart.png"
    Image.new("RGB", (43, 19), (13, 37, 91)).save(path)
    scratch = tmp_path / "images"
    scratch.mkdir()
    files = FilesystemFuncTool(root_path=str(workspace), strict=True, session_tmp_dir=scratch, map_virtual_tmp=True)
    tool = next(t for t in files.available_tools() if t.name == "read_image")
    call = ResponseFunctionToolCall(
        name=tool.name, call_id="read_chart", arguments=json.dumps({"path": path.name}), type="function_call"
    )
    output = await tool.on_invoke_tool(None, call.arguments)
    display = image_result_for_display(output)
    assert display["result"]["path"] == path.name and "base64" not in json.dumps(display)
    # A chart produced in the sandbox must carry its logical path through the SDK.
    (scratch / path.name).write_bytes(path.read_bytes())
    scratch_output = await tool.on_invoke_tool(None, json.dumps({"path": "/tmp/chart.png"}))
    assert image_result_for_display(scratch_output)["result"]["path"] == "/tmp/chart.png"
    assert scratch_output[1] == output[1]
    db = str(tmp_path / "session.db")
    session = DatusSQLiteSession(create_tables=True, session_id="image", db_path=db)
    try:
        await session.add_items([ItemHelpers.tool_call_output_item(call, output)])
    finally:
        session.close()
    resumed = DatusSQLiteSession(create_tables=True, session_id="image", db_path=db)
    try:
        (item,) = await resumed.get_items()
        assert item["call_id"] == call.call_id
        image = item["output"][1]
        assert image["type"] == "input_image"
        prefix, data = image["image_url"].split(",", 1)
        assert prefix == "data:image/png;base64"
        with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as decoded:
            assert decoded.size == (43, 19)
            assert decoded.getpixel((12, 9)) == (13, 37, 91)
    finally:
        resumed.close()
