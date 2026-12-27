"""The local token estimate shared by every model and every budget."""

import base64
import copy
import io
import json

import pytest
from PIL import Image

from datus.utils.token_estimate import MEDIA_TOKENS, estimate_tokens


def _png(size, compress_level=9):
    output = io.BytesIO()
    Image.new("RGB", (size, size), "blue").save(output, format="PNG", compress_level=compress_level)
    return base64.b64encode(output.getvalue()).decode("ascii")


@pytest.mark.parametrize(
    "text,tokens",
    [
        ("", 0),
        ("a", 1),
        ("abc", 1),
        ("abcd", 2),
        ("привет", 2),
        ("12,345.67", 9),
        ("a_b", 2),
        ("SELECT 1;\n", 5),
        ("订单金额", 4),
        ("売上レポート", 6),
        ("매출", 2),
        ("金额，按月。", 6),
        ("订单 orders", 5),
    ],
)
def test_only_letters_and_whitespace_share_a_token(text, tokens):
    assert estimate_tokens(text) == tokens


def test_requests_are_measured_as_unescaped_json():
    request = {"instructions": "核对订单", "input": [{"role": "user", "content": "€ total"}], "tools": [{"name": "t"}]}
    text = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
    assert "核对订单" in text and "€ total" in text
    assert estimate_tokens(request) == estimate_tokens(text)


@pytest.mark.parametrize(
    "item,encrypted",
    [
        ({"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}]}, "encrypted_content"),
        ({"role": "assistant", "content": [{"type": "thinking", "thinking": "plan"}]}, "signature"),
        ({"role": "assistant", "content": [{"type": "redacted_thinking"}]}, "data"),
    ],
)
def test_encrypted_reasoning_is_not_text(item, encrypted):
    sealed = copy.deepcopy(item)
    block = sealed["content"][0] if "content" in sealed else sealed
    block[encrypted] = "A" * 50000
    assert estimate_tokens([sealed]) == estimate_tokens([item])


@pytest.mark.parametrize("kind", ["image_url", "input_image", "image"])
@pytest.mark.parametrize("container", ["message", "function_call_output", "tool_result"])
def test_an_image_costs_the_same_whatever_its_encoding(kind, container):
    def request(data):
        url = f"data:image/png;base64,{data}"
        block = {
            "image_url": {"type": "image_url", "image_url": {"url": url}},
            "input_image": {"type": "input_image", "image_url": url},
            "image": {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
        }[kind]
        item = {
            "message": {"role": "user", "content": [block]},
            "function_call_output": {"type": "function_call_output", "call_id": "c1", "output": [block]},
            "tool_result": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [block]}],
            },
        }[container]
        return {"input": [item]}

    small, large = request(_png(16)), request(_png(512, compress_level=0))
    original = copy.deepcopy(large)
    assert len(str(large)) > 100 * len(str(small))
    assert MEDIA_TOKENS < estimate_tokens(large) == estimate_tokens(small) < MEDIA_TOKENS + 150
    assert large == original


@pytest.mark.parametrize(
    "block",
    [
        {"type": "image_url", "image_url": {"url": "https://images.example/chart.png"}},
        {"type": "input_image", "file_id": "file-image"},
        {"type": "image", "source": {"type": "url", "url": "https://images.example/chart.png"}},
        {"type": "input_file", "file_id": "file-report"},
        {"type": "input_file", "filename": "report.pdf", "file_data": "data:application/pdf;base64," + "A" * 50000},
        {"type": "file", "file": {"file_data": "A" * 50000, "filename": "report.pdf"}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "A" * 50000}},
    ],
)
def test_every_attachment_costs_the_fixed_media_allowance(block):
    assert MEDIA_TOKENS < estimate_tokens({"messages": [{"role": "user", "content": [block]}]}) < MEDIA_TOKENS + 150


def test_a_text_document_is_text():
    document = {"type": "document", "source": {"type": "text", "data": "order " * 5000}}
    assert 10000 < estimate_tokens([{"role": "user", "content": [document]}]) < 10100


def test_media_shapes_in_business_data_stay_text():
    business = {"type": "input_file", "file_data": "A" * 10000}
    request = {
        "messages": [
            {"role": "tool", "content": business},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "save", "input": business}]},
        ],
        "tools": [{"parameters": business}],
    }
    assert 10000 < estimate_tokens(request) < 10200


def test_schema_types_and_unserializable_values_do_not_break_the_estimate():
    items = [{"role": "user", "content": [{"type": {"type": "string"}, "value": object()}]}]
    assert estimate_tokens(items) > 0
