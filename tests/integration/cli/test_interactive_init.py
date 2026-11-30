import os
import re
import tempfile

import pytest
from agents import set_tracing_disabled

from datus.cli.interactive_init import InteractiveInit
from datus.utils.loggings import get_logger

logger = get_logger(__name__)
set_tracing_disabled(True)

pytestmark = [pytest.mark.nightly, pytest.mark.provider_health]


def test_deepseek_connectivity(tmp_path):
    init = InteractiveInit(user_home=str(tmp_path))
    init._pending_probe = {
        "type": "deepseek",
        "api_key": os.environ["DEEPSEEK_API_KEY"],
        "model": os.environ["CI_DEEPSEEK_MODEL_NAME"],
        "base_url": "https://api.deepseek.com",
    }
    success, error = init._test_llm_connectivity()
    assert success, error


class TestInitKimiConnectivity:
    """Integration test for kimi-k3 LLM connectivity during interactive init."""

    @pytest.mark.skipif(not os.getenv("KIMI_API_KEY"), reason="KIMI_API_KEY not available")
    def test_kimi_k3_connectivity_with_param_overrides(self):
        """Verify that interactive init sets temperature=1.0 and top_p=0.95 for kimi-k3,
        and the LLM connectivity test succeeds (would fail with default temperature=0.7)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            init = InteractiveInit(user_home=tmpdir)

            init._pending_probe = {
                "type": "kimi",
                "base_url": "https://api.moonshot.cn/v1",
                "api_key": os.getenv("KIMI_API_KEY"),
                "model": "kimi-k3",
                "temperature": 1.0,
                "top_p": 0.95,
            }

            success, error_msg = init._test_llm_connectivity()

            assert success is True, f"kimi-k3 connectivity should succeed with temperature=1.0, top_p=0.95: {error_msg}"
            logger.info("kimi-k3 init connectivity test passed with correct param overrides")

    @pytest.mark.skipif(not os.getenv("KIMI_API_KEY"), reason="KIMI_API_KEY not available")
    def test_kimi_k3_fails_without_param_overrides(self):
        """Confirm that kimi-k3 rejects its unsupported default sampling parameters."""
        with tempfile.TemporaryDirectory() as tmpdir:
            init = InteractiveInit(user_home=tmpdir)

            # Deliberately omit temperature/top_p to trigger provider rejection.
            init._pending_probe = {
                "type": "kimi",
                "base_url": "https://api.moonshot.cn/v1",
                "api_key": os.getenv("KIMI_API_KEY"),
                "model": "kimi-k3",
            }

            success, error_msg = init._test_llm_connectivity()

            assert success is False, "kimi-k3 should fail without required sampling overrides"
            assert "400" in error_msg, f"Expected a bad-request response from Kimi, got: {error_msg}"
            assert re.search(r"\b(?:temperature|top_p)\b", error_msg, re.IGNORECASE), (
                f"Error should mention a required sampling override, got: {error_msg}"
            )
            logger.info(f"kimi-k3 correctly rejected default params: {error_msg}")
