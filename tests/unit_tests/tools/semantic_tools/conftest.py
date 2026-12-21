# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import sys

import pytest

from tests.unit_tests.tools.semantic_tools.dosi_fakes import build_fake_module


@pytest.fixture
def fake_binding(monkeypatch):
    binding = build_fake_module()
    monkeypatch.setitem(sys.modules, "dosi_engine", binding)
    return binding
