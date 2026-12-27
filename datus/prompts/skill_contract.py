# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Shared guidance on skills, whose text does not know which tools the agent reading it has."""

SKILL_CONTRACT = """<skill_contract>
A skill can name tools you do not have here, or files you cannot read. Skip a
step that needs one. If the request cannot be answered without that step, say
what is missing.
</skill_contract>"""
