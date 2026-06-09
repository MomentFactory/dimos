# Copyright 2025-2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pydantic models for YAML-defined robot scenarios.

A scenario is a declarative sequence of skill invocations loaded from a YAML
file.  This module provides the validation layer: raw parsed YAML is fed into
:class:`Scenario` which produces a fully-typed, validated tree of steps.

Step types are discriminated by a unique key present in the YAML mapping:

* ``skill`` -- invoke an MCP skill
* ``wait_for`` -- block until a background skill completes
* ``goto`` -- jump to a labeled position
* ``restart`` -- restart the scenario from the top
* ``label`` -- define a jump target (no-op at runtime)
* ``scenario`` -- run another scenario file (nesting)
* ``group`` -- repeat a block of sub-steps
* ``parallel`` -- run sub-steps concurrently
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field


class StepMode(str, Enum):
    """Execution mode for a skill step."""

    await_result = "await_result"
    fire_and_forget = "fire_and_forget"
    wait_for_completion = "wait_for_completion"


class FailurePolicy(BaseModel):
    """Parsed failure-handling policy for a step."""

    action: Literal["abort", "skip", "retry"] = "abort"
    max_retries: int = 0

    @classmethod
    def parse(cls, value: str) -> FailurePolicy:
        """Parse a policy string like ``"abort"``, ``"skip"``, or ``"retry:3"``."""
        if value == "abort":
            return cls(action="abort")
        if value == "skip":
            return cls(action="skip")
        if value.startswith("retry"):
            parts = value.split(":")
            retries = int(parts[1]) if len(parts) > 1 else 1
            return cls(action="retry", max_retries=retries)
        raise ValueError(f"Invalid failure policy: {value!r}. Use 'abort', 'skip', or 'retry:N'.")


class ScenarioDefaults(BaseModel):
    """Global defaults applied to every step unless overridden."""

    mode: StepMode = StepMode.await_result
    on_failure: str = "abort"
    timeout: float = 30.0


class SkillStep(BaseModel):
    """Invoke an MCP skill."""

    skill: str
    args: dict[str, Any] = Field(default_factory=dict)
    mode: StepMode | None = None
    on_failure: str | None = None
    timeout: float | None = None
    on_complete: list[Step] | None = None


class WaitForStep(BaseModel):
    """Block until a previously fire-and-forget'd skill completes."""

    wait_for: str
    timeout: float | None = None


class GotoStep(BaseModel):
    """Jump to a labeled position in the step list."""

    goto: str


class RestartStep(BaseModel):
    """Restart the scenario from the beginning."""

    restart: bool = True


class LabelStep(BaseModel):
    """Define a named jump target.  No-op at execution time."""

    label: str


class ScenarioRefStep(BaseModel):
    """Run another scenario file by name (nesting)."""

    scenario: str
    stop_parent: bool = False


class GroupStep(BaseModel):
    """Repeat a block of sub-steps.  ``repeat: 0`` means infinite."""

    group: str
    repeat: int = 1
    steps: list[Step]


class ParallelStep(BaseModel):
    """Run sub-steps concurrently, wait for all to finish."""

    parallel: bool = True
    steps: list[SkillStep]


Step = Annotated[
    Union[
        SkillStep,
        WaitForStep,
        GotoStep,
        RestartStep,
        LabelStep,
        ScenarioRefStep,
        GroupStep,
        ParallelStep,
    ],
    Field(discriminator=None),
]

# Rebuild models that reference the forward-declared Step union so that
# Pydantic v2 picks up the concrete type.
SkillStep.model_rebuild()
GroupStep.model_rebuild()


class Scenario(BaseModel):
    """Top-level scenario definition loaded from YAML."""

    name: str
    description: str = ""
    defaults: ScenarioDefaults = Field(default_factory=ScenarioDefaults)
    steps: list[Step]
