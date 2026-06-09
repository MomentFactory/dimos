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

"""Tests for the scenario runner schema and execution engine."""

from __future__ import annotations

import json
import textwrap
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml

from dimos.agents.scenarios.schema import (
    FailurePolicy,
    GotoStep,
    GroupStep,
    LabelStep,
    ParallelStep,
    RestartStep,
    Scenario,
    ScenarioDefaults,
    ScenarioRefStep,
    SkillStep,
    StepMode,
    WaitForStep,
)
from dimos.agents.scenarios.scenario_runner import ScenarioRunner, _GotoSignal


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------


class TestFailurePolicy:
    def test_parse_abort(self) -> None:
        p = FailurePolicy.parse("abort")
        assert p.action == "abort"
        assert p.max_retries == 0

    def test_parse_skip(self) -> None:
        p = FailurePolicy.parse("skip")
        assert p.action == "skip"

    def test_parse_retry_with_count(self) -> None:
        p = FailurePolicy.parse("retry:3")
        assert p.action == "retry"
        assert p.max_retries == 3

    def test_parse_retry_default_count(self) -> None:
        p = FailurePolicy.parse("retry")
        assert p.action == "retry"
        assert p.max_retries == 1

    def test_parse_invalid(self) -> None:
        with pytest.raises(ValueError, match="Invalid failure policy"):
            FailurePolicy.parse("explode")


class TestScenarioSchema:
    def test_minimal_scenario(self) -> None:
        raw = {
            "name": "test",
            "steps": [{"skill": "speak", "args": {"text": "hello"}}],
        }
        s = Scenario.model_validate(raw)
        assert s.name == "test"
        assert len(s.steps) == 1
        assert isinstance(s.steps[0], SkillStep)
        assert s.steps[0].skill == "speak"

    def test_full_scenario(self) -> None:
        raw = {
            "name": "full_test",
            "description": "A comprehensive test",
            "defaults": {"mode": "await_result", "on_failure": "skip", "timeout": 60.0},
            "steps": [
                {"label": "start"},
                {"skill": "move", "args": {"x": 1.0}, "mode": "fire_and_forget"},
                {"wait_for": "move", "timeout": 10.0},
                {"skill": "speak", "args": {"text": "hi"}, "on_failure": "retry:2"},
                {
                    "group": "loop",
                    "repeat": 3,
                    "steps": [{"skill": "wait", "args": {"seconds": 1.0}}],
                },
                {
                    "parallel": True,
                    "steps": [
                        {"skill": "speak", "args": {"text": "a"}},
                        {"skill": "speak", "args": {"text": "b"}},
                    ],
                },
                {"scenario": "sub_scenario"},
                {"goto": "start"},
                {"restart": True},
            ],
        }
        s = Scenario.model_validate(raw)
        assert s.name == "full_test"
        assert s.defaults.on_failure == "skip"
        assert len(s.steps) == 9
        assert isinstance(s.steps[0], LabelStep)
        assert isinstance(s.steps[1], SkillStep)
        assert s.steps[1].mode == StepMode.fire_and_forget
        assert isinstance(s.steps[2], WaitForStep)
        assert isinstance(s.steps[4], GroupStep)
        assert s.steps[4].repeat == 3
        assert isinstance(s.steps[5], ParallelStep)
        assert isinstance(s.steps[6], ScenarioRefStep)
        assert isinstance(s.steps[7], GotoStep)
        assert isinstance(s.steps[8], RestartStep)

    def test_on_complete_sub_steps(self) -> None:
        raw = {
            "name": "test_on_complete",
            "steps": [
                {
                    "skill": "look_out_for",
                    "args": {"description_of_things": ["a person"]},
                    "mode": "fire_and_forget",
                    "on_complete": [
                        {"skill": "speak", "args": {"text": "Found someone!"}},
                        {"skill": "stop_navigation"},
                    ],
                }
            ],
        }
        s = Scenario.model_validate(raw)
        step = s.steps[0]
        assert isinstance(step, SkillStep)
        assert step.on_complete is not None
        assert len(step.on_complete) == 2

    def test_scenario_ref_with_stop_parent(self) -> None:
        raw = {
            "name": "test_ref",
            "steps": [{"scenario": "alert", "stop_parent": True}],
        }
        s = Scenario.model_validate(raw)
        ref = s.steps[0]
        assert isinstance(ref, ScenarioRefStep)
        assert ref.stop_parent is True

    def test_load_from_yaml_string(self) -> None:
        yaml_str = textwrap.dedent("""\
            name: yaml_test
            steps:
              - skill: speak
                args:
                  text: hello
              - group: loop
                repeat: 2
                steps:
                  - skill: wait
                    args:
                      seconds: 1.0
        """)
        raw = yaml.safe_load(yaml_str)
        s = Scenario.model_validate(raw)
        assert s.name == "yaml_test"
        assert len(s.steps) == 2


# ---------------------------------------------------------------------------
# Runner tests (mocked MCP adapter)
# ---------------------------------------------------------------------------


def _make_runner(tmp_path: Path) -> ScenarioRunner:
    """Create a ScenarioRunner with mocked internals for testing."""
    runner = object.__new__(ScenarioRunner)
    runner.config = MagicMock()
    runner.config.scenarios_dir = str(tmp_path)
    runner.config.mcp_server_url = "http://localhost:9990/mcp"
    runner._cancel_event = threading.Event()
    runner._runner_thread = None
    runner._current_scenario_name = None
    runner._current_step_index = 0
    runner._total_steps = 0
    runner._status = "idle"
    runner._on_complete_threads = []
    runner._on_complete_lock = threading.Lock()
    runner._tool_stream_cleanup = None
    runner._adapter = None
    runner._tools = {}
    runner._tools_lock = threading.Lock()
    return runner


def _write_scenario(tmp_path: Path, name: str, data: dict[str, Any]) -> None:
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.dump(data))


def _mock_adapter() -> MagicMock:
    adapter = MagicMock()
    adapter.call_tool.return_value = {
        "content": [{"type": "text", "text": "ok"}]
    }
    return adapter


class TestScenarioLoading:
    def test_load_scenario(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        _write_scenario(tmp_path, "test", {
            "name": "test",
            "steps": [{"skill": "speak", "args": {"text": "hi"}}],
        })
        s = runner._load_scenario("test")
        assert s.name == "test"

    def test_load_scenario_not_found(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        with pytest.raises(FileNotFoundError, match="not found"):
            runner._load_scenario("nonexistent")

    def test_list_scenarios(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        _write_scenario(tmp_path, "alpha", {"name": "alpha", "steps": []})
        _write_scenario(tmp_path, "beta", {"name": "beta", "steps": []})
        result = json.loads(runner.list_scenarios.__wrapped__(runner))
        assert sorted(result["scenarios"]) == ["alpha", "beta"]


class TestSequentialExecution:
    def test_steps_execute_in_order(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        runner._adapter = adapter

        # Suppress tool_update calls since we don't have a real ToolStream
        runner.tool_update = MagicMock()

        scenario = Scenario.model_validate({
            "name": "seq",
            "steps": [
                {"skill": "speak", "args": {"text": "one"}},
                {"skill": "speak", "args": {"text": "two"}},
                {"skill": "speak", "args": {"text": "three"}},
            ],
        })
        runner._execute_steps(scenario.steps, scenario.defaults)

        assert adapter.call_tool.call_count == 3
        calls = adapter.call_tool.call_args_list
        assert calls[0].args == ("speak", {"text": "one"})
        assert calls[1].args == ("speak", {"text": "two"})
        assert calls[2].args == ("speak", {"text": "three"})


class TestFailureHandling:
    def test_abort_stops_execution(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        adapter.call_tool.side_effect = Exception("boom")
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        scenario = Scenario.model_validate({
            "name": "abort_test",
            "defaults": {"on_failure": "abort"},
            "steps": [
                {"skill": "fail_skill"},
                {"skill": "should_not_run"},
            ],
        })
        with pytest.raises(RuntimeError, match="failed after"):
            runner._execute_steps(scenario.steps, scenario.defaults)

        assert adapter.call_tool.call_count == 1

    def test_skip_continues(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        call_count = 0

        def side_effect(name: str, args: Any) -> dict[str, Any]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("boom")
            return {"content": [{"type": "text", "text": "ok"}]}

        adapter.call_tool.side_effect = side_effect
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        scenario = Scenario.model_validate({
            "name": "skip_test",
            "defaults": {"on_failure": "skip"},
            "steps": [
                {"skill": "fail_skill"},
                {"skill": "good_skill"},
            ],
        })
        runner._execute_steps(scenario.steps, scenario.defaults)
        assert adapter.call_tool.call_count == 2

    def test_retry_retries(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        call_count = 0

        def side_effect(name: str, args: Any) -> dict[str, Any]:
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise Exception("transient")
            return {"content": [{"type": "text", "text": "ok"}]}

        adapter.call_tool.side_effect = side_effect
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        scenario = Scenario.model_validate({
            "name": "retry_test",
            "steps": [
                {"skill": "flaky_skill", "on_failure": "retry:3"},
            ],
        })
        runner._execute_steps(scenario.steps, scenario.defaults)
        # 2 failures + 1 success = 3 calls
        assert adapter.call_tool.call_count == 3


class TestGroupExecution:
    def test_group_repeats(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        scenario = Scenario.model_validate({
            "name": "group_test",
            "steps": [
                {
                    "group": "loop",
                    "repeat": 3,
                    "steps": [{"skill": "ping"}],
                }
            ],
        })
        runner._execute_steps(scenario.steps, scenario.defaults)
        assert adapter.call_tool.call_count == 3

    def test_infinite_group_stops_on_cancel(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        scenario = Scenario.model_validate({
            "name": "inf_test",
            "steps": [
                {
                    "group": "forever",
                    "repeat": 0,
                    "steps": [{"skill": "ping"}],
                }
            ],
        })

        # Cancel after a short delay
        def cancel_later() -> None:
            time.sleep(0.2)
            runner._cancel_event.set()

        t = threading.Thread(target=cancel_later)
        t.start()
        runner._execute_steps(scenario.steps, scenario.defaults)
        t.join()
        assert adapter.call_tool.call_count >= 1


class TestParallelExecution:
    def test_parallel_runs_concurrently(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        scenario = Scenario.model_validate({
            "name": "par_test",
            "steps": [
                {
                    "parallel": True,
                    "steps": [
                        {"skill": "speak", "args": {"text": "a"}},
                        {"skill": "speak", "args": {"text": "b"}},
                        {"skill": "speak", "args": {"text": "c"}},
                    ],
                }
            ],
        })
        runner._execute_steps(scenario.steps, scenario.defaults)
        assert adapter.call_tool.call_count == 3


class TestGotoAndRestart:
    def test_goto_label(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        # Use a counter to break the loop after second visit
        call_count = {"n": 0}
        original_call = adapter.call_tool

        def counting_call(name: str, args: Any) -> dict[str, Any]:
            call_count["n"] += 1
            if call_count["n"] >= 4:
                runner._cancel_event.set()
            return {"content": [{"type": "text", "text": "ok"}]}

        adapter.call_tool.side_effect = counting_call

        scenario = Scenario.model_validate({
            "name": "goto_test",
            "steps": [
                {"label": "top"},
                {"skill": "ping"},
                {"skill": "pong"},
                {"goto": "top"},
            ],
        })
        runner._execute_steps(scenario.steps, scenario.defaults)
        assert call_count["n"] >= 4

    def test_restart(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        call_count = {"n": 0}

        def counting_call(name: str, args: Any) -> dict[str, Any]:
            call_count["n"] += 1
            if call_count["n"] >= 3:
                runner._cancel_event.set()
            return {"content": [{"type": "text", "text": "ok"}]}

        adapter.call_tool.side_effect = counting_call

        scenario = Scenario.model_validate({
            "name": "restart_test",
            "steps": [
                {"skill": "ping"},
                {"restart": True},
            ],
        })
        runner._execute_steps(scenario.steps, scenario.defaults)
        assert call_count["n"] >= 3


class TestScenarioNesting:
    def test_scenario_ref(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        _write_scenario(tmp_path, "child", {
            "name": "child",
            "steps": [{"skill": "child_skill"}],
        })

        scenario = Scenario.model_validate({
            "name": "parent",
            "steps": [
                {"skill": "parent_before"},
                {"scenario": "child"},
                {"skill": "parent_after"},
            ],
        })
        runner._execute_steps(scenario.steps, scenario.defaults)
        assert adapter.call_tool.call_count == 3
        calls = [c.args[0] for c in adapter.call_tool.call_args_list]
        assert calls == ["parent_before", "child_skill", "parent_after"]

    def test_scenario_ref_stop_parent(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        _write_scenario(tmp_path, "stopper", {
            "name": "stopper",
            "steps": [{"skill": "sub_skill"}],
        })

        scenario = Scenario.model_validate({
            "name": "parent",
            "steps": [
                {"scenario": "stopper", "stop_parent": True},
                {"skill": "should_not_run"},
            ],
        })
        runner._execute_steps(scenario.steps, scenario.defaults)
        calls = [c.args[0] for c in adapter.call_tool.call_args_list]
        assert "sub_skill" in calls
        assert "should_not_run" not in calls


class TestCancellation:
    def test_stop_cancels_execution(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path)
        adapter = _mock_adapter()
        runner._adapter = adapter
        runner.tool_update = MagicMock()

        def slow_call(name: str, args: Any) -> dict[str, Any]:
            time.sleep(0.1)
            return {"content": [{"type": "text", "text": "ok"}]}

        adapter.call_tool.side_effect = slow_call

        scenario = Scenario.model_validate({
            "name": "cancel_test",
            "steps": [
                {"skill": "step1"},
                {"skill": "step2"},
                {"skill": "step3"},
                {"skill": "step4"},
                {"skill": "step5"},
            ],
        })

        # Cancel after first step
        def cancel_later() -> None:
            time.sleep(0.15)
            runner._cancel_event.set()

        t = threading.Thread(target=cancel_later)
        t.start()
        runner._execute_steps(scenario.steps, scenario.defaults)
        t.join()
        # Should have executed fewer than all 5 steps
        assert adapter.call_tool.call_count < 5


class TestExampleScenarios:
    """Validate that the example YAML files parse correctly."""

    def test_office_patrol_parses(self) -> None:
        p = Path(__file__).resolve().parents[3] / "examples" / "scenarios" / "office_patrol.yaml"
        if not p.exists():
            pytest.skip("Example file not found")
        with open(p) as f:
            raw = yaml.safe_load(f)
        s = Scenario.model_validate(raw)
        assert s.name == "office_patrol"

    def test_greet_and_return_parses(self) -> None:
        p = Path(__file__).resolve().parents[3] / "examples" / "scenarios" / "greet_and_return.yaml"
        if not p.exists():
            pytest.skip("Example file not found")
        with open(p) as f:
            raw = yaml.safe_load(f)
        s = Scenario.model_validate(raw)
        assert s.name == "greet_and_return"
