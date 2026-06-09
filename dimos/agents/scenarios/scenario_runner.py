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

"""Scenario runner module for declarative YAML-based robot task sequencing."""

from __future__ import annotations

import concurrent.futures
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from dimos.agents.annotation import skill
from dimos.agents.mcp.mcp_adapter import McpAdapter, McpError
from dimos.agents.mcp import tool_stream
from dimos.agents.scenarios.schema import (
    FailurePolicy,
    GroupStep,
    GotoStep,
    LabelStep,
    ParallelStep,
    RestartStep,
    Scenario,
    ScenarioDefaults,
    ScenarioRefStep,
    SkillStep,
    Step,
    StepMode,
    WaitForStep,
)
from dimos.core.core import rpc
from dimos.core.module import Module, ModuleConfig
from dimos.utils.logging_config import setup_logger

logger = setup_logger()


class _GotoSignal(Exception):
    """Internal signal raised by goto/restart to redirect execution."""

    def __init__(self, target: str) -> None:
        self.target = target
        super().__init__(target)


class ScenarioRunnerConfig(ModuleConfig):
    scenarios_dir: str = "~/.config/dimos/scenarios"
    mcp_server_url: str = "http://localhost:9990/mcp"


class ScenarioRunner(Module):
    config: ScenarioRunnerConfig

    _adapter: McpAdapter | None = None
    _cancel_event: threading.Event
    _runner_thread: threading.Thread | None
    _current_scenario_name: str | None
    _current_step_index: int
    _total_steps: int
    _status: str
    _on_complete_threads: list[threading.Thread]
    _on_complete_lock: threading.Lock
    _tool_stream_cleanup: Any

    @rpc
    def start(self) -> None:
        super().start()
        self._cancel_event = threading.Event()
        self._runner_thread = None
        self._current_scenario_name = None
        self._current_step_index = 0
        self._total_steps = 0
        self._status = "idle"
        self._on_complete_threads = []
        self._on_complete_lock = threading.Lock()
        self._tool_stream_cleanup = None

    @rpc
    def stop(self) -> None:
        self._cancel_event.set()
        if self._runner_thread and self._runner_thread.is_alive():
            self._runner_thread.join(timeout=10.0)
        with self._on_complete_lock:
            threads = list(self._on_complete_threads)
        for t in threads:
            t.join(timeout=5.0)
        if self._tool_stream_cleanup:
            self._tool_stream_cleanup()
            self._tool_stream_cleanup = None
        super().stop()

    def _get_adapter(self) -> McpAdapter:
        if self._adapter is None:
            self._adapter = McpAdapter(url=self.config.mcp_server_url)
        return self._adapter

    def _scenarios_path(self) -> Path:
        return Path(os.path.expanduser(self.config.scenarios_dir))

    def _load_scenario(self, name: str) -> Scenario:
        base = self._scenarios_path()
        candidates = [base / f"{name}.yaml", base / f"{name}.yml", base / name]
        for p in candidates:
            if p.is_file():
                with open(p) as f:
                    raw = yaml.safe_load(f)
                return Scenario.model_validate(raw)
        raise FileNotFoundError(
            f"Scenario {name!r} not found. Searched: {[str(c) for c in candidates]}"
        )

    @skill(lifecycle="background")
    def run_scenario(self, name: str) -> str:
        """Run a YAML-defined scenario by name.

        Loads the scenario from the configured scenarios directory and executes
        each step sequentially, calling skills via MCP.

        Args:
            name: Name of the scenario file (without .yaml extension).
        """
        if self._runner_thread and self._runner_thread.is_alive():
            return f"A scenario is already running: {self._current_scenario_name}. Stop it first."

        try:
            scenario = self._load_scenario(name)
        except (FileNotFoundError, yaml.YAMLError, Exception) as e:
            return f"Failed to load scenario {name!r}: {e}"

        self._cancel_event.clear()
        self._current_scenario_name = name
        self._status = "running"
        self.start_tool("run_scenario")

        self._runner_thread = threading.Thread(
            target=self._run_scenario_thread,
            args=(scenario,),
            daemon=True,
            name=f"ScenarioRunner-{name}",
        )
        self._runner_thread.start()
        return f"Scenario {name!r} started ({len(scenario.steps)} top-level steps)."

    @skill
    def stop_scenario(self) -> str:
        """Stop the currently running scenario.

        Cancels execution after the current step finishes.
        """
        if not self._runner_thread or not self._runner_thread.is_alive():
            return "No scenario is currently running."
        name = self._current_scenario_name
        self._cancel_event.set()
        return f"Stopping scenario {name!r}. It will halt after the current step."

    @skill
    def list_scenarios(self) -> str:
        """List all available scenario files in the configured directory.

        Returns a JSON list of scenario names.
        """
        base = self._scenarios_path()
        if not base.is_dir():
            return json.dumps({"error": f"Scenarios directory not found: {base}", "scenarios": []})
        files = sorted(
            p.stem for p in base.iterdir() if p.suffix in (".yaml", ".yml") and p.is_file()
        )
        return json.dumps({"scenarios_dir": str(base), "scenarios": files})

    @skill
    def scenario_status(self) -> str:
        """Get the status of the current or last scenario execution.

        Returns JSON with scenario name, status, current step, and total steps.
        """
        return json.dumps({
            "scenario": self._current_scenario_name,
            "status": self._status,
            "current_step": self._current_step_index,
            "total_steps": self._total_steps,
        })

    def _run_scenario_thread(self, scenario: Scenario) -> None:
        try:
            self._execute_steps(scenario.steps, scenario.defaults)
            self._status = "completed"
            self.tool_update("run_scenario", f"Scenario {scenario.name!r} completed.")
        except _GotoSignal:
            self._status = "error"
            self.tool_update("run_scenario", "Unresolved goto target.")
        except Exception as e:
            if self._cancel_event.is_set():
                self._status = "cancelled"
                self.tool_update("run_scenario", f"Scenario {scenario.name!r} cancelled.")
            else:
                self._status = "failed"
                logger.exception("Scenario failed", scenario=scenario.name)
                self.tool_update("run_scenario", f"Scenario {scenario.name!r} failed: {e}")
        finally:
            with self._on_complete_lock:
                threads = list(self._on_complete_threads)
            for t in threads:
                t.join(timeout=5.0)
            self.stop_tool("run_scenario")

    def _execute_steps(self, steps: list[Step], defaults: ScenarioDefaults) -> None:
        labels: dict[str, int] = {}
        for i, step in enumerate(steps):
            if isinstance(step, LabelStep):
                labels[step.label] = i

        self._total_steps = len(steps)
        idx = 0
        while idx < len(steps):
            if self._cancel_event.is_set():
                return
            self._current_step_index = idx
            step = steps[idx]
            try:
                self._execute_one(step, defaults)
                idx += 1
            except _GotoSignal as g:
                target = g.target
                if target == "__restart__":
                    idx = 0
                elif target in labels:
                    idx = labels[target]
                else:
                    raise _GotoSignal(target)

    def _execute_one(self, step: Step, defaults: ScenarioDefaults) -> None:
        if isinstance(step, SkillStep):
            self._execute_skill_step(step, defaults)
        elif isinstance(step, GroupStep):
            self._execute_group(step, defaults)
        elif isinstance(step, ParallelStep):
            self._execute_parallel(step, defaults)
        elif isinstance(step, WaitForStep):
            self._execute_wait_for(step, defaults)
        elif isinstance(step, ScenarioRefStep):
            self._execute_scenario_ref(step)
        elif isinstance(step, GotoStep):
            raise _GotoSignal(step.goto)
        elif isinstance(step, RestartStep):
            raise _GotoSignal("__restart__")
        elif isinstance(step, LabelStep):
            pass  # no-op

    def _execute_skill_step(self, step: SkillStep, defaults: ScenarioDefaults) -> None:
        mode = step.mode or defaults.mode
        policy = FailurePolicy.parse(step.on_failure or defaults.on_failure)
        timeout = step.timeout or defaults.timeout
        adapter = self._get_adapter()

        self.tool_update("run_scenario", f"Executing: {step.skill}({step.args})")

        if mode == StepMode.fire_and_forget:
            self._fire_and_forget(step, adapter)
            return

        if mode == StepMode.wait_for_completion:
            self._call_with_retry(adapter, step.skill, step.args, policy)
            self._wait_for_tool_stop(step.skill, timeout)
            return

        # await_result (default)
        self._call_with_retry(adapter, step.skill, step.args, policy)

    def _fire_and_forget(self, step: SkillStep, adapter: McpAdapter) -> None:
        try:
            adapter.call_tool(step.skill, step.args)
        except (McpError, Exception) as e:
            logger.warning("fire_and_forget call failed", skill=step.skill, error=str(e))

        if step.on_complete:
            self._register_on_complete(step.skill, step.on_complete)

    def _call_with_retry(
        self,
        adapter: McpAdapter,
        skill_name: str,
        args: dict[str, Any],
        policy: FailurePolicy,
    ) -> str:
        attempts = 1 + (policy.max_retries if policy.action == "retry" else 0)
        last_error: Exception | None = None

        for attempt in range(attempts):
            if self._cancel_event.is_set():
                return "cancelled"
            try:
                result = adapter.call_tool(skill_name, args)
                content = result.get("content", [])
                parts = [c.get("text", "") for c in content if c.get("type") == "text"]
                text = "\n".join(parts)
                self.tool_update("run_scenario", f"  Result: {text[:200]}")
                return text
            except (McpError, Exception) as e:
                last_error = e
                logger.warning(
                    "Skill call failed",
                    skill=skill_name,
                    attempt=attempt + 1,
                    max_attempts=attempts,
                    error=str(e),
                )
                if attempt < attempts - 1:
                    time.sleep(1.0)

        if policy.action == "abort":
            raise RuntimeError(f"Skill {skill_name!r} failed after {attempts} attempt(s): {last_error}")
        # skip: just continue
        self.tool_update("run_scenario", f"  Skipped (failed): {skill_name} - {last_error}")
        return ""

    def _wait_for_tool_stop(self, skill_name: str, timeout: float) -> None:
        done = threading.Event()

        def on_msg(msg: dict[str, Any]) -> None:
            method = msg.get("method")
            params = msg.get("params") or {}
            if method == tool_stream.TOOL_STREAM_STOPPED_METHOD:
                if params.get("tool_name") == skill_name:
                    done.set()

        cleanup = tool_stream.subscribe(on_msg)
        try:
            if not done.wait(timeout=timeout):
                logger.warning("wait_for_completion timed out", skill=skill_name, timeout=timeout)
                self.tool_update("run_scenario", f"  Timed out waiting for {skill_name}")
        finally:
            cleanup()

    def _register_on_complete(self, skill_name: str, sub_steps: list[Step]) -> None:
        done = threading.Event()

        def on_msg(msg: dict[str, Any]) -> None:
            method = msg.get("method")
            params = msg.get("params") or {}
            if method == tool_stream.TOOL_STREAM_STOPPED_METHOD:
                if params.get("tool_name") == skill_name:
                    done.set()

        cleanup = tool_stream.subscribe(on_msg)

        def worker() -> None:
            try:
                done.wait()
                if self._cancel_event.is_set():
                    return
                self.tool_update("run_scenario", f"on_complete triggered for {skill_name}")
                defaults = ScenarioDefaults()
                self._execute_steps(sub_steps, defaults)
            except Exception:
                logger.exception("on_complete handler failed", skill=skill_name)
            finally:
                cleanup()
                with self._on_complete_lock:
                    self._on_complete_threads = [
                        t for t in self._on_complete_threads if t is not threading.current_thread()
                    ]

        t = threading.Thread(target=worker, daemon=True, name=f"on_complete-{skill_name}")
        with self._on_complete_lock:
            self._on_complete_threads.append(t)
        t.start()

    def _execute_group(self, group: GroupStep, defaults: ScenarioDefaults) -> None:
        iterations = group.repeat
        if iterations == 0:
            # infinite loop until cancel
            count = 0
            while not self._cancel_event.is_set():
                self.tool_update("run_scenario", f"Group {group.group!r} iteration {count + 1}")
                self._execute_steps(group.steps, defaults)
                count += 1
        else:
            for i in range(iterations):
                if self._cancel_event.is_set():
                    return
                self.tool_update("run_scenario", f"Group {group.group!r} iteration {i + 1}/{iterations}")
                self._execute_steps(group.steps, defaults)

    def _execute_parallel(self, par: ParallelStep, defaults: ScenarioDefaults) -> None:
        self.tool_update("run_scenario", f"Parallel: {len(par.steps)} steps")
        adapter = self._get_adapter()

        def run_one(step: SkillStep) -> str:
            policy = FailurePolicy.parse(step.on_failure or defaults.on_failure)
            return self._call_with_retry(adapter, step.skill, step.args, policy)

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(par.steps)) as pool:
            futures = [pool.submit(run_one, s) for s in par.steps]
            for f in concurrent.futures.as_completed(futures):
                try:
                    f.result()
                except Exception as e:
                    logger.warning("Parallel step failed", error=str(e))

    def _execute_wait_for(self, step: WaitForStep, defaults: ScenarioDefaults) -> None:
        timeout = step.timeout or defaults.timeout
        self.tool_update("run_scenario", f"Waiting for {step.wait_for} (timeout={timeout}s)")
        self._wait_for_tool_stop(step.wait_for, timeout)

    def _execute_scenario_ref(self, ref: ScenarioRefStep) -> None:
        self.tool_update("run_scenario", f"Running sub-scenario: {ref.scenario}")
        sub = self._load_scenario(ref.scenario)
        self._execute_steps(sub.steps, sub.defaults)
        if ref.stop_parent:
            self._cancel_event.set()
