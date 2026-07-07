#!/usr/bin/env python3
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

from dimos.agents.scenarios.scenario_runner import ScenarioRunner
from dimos.agents.skills.navigation import NavigationSkillContainer
from dimos.agents.skills.person_follow import PersonFollowSkillContainer
from dimos.agents.web_human_input import WebInput
from dimos.core.coordination.blueprints import autoconnect
from dimos.robot.unitree.go2.connection import GO2Connection
from dimos.robot.unitree.go2.skills.speak_skill import UnitreeSpeakSkillContainer
from dimos.robot.unitree.unitree_skill_container import UnitreeSkillContainer
from dimos.skills.media.media_player_skill import MediaPlayerSkillContainer

_common_agentic = autoconnect(
    NavigationSkillContainer.blueprint(),
    PersonFollowSkillContainer.blueprint(camera_info=GO2Connection.camera_info_static),
    UnitreeSkillContainer.blueprint(camera_info=GO2Connection.camera_info_static),
    WebInput.blueprint(),
    UnitreeSpeakSkillContainer.blueprint(),
    ScenarioRunner.blueprint(),
    MediaPlayerSkillContainer.blueprint(),
)

__all__ = ["_common_agentic"]
