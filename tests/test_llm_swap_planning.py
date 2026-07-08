import json
import unittest

from src.action import ActionManager
from src.entity import Entity
from src.llm import LLM
from src.prompt_generator import PromptGenerator
from tools.read_json import read_robot_json


def entity(name, xyz, base_name=None, relations=None, z_extent=0.04):
    item = Entity(name, base_name=base_name or name)
    item.found = True
    item.robot_frame_pos = list(xyz)
    item.camera_frame_pos = list(xyz)
    item.world_xyz_stats = {"z_extent_m": z_extent}
    item.debug_metadata = {"world_xyz_stats": {"z_extent_m": z_extent}}
    item.scene_relations = list(relations or [])
    return item


class LLMSwapPlanningTests(unittest.TestCase):
    def test_prompt_teaches_swap_without_inventing_action(self):
        robot_info = read_robot_json("RMBENCH")
        generator = PromptGenerator(robot_info, perception=None)
        cube_1 = entity(
            "cube_1",
            [0.0, 0.0, 0.04],
            base_name="cube",
            relations=[{"type": "supported_by", "target": "breadbasket_1"}],
        )
        cube_2 = entity(
            "cube_2",
            [0.2, 0.0, 0.04],
            base_name="cube",
            relations=[{"type": "supported_by", "target": "breadbasket_2"}],
        )
        breadbasket_3 = entity(
            "breadbasket_3",
            [0.4, 0.0, 0.0],
            base_name="breadbasket",
            relations=[{"type": "free", "target": None}],
        )

        prompt = generator.run("swap the two blocks", [cube_1, cube_2, breadbasket_3])

        self.assertIn("Scene graph:", prompt)
        self.assertIn("cube_1 supported_by breadbasket_1", prompt)
        self.assertIn("breadbasket_3 free", prompt)
        self.assertIn("temporary buffer", prompt)
        self.assertIn('"action": "pick_and_place"', prompt)
        self.assertIn("never invent actions such as swap", prompt)
        self.assertIn("use Scene graph supported_by", prompt)
        self.assertIn("do not infer support or free space from weak relations", prompt)
        self.assertIn("changes that object's current position", prompt)
        self.assertNotIn("Do not output symbolic destinations", prompt)

    def test_system_prompt_requires_json_actions_and_swap_decomposition(self):
        prompt_json = json.load(open("llm_prompt.json", encoding="utf-8"))
        prompt = prompt_json["default"]

        self.assertIn("Respond only as one valid JSON array", prompt)
        self.assertIn("Never invent action names such as swap", prompt)
        self.assertIn("pick_and_place", prompt)
        self.assertIn("temporary buffer", prompt)
        self.assertIn("supported_by", prompt)
        self.assertIn("free", prompt)

    def test_llm_prompt_render_accepts_literal_json_braces(self):
        llm = LLM("dummy-model", "Ollama", False)
        llm.prompt_system = '{"action": "pick_and_place"}\n{content}'

        rendered = llm.render_prompt("User Command:\nswap the two blocks")

        self.assertIn('{"action": "pick_and_place"}', rendered)
        self.assertIn("swap the two blocks", rendered)

    def test_action_manager_propagates_planned_pick_and_place_positions(self):
        robot_info = read_robot_json("RMBENCH")
        manager = ActionManager(robot_info, perception=None)
        cube_1 = entity("cube_1", [0.0, 0.0, 0.04], base_name="cube")
        cube_2 = entity("cube_2", [0.2, 0.0, 0.04], base_name="cube")
        breadbasket_1 = entity("breadbasket_1", [0.0, 0.0, 0.0], base_name="breadbasket", z_extent=0.0)
        breadbasket_2 = entity("breadbasket_2", [0.2, 0.0, 0.0], base_name="breadbasket", z_extent=0.0)
        breadbasket_3 = entity("breadbasket_3", [0.4, 0.0, 0.0], base_name="breadbasket", z_extent=0.0)
        llm_output = json.dumps(
            [
                {"action": "pick_and_place", "parameters": ["cube_1", "breadbasket_3"]},
                {"action": "pick_and_place", "parameters": ["cube_2", "breadbasket_1"]},
                {"action": "pick_and_place", "parameters": ["cube_1", "breadbasket_2"]},
            ]
        )

        manager.run(
            llm_output,
            [cube_1, cube_2, breadbasket_1, breadbasket_2, breadbasket_3],
        )

        self.assertEqual(
            manager.robot_action_class.entities_involved,
            [
                ["cube_1", "breadbasket_3"],
                ["cube_2", "breadbasket_1"],
                ["cube_1", "breadbasket_2"],
            ],
        )
        third_pick_action = manager.robot_action_class.low_level_actions[26]
        self.assertEqual(third_pick_action["function"], "go_high")
        third_pick_entity = third_pick_action["params"][0]
        self.assertEqual(third_pick_entity.name, "cube_1")
        self.assertAlmostEqual(third_pick_entity.robot_frame_pos[0], 0.4)
        self.assertAlmostEqual(third_pick_entity.robot_frame_pos[2], 0.04)

    def test_symbolic_destination_parameters_resolve_to_memory_positions(self):
        robot_info = read_robot_json("RMBENCH")
        manager = ActionManager(robot_info, perception=None)
        cube_1 = entity("cube_1", [0.1, 0.2, 0.04], base_name="cube")
        manager.world_memory.update_from_observation([cube_1])

        symbolic = manager._match_entity_parameter("cube_1 initial position", [cube_1])

        self.assertIsNotNone(symbolic)
        self.assertEqual(symbolic.name, "cube_1 initial position")
        self.assertTrue(getattr(symbolic, "is_symbolic_position", False))
        self.assertEqual(symbolic.robot_frame_pos[:3], [0.1, 0.2, 0.04])

    def test_action_manager_rejects_impossible_pick_and_place_plan(self):
        robot_info = read_robot_json("RMBENCH")
        manager = ActionManager(robot_info, perception=None)
        cube_1 = entity("cube_1", [0.0, 0.0, 0.04], base_name="cube")
        llm_output = json.dumps(
            [{"action": "pick_and_place", "parameters": ["cube_1", "cube_1"]}]
        )

        manager.run(llm_output, [cube_1])

        self.assertEqual(manager.robot_action_class.action_names, [])
        self.assertTrue(manager.robot_action_class.all_actions_finished)


if __name__ == "__main__":
    unittest.main()
