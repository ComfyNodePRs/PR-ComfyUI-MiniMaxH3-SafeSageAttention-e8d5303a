import json
from pathlib import Path
import unittest

from safe_sageattention import NODE_ID


ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "examples" / "minimax_h3_1080_safe_workflow.json").open() as handle:
            workflow = json.load(handle)
        cls.workflow = workflow
        cls.nodes = {node["id"]: node for node in workflow["nodes"]}

    def test_minimal_workflow_uses_safe_node(self):
        self.assertEqual(self.nodes[4]["type"], NODE_ID)
        self.assertEqual(self.nodes[4]["mode"], 0)
        self.assertEqual(len(self.workflow["nodes"]), 5)

    def test_safe_node_registry_metadata_matches_package(self):
        properties = self.nodes[4]["properties"]
        self.assertEqual(properties["cnr_id"], "minimax-h3-sage-safe")
        self.assertEqual(properties["ver"], "0.1.0")
        self.assertEqual(properties["Node name for S&R"], NODE_ID)
        self.assertEqual(
            properties["aux_id"],
            "liaowu-boos/ComfyUI-MiniMaxH3-SafeSageAttention",
        )

    def test_model_chain_links_are_consistent(self):
        loader = self.nodes[2]
        generic_sage = self.nodes[3]
        safe_patch = self.nodes[4]
        easy_cache = self.nodes[5]
        self.assertEqual(loader["outputs"][0]["links"], [1])
        self.assertEqual(generic_sage["inputs"][0]["link"], 1)
        self.assertEqual(generic_sage["outputs"][0]["links"], [2])
        self.assertEqual(safe_patch["inputs"][0]["link"], 2)
        self.assertEqual(safe_patch["outputs"][0]["links"], [3])
        self.assertEqual(easy_cache["inputs"][0]["link"], 3)
        self.assertEqual(
            self.workflow["links"],
            [
                [1, 2, 0, 3, 0, "MODEL"],
                [2, 3, 0, 4, 0, "MODEL"],
                [3, 4, 0, 5, 0, "MODEL"],
            ],
        )

    def test_public_example_contains_no_regression_fixture_traces(self):
        serialized = json.dumps(self.workflow, ensure_ascii=False)
        for trace in (
            "h3_lq_stash",
            "h3_diag_",
            "source_validation_prompt_id",
            "completed_prompt_id",
            "runtime_patch_sha256",
            "stable_4v4a_",
        ):
            self.assertNotIn(trace, serialized)


if __name__ == "__main__":
    unittest.main()
