"""Release-readiness checks that do not require a deep-learning runtime."""

import ast
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class ReleaseLayoutTests(unittest.TestCase):
    def test_all_local_imports_resolve_to_source_files(self):
        source_files = list(REPOSITORY_ROOT.rglob("*.py"))
        modules = {
            source_file.relative_to(REPOSITORY_ROOT)
            .with_suffix("")
            .as_posix()
            .replace("/", ".")
            for source_file in source_files
        }

        unresolved_imports = []
        for source_file in source_files:
            if source_file.is_relative_to(REPOSITORY_ROOT / "tests"):
                continue
            tree = ast.parse(source_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.module:
                    continue
                if node.module.split(".")[0] not in {"dataset", "model", "utils"}:
                    continue
                if node.module not in modules:
                    unresolved_imports.append(
                        f"{source_file.relative_to(REPOSITORY_ROOT)}: {node.module}"
                    )

        self.assertEqual(unresolved_imports, [])

    def test_release_documentation_and_dependencies_are_present(self):
        readme_path = REPOSITORY_ROOT / "README.md"
        self.assertTrue(readme_path.is_file())
        self.assertTrue((REPOSITORY_ROOT / "requirements.txt").is_file())
        self.assertTrue((REPOSITORY_ROOT / ".gitignore").is_file())
        self.assertIn("contact the corresponding author", readme_path.read_text(encoding="utf-8").lower())

    def test_clinical_dataset_directories_are_not_bundled(self):
        public_data_directory = REPOSITORY_ROOT / "data"
        self.assertFalse((public_data_directory / "4次就诊").exists())
        self.assertFalse((public_data_directory / "8次就诊").exists())
        self.assertFalse((public_data_directory / "12次就诊").exists())

    def test_public_repository_excludes_dataset_specific_binary_caches(self):
        binary_caches = list((REPOSITORY_ROOT / "data").rglob("*.pkl"))

        self.assertEqual(binary_caches, [])

    def test_gitignore_excludes_private_clinical_data(self):
        gitignore = (REPOSITORY_ROOT / ".gitignore").read_text(encoding="utf-8")

        self.assertIn("data/4次就诊/", gitignore)
        self.assertIn("data/8次就诊/", gitignore)
        self.assertIn("data/12次就诊/", gitignore)

    def test_main_entry_point_does_not_reference_private_data_or_missing_modules(self):
        source = (REPOSITORY_ROOT / "main.py").read_text(encoding="utf-8")

        self.assertNotIn("model.dirichlet", source)
        self.assertNotIn("data/4次就诊", source)

    def test_relation_embedding_capacity_covers_reverse_relations_and_no_op(self):
        source = (REPOSITORY_ROOT / "model" / "agent.py").read_text(encoding="utf-8")

        self.assertIn("self.num_rel = config['num_rel']", source)
        self.assertIn("self.NO_OP = self.num_rel", source)
        self.assertIn("nn.Embedding(self.rPAD + 1, config['rel_dim'])", source)


if __name__ == "__main__":
    unittest.main()
