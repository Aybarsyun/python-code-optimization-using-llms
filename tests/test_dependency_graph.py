"""Standard-library tests: no model, network, pytest or target execution needed."""
from pathlib import Path
import tempfile
import unittest

from llmopt.dependency_graph import scan_repository


class DependencyGraphTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, name, source=''):
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding='utf-8')

    def pairs(self, graph):
        return {(e['source'], e['target']) for e in graph.edges}

    def test_discovers_unlisted_caller_and_transitive_impact(self):
        self.write('helpers.py', 'def f(): return 1\n')
        self.write('pipeline.py', 'from helpers import f\n')
        self.write('app.py', 'import pipeline\n')
        self.write('reports.py', 'from helpers import f as report\n')
        self.write('notes.txt', 'import imaginary')
        graph = scan_repository(self.root)
        self.assertEqual(len(graph.modules), 4)
        self.assertEqual(graph.affected('helpers.py'), ['app.py', 'pipeline.py', 'reports.py'])
        self.assertEqual(self.pairs(graph), {('pipeline.py', 'helpers.py'),
                                           ('app.py', 'pipeline.py'), ('reports.py', 'helpers.py')})

    def test_relative_aliases_and_package_reexports(self):
        self.write('pkg/__init__.py', 'from .pipeline import run\n')
        self.write('pkg/helpers.py', 'def f(): return 1\n')
        self.write('pkg/pipeline.py', 'from .helpers import f as alias\n')
        self.write('app.py', 'from pkg import run\n')
        graph = scan_repository(self.root)
        self.assertEqual(graph.affected('pkg/helpers.py'),
                         ['app.py', 'pkg/__init__.py', 'pkg/pipeline.py'])
        self.assertFalse(graph.diagnostics)

    def test_from_package_import_submodule(self):
        self.write('pkg/__init__.py')
        self.write('pkg/helper.py')
        self.write('pkg/main.py', 'from . import helper\n')
        graph = scan_repository(self.root)
        self.assertIn(('pkg/main.py', 'pkg/helper.py'), self.pairs(graph))

    def test_src_layout_and_namespace_package(self):
        self.write('src/pkg/helper.py')
        self.write('src/pkg/main.py', 'from pkg import helper\n')
        graph = scan_repository(self.root)
        self.assertEqual(graph.modules['src/pkg/helper.py'], 'pkg.helper')
        self.assertEqual(self.pairs(graph), {('src/pkg/main.py', 'src/pkg/helper.py')})
        self.assertFalse(graph.diagnostics)

    def test_cycles_terminate_and_exclude_changed_file(self):
        self.write('a.py', 'import b\n')
        self.write('b.py', 'import a\n')
        self.assertEqual(scan_repository(self.root).affected('a.py'), ['b.py'])

    def test_duplicate_module_names_are_not_guessed(self):
        self.write('a/helper.py')
        self.write('b/helper.py')
        self.write('app.py', 'import helper\n')
        graph = scan_repository(self.root, ['.', 'a', 'b'])
        self.assertEqual(graph.edges, [])
        self.assertTrue(any(d['kind'] == 'ambiguous_import' for d in graph.diagnostics))

    def test_diagnostics_and_static_analysis_without_execution(self):
        self.write('main.py', 'raise RuntimeError("must not execute")\nimport absent\n'
                             '__import__("unknown")\n')
        self.write('bad.py', 'def broken(:\n')
        kinds = {d['kind'] for d in scan_repository(self.root).diagnostics}
        self.assertTrue({'unresolved_import', 'possible_dynamic_import', 'parse_error'} <= kinds)

    def test_excluded_folders_and_symlinks(self):
        self.write('.venv/hidden.py')
        self.write('node_modules/hidden.py')
        self.write('real.py')
        (self.root / 'alias.py').symlink_to(self.root / 'real.py')
        graph = scan_repository(self.root)
        self.assertEqual(set(graph.modules), {'real.py'})
        self.assertEqual(graph.diagnostics[0]['kind'], 'skipped_symlink')

    def test_bad_root_and_unknown_changed_file_are_explicit_errors(self):
        with self.assertRaises(ValueError):
            scan_repository(self.root, ['../outside'])
        with self.assertRaises(ValueError):
            scan_repository(self.root).affected('not_here.py')

    def test_real_eventstats_example(self):
        project = Path(__file__).resolve().parents[1] / 'examples/log_pipeline/project'
        graph = scan_repository(project)
        self.assertEqual(len(graph.modules), 4)
        self.assertEqual(self.pairs(graph), {
            ('eventstats/__init__.py', 'eventstats/pipeline.py'),
            ('eventstats/pipeline.py', 'eventstats/helpers.py'),
            ('tests/test_pipeline.py', 'eventstats/__init__.py'),
        })
        self.assertEqual(graph.affected('eventstats/helpers.py'),
                         ['eventstats/__init__.py', 'eventstats/pipeline.py', 'tests/test_pipeline.py'])


if __name__ == '__main__':
    unittest.main()
