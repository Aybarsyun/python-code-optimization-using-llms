"""Legal stdin domains for COFFE file-level tasks, one module per task, embedded by coffe_file_to_tasks.py.

Each module defines (read with ``ast``, never imported by the converter):
  SOURCE    - which COFFE record and which of its ground-truth programs is the slow original:
              index into datasets/file/data.json, SHA-256 of its final_prompt, index into
              solutions.json prompt2groundtruth, SHA-256 of that program, and the upstream
              contest problem (identified by reading the statement; not in the dataset)
  DOMAIN    - [workload.domain] values: size, min_size, max_size, kinds (the first kind is the
              stress kind: the original's worst case), max_original_seconds
  DECLARED  - declared search and validation cases as [size, kind, seed] triples
  MAX_TESTS - how many of COFFE's correctness cases become the project's tests
  validate  - validate(text) raises ValueError unless text is legal stdin under the problem
              statement (constraints and exact line format)
  generate  - generate(size, kind, rng) -> stdin text; legal, and deterministic for a seed
and its docstring records why the task was selected. The converter copies validate, generate
and any top-level helper whose name starts with an underscore into the task's workload.py
(workers only receive that file), so they may use only builtins and the rng they are given.
"""
