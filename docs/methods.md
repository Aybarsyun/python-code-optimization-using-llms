# How the pipeline evaluates a change

A patch can pass every existing test and still change what a function returns on a larger input. The [full local configuration](../configs/local-v2.toml) checks for these differences by running the original and proposed versions on generated inputs, then repeating the comparison on fresh inputs during validation.

## From a task to a patch

1. **Describe the workload.** A task lists the files the model can edit, the tests it must pass, and how to build representative inputs. A [workload adapter](../examples/ordered_dedup/workload.py) prepares calls for timing and records behavior for comparison.
2. **Generate candidates.** The full configuration gives the model up to four attempts. It uses observations of the original implementation and performance analysis to guide the first request. Later requests can include feedback on earlier attempts.
3. **Compare behavior.** The pipeline checks each edit against the task constraints, runs the project tests and compares the candidate with the original. Depending on the adapter, these comparisons can catch changes to return values, exceptions and mutated arguments. For whole programs, the adapter can compare stdout byte for byte.
4. **Measure performance.** The runner pairs measurements of the original and candidate and varies which runs first. A faster average can hide a regression on one input. The task sets separate limits for overall speedup, individual slowdowns and memory use.
5. **Validate the selected candidate.** Fresh cases check whether the improvement holds beyond the inputs used during search. The full configuration also checks outputs from timed execution and repeats observations with different Python hash seeds.

The [acceptance certificate](../src/llmopt/certificate.py) summarizes the project tests, comparisons with the original and integrity checks. In gate mode a confirmed discrepancy rules out the patch. An incomplete certificate records missing evidence and does not by itself veto a patch. Passing these checks provides evidence for the tested inputs. It cannot establish equivalence for every possible input.

## Compare with direct prompting

Use the same task, server and model as in the [README](../README.md). For example, to let the model revise its own proposals based on test and timing feedback, run

```bash
llmopt baseline examples/ordered_dedup/task.toml \
  --method self-refine --config configs/local-v2.toml \
  --model "$MODEL" --output runs/self-refine
```

| Method | Model calls | What the model receives |
| --- | --- | --- |
| `zero-shot` | 1 | Original code and an optimization request |
| `best-of-k` | Up to 4 | Independent requests for the same task |
| `self-refine` | Up to 4 | Previous test or timing feedback after the first request |
| `coffe-generate` | 1 | The original COFFE prompt, without the implementation |

The baselines rely on the project's tests for correctness. A baseline marked `improved` has delivered a patch that still needs independent evaluation. The [referee](../src/llmopt/judge.py) evaluates delivered patches on reserved inputs. It reserves inputs by their actual argument values because different random seeds can produce identical inputs.

For a comparison across multiple tasks, [judge_runs.py](../tools/judge_runs.py) expects each method's runs under `runs/<task>/rep<k>/` inside its experiment directory. Run it with `--referee` for each method using the same task suite and referee settings. [score_methods.py](../tools/score_methods.py) checks that methods were judged on comparable inputs. It reports how often a run delivered an incorrect patch and how often it delivered a faster, correct patch. Use `--complete-reps` to compare only repetitions completed by all primary methods. The task selection and the number of repetitions limit how far these results generalize.

## Prepare the COFFE tasks

The repository includes our task selection and input generators. Obtain [COFFE](https://github.com/JohnnyPeng18/Coffe) separately. From the repository root, with the virtual environment active, run

```bash
git clone https://github.com/JohnnyPeng18/Coffe.git ../Coffe
python tools/coffe_to_tasks.py --coffe ../Coffe --tasks tools/coffe_tasks.toml
python tools/coffe_prompts.py --coffe ../Coffe
python tools/coffe_file_to_tasks.py --coffe ../Coffe
```

The [function suite](../tools/coffe_tasks.toml) covers 31 tasks. The [six program tasks](../tools/coffe_file_domains) exercise stdin and stdout separately. The converters write under `benchmarks/coffe/` and record dataset provenance. To run `coffe-generate`, supply `--coffe-prompts benchmarks/coffe/coffe-prompts.json`. Review third-party code before executing it.

## Execution settings

- The local model configuration budgets 30,000 prompt characters and up to 6,000 output tokens. The original server used a 16,384-token context window. Tokenization varies by model, so adjust the limits for your server.
- [local-model.toml](../configs/local-model.toml) provides a smaller configuration with the default checks. [demo.toml](../configs/demo.toml) uses fixed proposals for the ordered deduplication example.
- For Apptainer, build the [runner](../apptainer/llmopt-runner.def) from the repository root with `apptainer build --fakeroot llmopt-runner.sif apptainer/llmopt-runner.def`. Supply `--backend apptainer --apptainer-image llmopt-runner.sif` to the run command. Rebuild the worker image whenever the code changes.
