# Python Code Optimization Using LLMs

This pipeline uses local LLMs to propose optimizations for Python code. It checks whether each change preserves the original behavior and measures how it affects runtime and memory use.

You can also ask the same model to optimize the code directly and compare both approaches on the same held-out inputs.

## Try it without a model

The [first example](examples/ordered_dedup) removes duplicates while preserving the order in which values appear. For `[3, 1, 3, 2]`, the answer should be `[3, 1, 2]`. A rewrite using `sorted(set(values))` returns `[1, 2, 3]`. The example replays that mistake, a version that preserves order, and a duplicate of the second proposal.

Use Python 3.11 or newer on Linux or WSL 2. Run the following from the repository root. The local backend runs code directly on your machine. Use it only for reviewed examples like this one.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

llmopt validate examples/ordered_dedup/task.toml
llmopt run examples/ordered_dedup/task.toml \
  --config configs/demo.toml \
  --backend local --allow-unsafe-local \
  --output runs/dedup
llmopt report runs/dedup
```

Look for the failed order check and the duplicate in the **Attempts** table. The second proposal still has to meet the performance and memory limits on fresh inputs. Results can vary with machine load.

Each run writes a human-readable `report.md` and a machine-readable `result.json`. If a proposal passes, the run also saves `accepted.patch` for review. Your source files stay unchanged. Use a new output directory for each run.

## Run with a local LLM

Start an OpenAI-compatible Chat Completions server that supports JSON responses. The [local configuration](configs/local-v2.toml) points to `http://127.0.0.1:8000/v1`. Set `MODEL` to the model name your server exposes. If the server requires a key, set `LOCAL_MODEL_API_KEY` in your environment.

```bash
docker build -t llmopt-runner:0.1.0 .
export MODEL="your-served-model-name"
llmopt run examples/ordered_dedup/task.toml \
  --config configs/local-v2.toml \
  --model "$MODEL" \
  --output runs/model-dedup
```

The host sends task context and source code to the configured model endpoint. Docker runs the workers with networking disabled. Treat generated code as untrusted and use an isolated environment without sensitive files or credentials. Keep run directories private because they can contain source code and model responses.

## Where to start

- [Define a task](examples/ordered_dedup/task.toml) by specifying editable files, protected tests, workloads and acceptance thresholds. The [workload adapter](examples/ordered_dedup/workload.py) builds inputs and records what the function does.
- [Try a multi-file example](examples/log_pipeline) that measures the full workflow from parsing log records to producing a summary.
- [Read about validation, baselines and COFFE](docs/methods.md) to compare the pipeline with direct prompting or prepare benchmark tasks.

## Development

```bash
python -m pip install -e '.[dev]'
make check
```

`make check` runs the linter, type checker and tests that do not require Docker or stable timing. Run `make selftest` separately on an idle machine for timing-sensitive tests.

## License

The pipeline is available under the [MIT License](LICENSE). External datasets and model weights are distributed separately under their own terms.
