import hashlib
import json
from pathlib import Path
from typing import Any

root = Path(__file__).resolve().parents[1]


def refresh(proposal: dict[str, Any], project: Path) -> None:
    for edit in proposal["edits"]:
        source = project / edit["path"]
        edit["original_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()


def main() -> None:
    for manifest in sorted((root / "examples").glob("*/replay.json")):
        proposals = json.loads(manifest.read_text(encoding="utf-8"))
        for proposal in proposals:
            if isinstance(proposal, dict):
                refresh(proposal, manifest.parent / "project")
        manifest.write_text(json.dumps(proposals, indent=2) + "\n", encoding="utf-8", newline="")

    # Self-test fixtures wrap each proposal and target the example of the same name.
    for manifest in sorted((root / "selftests").glob("*/candidates.json")):
        fixtures = json.loads(manifest.read_text(encoding="utf-8"))
        for fixture in fixtures:
            refresh(fixture["proposal"], root / "examples" / manifest.parent.name / "project")
        manifest.write_text(json.dumps(fixtures, indent=2) + "\n", encoding="utf-8", newline="")


if __name__ == "__main__":
    main()
