from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.services.bootstrap import build_container


def main() -> None:
    settings = get_settings()
    container = build_container(settings)
    summary = container.kg_repo.graph_summary()
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    output_path = settings.runtime_dir / "graph_summary.json"
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved summary -> {output_path}")


if __name__ == "__main__":
    main()
