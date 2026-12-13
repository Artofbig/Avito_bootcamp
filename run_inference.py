"""Run the same inference cells locally and on Kaggle without a Jupyter dependency."""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Сформировать рекомендации по данным задания.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Каталог с исходными Parquet.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--extra", action="store_true", help="Использовать requests_extra.parquet.")
    parser.add_argument("--preview", action="store_true", help="Обработать первые 12 запросов.")
    args = parser.parse_args()
    requests = "requests_extra.parquet" if args.extra else "requests.parquet"
    for name in ("history.parquet", "catalog.parquet", requests):
        if not (args.data_dir / name).is_file():
            parser.error(f"Отсутствует {args.data_dir / name}")
    notebook = ROOT / ("16_answer_extra.ipynb" if args.extra else "15_answer.ipynb")
    os.environ.update(
        RECSYS_INPUT=str(args.data_dir.resolve()),
        RECSYS_OUTPUT=str(args.output_dir.resolve()),
        RECSYS_MODEL_DIR=str(ROOT / "models" / "cb_200"),
        RECSYS_PREVIEW="1" if args.preview else "0",
    )
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    # Общий словарь сохраняет переменные между ячейками, как в Jupyter.
    scope = {"__name__": "__main__"}
    for index, cell in enumerate(cells, start=1):
        if cell["cell_type"] == "code":
            code = compile("".join(cell["source"]), f"{notebook.name}, cell {index}", "exec")
            exec(code, scope)


if __name__ == "__main__":
    main()
