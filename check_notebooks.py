"""Check the preserved kNN examples without importing ML dependencies."""
import ast
import json
from pathlib import Path


def inspect_notebook(name):
    data = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    cells = [cell for cell in data["cells"] if cell["cell_type"] == "code"]
    sources = ["".join(cell["source"]) for cell in cells if cell["source"]]
    if not sources:
        raise ValueError(f"{name} contains no code")
    for source in sources:
        ast.parse(source, filename=name)
    return cells, "\n".join(sources)


def main():
    iris, source = inspect_notebook("kNN_sl.ipynb")
    plots = sum(
        "image/png" in output.get("data", {})
        for cell in iris for output in cell["outputs"]
    )
    if "range(1, 10)" not in source or plots != 9:
        raise ValueError(f"Expected nine Iris plots for k=1 through 9, found {plots}")
    _, graph = inspect_notebook("kNN_tf.ipynb")
    if "tf.nn.top_k" not in graph or "tf.unique_with_counts" not in graph:
        raise ValueError("Could not locate the neighbor selection and voting steps")
    print(f"Parsed both notebooks. Iris plots: {plots}. TensorFlow voting steps present.")


if __name__ == "__main__":
    main()
