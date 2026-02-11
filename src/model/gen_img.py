from graph import build_graph
from pathlib import Path

if __name__ == "__main__":
    ROOT = Path(__file__).parent.parent.parent
    graph = (
        build_graph()
        .get_graph()
        .draw_mermaid_png(output_file_path=str(ROOT / "image.png"))
    )
