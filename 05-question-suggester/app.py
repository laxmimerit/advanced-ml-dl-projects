import json
from pathlib import Path

import gradio as gr
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

output = Path(__file__).parent / "output"
settings = json.loads((output / "settings.json").read_text())
model = SentenceTransformer(settings["model"])
client = QdrantClient("http://localhost:6333")


def suggest(text):
    if len(text.split()) < 3:
        return "Keep typing...", []

    vector = model.encode(text)
    points = client.query_points("questions", query=vector, limit=5).points
    rows = [[p.payload["question"], round(p.score, 2)] for p in points]

    if points[0].score >= settings["duplicate_threshold"]:
        notice = f"**This may already be answered:** {rows[0][0]}"
    else:
        notice = "This looks like a new question."
    return notice, rows


with gr.Blocks(title="Ask a question") as demo:
    gr.Markdown("# Ask a question")
    box = gr.Textbox(
        label="Your question", placeholder="How do I ...", autofocus=True)
    notice = gr.Markdown("Keep typing...")
    table = gr.Dataframe(
        headers=["Similar questions", "Similarity"], interactive=False,
        column_widths=["80%", "20%"])
    box.input(suggest, box, [notice, table], trigger_mode="always_last",
              show_progress="hidden", api_name="suggest")

if __name__ == "__main__":
    demo.launch()
