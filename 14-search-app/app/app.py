import gradio as gr
import torch

import engine

HAS_GPU = torch.accelerator.is_available()


def papers_text(query):
    found = engine.search_papers(query)
    lines = [f"**[{p.title}]({p.link})**  \n{p.published} · {p.category}"
             for p in found.itertuples()]
    return "\n\n".join(lines)


def photo_gallery(query, photo):
    if photo is None and not query:
        return []
    found = engine.search_photos(query if photo is None else photo)
    return found.path.tolist()


def report_pages(query):
    found = engine.search_report(query).drop_duplicates("page")
    return [(p.path, f"Page {p.page}") for p in found.itertuples()]


def report_answer(query):
    from answers import answer
    return answer(query)


with gr.Blocks(title="Search App") as demo:
    gr.Markdown("# Search papers, photos and a report")

    with gr.Tab("Papers"):
        box = gr.Textbox(label="What are you looking for?", submit_btn="Search")
        result = gr.Markdown()
        box.submit(papers_text, box, result, api_name="papers")

    with gr.Tab("Photos"):
        words = gr.Textbox(label="Describe it in any language", submit_btn="Search")
        photo = gr.Image(label="Or search with a photo", type="pil", height=200)
        gallery = gr.Gallery(columns=4, label="Photos")
        words.submit(lambda q: photo_gallery(q, None), words, gallery,
                     api_name="photos")
        photo.upload(lambda p: photo_gallery("", p), photo, gallery,
                     api_name="similar_photos")

    with gr.Tab("Report"):
        question = gr.Textbox(label="Ask about household money",
                              submit_btn="Search")
        reply = gr.Markdown()
        pages = gr.Gallery(columns=3, label="Pages")
        question.submit(report_pages, question, pages, api_name="pages")
        if HAS_GPU:
            question.submit(report_answer, question, reply, api_name="answer")

if __name__ == "__main__":
    demo.launch(allowed_paths=[str(engine.PHOTOS), str(engine.PAGES)])
