"""Answer a question from the report pages that the search finds."""
from transformers import AutoModelForImageTextToText, AutoProcessor

import engine

name = "Qwen/Qwen3.5-4B"
processor = AutoProcessor.from_pretrained(name)
model = AutoModelForImageTextToText.from_pretrained(name, device_map="auto")

RULES = """Answer the question using only the report pages below.
Answer in one short sentence and end it with the page number, like [page 12].
If the question asks for a number, give that number first, in digits.
If the pages do not contain the answer, reply only: The report does not say."""


def answer(question):
    found = engine.search_report(question)
    parts = [f"[page {c.page}]\n{c.text}" for c in found.itertuples()]
    prompt = "\n\n".join([RULES, *parts, f"Question: {question}"])
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False,
        tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=120, do_sample=False)
    reply = output[0, inputs["input_ids"].shape[1]:]
    return processor.decode(reply, skip_special_tokens=True).strip()
