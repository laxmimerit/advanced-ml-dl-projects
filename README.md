<p align="center">
  <a href="https://kgptalkie.com/advanced-ai-projects">
    <img src="assets/banner.jpg" alt="Advanced AI Machine Learning and Deep Learning Projects" width="100%">
  </a>
</p>

<h1 align="center">Advanced AI Machine Learning and Deep Learning Projects</h1>

<p align="center">
  Notebooks, data and the final app of the KGP Talkie course by Laxmi Kant
</p>

<p align="center">
  <a href="https://kgptalkie.com/advanced-ai-projects"><img src="https://img.shields.io/badge/Course-KGP%20Talkie-0D8A7D?style=for-the-badge" alt="Course page"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-uv-3776AB?logo=python&logoColor=white" alt="Python with uv">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Transformers">
  <img src="https://img.shields.io/badge/Qdrant-Vector%20Database-DC244C?logo=qdrant&logoColor=white" alt="Qdrant">
  <img src="https://img.shields.io/badge/Gradio-App-F97316?logo=gradio&logoColor=white" alt="Gradio">
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white" alt="Docker Compose">
</p>

<p align="center">
  <a href="#projects">Projects</a> ·
  <a href="#get-the-project">Get the project</a> ·
  <a href="#set-up-on-windows">Set up</a> ·
  <a href="#vector-database">Vector database</a> ·
  <a href="#the-search-app">The search app</a> ·
  <a href="#good-to-know">Good to know</a> ·
  <a href="#data">Data and licences</a>
</p>

---

Build search, recommendation, RAG, summarization, image and fine-tuning projects in Python, and put several of them into one app that runs with Docker. The course starts with embeddings, because every project uses them. Every model is open and runs on your own computer, so you need no paid API and no account.

## Projects

| Folder | What you build |
|---|---|
| `01-setup` | A check of your computer |
| `02-embeddings` | First embeddings, a look inside the model, choosing a model |
| `03-semantic-search` | Help-centre search: keyword, semantic, hybrid, reranking |
| `04-message-topics` | Customer messages sorted into topics that name themselves |
| `05-question-suggester` | An app that finds questions people have already asked |
| `06-paper-recommender` | A recommender for research papers |
| `07-document-qa` | Answers from a long PDF, with page numbers, and a test of those answers |
| `08-summarization` | Summaries of US bills: key sentences and a language model, compared |
| `09-image-search` | Photo search in six languages |
| `10-photo-organiser` | Duplicate photos and albums that name themselves |
| `11-plant-disease` | Plant disease classifier: no training, a small classifier, a fine-tuned vision transformer |
| `12-train-embeddings` | Your own fine-tuned embedding model, with shorter vectors |
| `13-visual-page-search` | Search and answers from the pictures of the pages |
| `14-search-app` | One search app for papers, photos and a report, tested and started with Docker |

## Get the project

Open a terminal on your Desktop and type:

```
git clone https://github.com/laxmimerit/advanced-ml-dl-projects.git
```

Without Git, choose **Code**, then **Download ZIP** on this page, unzip it on your Desktop and rename the folder to `advanced-ml-dl-projects`.

## Set up on Windows

1. Install [VS Code](https://code.visualstudio.com/) and [uv](https://docs.astral.sh/uv/).
2. Check that the project is at `Desktop\advanced-ml-dl-projects`.
3. Open the folder in VS Code, open a terminal there and type:

   ```
   uv sync
   ```

   This brings the right Python and the exact package versions from `uv.lock`.
4. Check your graphics card:

   ```
   uv run 01-setup/check_gpu.py
   ```

5. In VS Code, install the extensions Python and Jupyter. Open a notebook and choose the kernel `.venv`.

macOS and Linux work with the same commands.

## Vector database

Sections 05 and 14 use [Qdrant](https://qdrant.tech/). Install Docker Desktop, then type in this folder:

```
docker compose up -d
```

The dashboard opens at `http://localhost:6333/dashboard`.

## The search app

First run the notebooks of section 07 and section 14, because the app uses the files they write. Then:

```
docker compose --profile app up
```

With an NVIDIA card, the app also writes answers:

```
docker compose -f compose.yaml -f compose.gpu.yaml --profile app up --build
```

The app opens at `http://localhost:7860`.

## Good to know

- Run the notebooks of a folder in order. The first one writes files into `output`, and the next one reads them.
- Models and some datasets download from Hugging Face the first time.
- An NVIDIA card is best for sections 07, 08, 11, 12 and 13. Without one, the notebooks run more slowly.
- You can also open a notebook in [Google Colab](https://colab.research.google.com/). Only the notebook goes there, not the `data` folder or our `.py` files, so the first notebook of section 02 is the easiest one to try.
- If a download fails with a message about `SSLKEYLOGFILE` or a certificate, your antivirus program may be reading the connection. Close the terminal, remove the variable `SSLKEYLOGFILE` from your Windows environment variables, and open a new terminal.

## Data

| Data | Folder | Licence |
|---|---|---|
| arXiv paper titles and abstracts, `data/papers.parquet` | 06, 14 | CC0 |
| US Federal Reserve household report, `data/household-report.pdf` | 07, 13, 14 | US government work |
| Photos from PD12M, `data/photos/` | 09, 10, 14 | public domain or CC0 |
| [WixQA](https://huggingface.co/datasets/Wix/WixQA) | 03, 12 | MIT, downloaded |
| Banking77 customer messages | 04 | CC BY 4.0, downloaded |
| Quora question pairs | 05 | no licence stated on the dataset page, downloaded |
| BillSum US bills | 08 | CC0, downloaded |
| CCMT leaf photos, farms in Ghana (Mensah et al., University of Energy and Natural Resources) | 11 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), class names corrected, copies removed, downloaded |

## Course and contact

- Course: [kgptalkie.com/advanced-ai-projects](https://kgptalkie.com/advanced-ai-projects)
- All courses: [kgptalkie.com/udemy-courses](https://kgptalkie.com/udemy-courses)
- YouTube: [KGP Talkie](https://www.youtube.com/@kgptalkie)
- A question about a lesson is best asked in the Q&A of the course. For an error in the code, open an issue here.
