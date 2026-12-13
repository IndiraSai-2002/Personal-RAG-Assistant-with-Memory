# Personal RAG Assistant with Memory

Ask questions about your own PDFs, Markdown notes, and text files from an
interactive terminal chat. The assistant retrieves relevant passages from a
local Chroma database and keeps the last 10 conversation exchanges available
for follow-up questions.

## Requirements

- Python 3.10 or newer
- An Anthropic API key
- PDF, Markdown, or plain-text files to search

The first run downloads the `all-MiniLM-L6-v2` embedding model. Document
embeddings and the Chroma index are stored locally in `.chroma/`. Questions
and retrieved excerpts are sent to Anthropic to generate answers. Keep personal
documents and your API key private; `docs/`, `.chroma/`, and `.env` are excluded
from Git.

## Setup

Create and activate a virtual environment, then install dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux, use:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `ANTHROPIC_API_KEY` in `.env`. The model can be changed with
`ANTHROPIC_MODEL`; defaults are provided in `.env.example`.

## Add documents and run

Put `.pdf`, `.md`, `.markdown`, or `.txt` files in `docs/` (subdirectories are
searched too), then start the assistant:

```bash
python rag.py
```

You can also choose custom document and index directories:

```bash
python rag.py --docs path/to/notes --db path/to/chroma-index
```

The index is updated from the files currently in the documents directory when
the program starts; unchanged documents are not re-embedded. Removed files are
removed from the local index. Type `exit` or `quit` to end the chat.

## How it works

- PDF, Markdown, and text files are loaded and split into 1,000-character
  chunks with 200 characters of overlap.
- `all-MiniLM-L6-v2` creates local embeddings; Chroma stores and searches them.
- Anthropic answers from retrieved excerpts and cites the source file and page.
- Recent conversation context is limited to 10 user/assistant exchanges.
- If retrieved excerpts do not support an answer, the assistant is instructed
  to say it does not know.

## Tests

Run the focused tests with:

```bash
python -m unittest discover -s tests
```

Application code is in `src/personal_rag_assistant/`; run it from the project
root with `python rag.py`.
