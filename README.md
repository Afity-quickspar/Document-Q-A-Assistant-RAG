# PaperQA | Research abstract assistant

From the extracted paperqa folder run these commands in PowerShell. The first two require only Python 3.10+.

    python demo.py "What does BERT use during pretraining?"
    python -m unittest -v

The four demo notes are original summaries, not verbatim abstracts. Offline mode returns the best lexical match. For the web app use a clean Python 3.11 environment. In each terminal activate the same environment.

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m pip check
    python -m uvicorn api:app --host 127.0.0.1 --port 8000

In another activated terminal run:

    python -m streamlit run ui.py --server.address 127.0.0.1

Open http://localhost:8501 or http://127.0.0.1:8000/docs. Without PAPER_INDEX the server runs the offline demo. Stop the API with Ctrl+C before switching modes.

## Real corpus

Download and extract https://www.kaggle.com/datasets/Cornell-University/arxiv into data/. Use the uncompressed newline-delimited metadata snapshot. The first encoder load downloads model files. Use a new index folder every build. First try --limit 100 with a separate index.

    python rag.py data/arxiv-metadata-oai-snapshot.json index-main --limit 20000 --size 160 --overlap 32
    Get-Content index-main/ready.json
    $env:PAPER_INDEX="index-main"
    $env:CLAUDE_MODEL=Read-Host "Enter a Claude model ID enabled in your account"
    $env:ANTHROPIC_API_KEY=[System.Net.NetworkCredential]::new('',(Read-Host "API key" -AsSecureString)).Password
    python -m uvicorn api:app --host 127.0.0.1 --port 8000

Claude calls cost money and send the question and selected passages to Anthropic. Keep credentials out of files. Run locally only. Close the shell to discard session variables. Streamlit shows prior turns but each question is independent.

## Evaluation

Download https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json to data/dev-v2.0.json. Use a fresh output folder for each command. Each builds its own Wikipedia index. No Claude key needed for retrieval only.

    python evaluate.py data/dev-v2.0.json runs/tune
    Get-Content runs/tune/summary.json

Choose the highest span rate on tuning data, breaking ties by smaller k then smaller size. Substitute that pair below. The example values are illustrative. For a paid smoke test use --split tune --n 4 --generate with one size and k in a separate folder.

    python evaluate.py data/dev-v2.0.json runs/final --split test --sizes 160 --ks 3 --generate

The final command schedules 400 paid generations before retries. Omit --generate for retrieval only. Save settings, summary and rows. For human scoring, copy review.csv, enter one row per question and system, and run:

    python review.py my-review.csv

See the guide for scoring definitions and limitations. No 85% result has been established. The seven unit tests cover offline behavior, not model or provider integration. Version ranges are not a tested lockfile. After successful setup save the environment with python -m pip freeze > resolved.txt.
