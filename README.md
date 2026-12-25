# ResearchAgent AI

A multi-agent platform that helps researchers plan a study, find and review literature, analyse data, and write, review and format a manuscript. Eleven agents work through a LangGraph workflow, using Claude Opus. A separate worker does the work, so you can close the browser and follow progress by Telegram and email.

It prepares manuscripts. It never submits them, and you remain responsible for checking the result before you use it.

## Start on Windows

You need Python 3.10 or later and a [Claude Console](https://platform.claude.com) account with API credit. A claude.ai or Claude Code subscription does not include API access.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env      # then add APP_SECRET_KEY
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
.\start_local.ps1
```

With an API key, put it in `.env`. Hosted deployments always need a key.

The script opens the worker in a second window and the interface at http://localhost:8501. To start them yourself, use two terminals:

```powershell
.venv\Scripts\python -m workers.agent_worker
.venv\Scripts\python -m streamlit run app.py --server.address localhost
```

The `--server.address localhost` part keeps the interface private to this computer. To open it from other devices, leave it out and set `APP_PASSWORD`.

If PowerShell blocks the script, use the two commands above.

## Your first project

1. **Notifications:** connect Telegram and email, and send a test message to each.
2. **Projects:** create a project. Guided mode asks for your decision at seven points. Autonomous mode asks only before the final documents, unless you turn that off.
3. **Literature** and **Data Analysis:** upload your own papers and datasets, if you have any. To analyse data without an API key, choose "Use my settings" under Model settings, save, and press **Run without AI (free)**. You get tables, models and charts, but no written interpretation.
4. **Projects > Manage project:** start the research.
5. Decide on requests from the Dashboard when you are notified.
6. **Final Export:** download the Word, PDF, Markdown and BibTeX files.

Set a cost warning and a limit in the project before the first run. API use is billed by Anthropic.

## What the software checks

| Risk | Protection |
|---|---|
| Invented papers | Papers enter a project only from Crossref, OpenAlex, Semantic Scholar, PubMed, arXiv or your uploads. Every citation must point to one of them |
| Wrong reference details | Cited papers are compared with Crossref, DataCite or PubMed, and get a status |
| Invented results | Metrics come from pandas and scikit-learn. Decimals and percentages in the text must match data, results or literature |
| Changed meaning during language refinement | Numbers, citations, equations and tables must be identical, or the original is kept |
| Missing results | The manuscript shows `[MISSING: ...]` instead of made-up findings |

These checks reduce errors but cannot prove that every sentence is right. Whole numbers without a percent sign are not traced automatically.

## Tests

```bash
pip install -r requirements-dev.txt
bash tests/run_all.sh
```

Tests use a fake Claude and fake databases. They need no keys and cost nothing.

## More

- [Architecture](docs/ARCHITECTURE.md)
- [Deployment, Telegram and email setup](docs/DEPLOYMENT.md)
- [Development status](DEVELOPMENT_STATUS.md)
