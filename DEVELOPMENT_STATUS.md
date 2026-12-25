# Development status

Updated 25 December 2026. All 17 stages have code and automated tests, but the system has **not yet run with a real Claude key, Telegram bot, mail server or PostgreSQL database**. Treat it as ready for a first supervised trial, not as proven in production.

## Progress by stage

"Tested" means automated tests with a fake Claude and fake outside services, unless stated.

| # | Stage | State |
|---|---|---|
| 1 | Environment inspection and architecture | Done |
| 2 | Project setup and database | Tested on SQLite with the real migrations. PostgreSQL untested |
| 3 | Claude integration | Tested, also with the real SDK against a local stand-in server. No real call made |
| 4 | Academic search | Tested, and tried live (see below) |
| 5 | Agents | Tested. Quality of real output unknown |
| 6 | LangGraph workflow | Tested, including pause, resume and routing |
| 7 | Background worker | Tested, and run as a real process |
| 8 | Events and monitoring | Tested |
| 9 | Telegram | Tested. No real message sent |
| 10 | Email | Tested, also over encrypted SMTP to a local test server. No real provider used |
| 11 | Daily summary | Tested, including at most one per project per day |
| 12 | Interface | Tested, and viewed in a browser |
| 13 | Human approvals | Tested |
| 14 | Integrity checks | Tested |
| 15 | Document export | Tested. PDFs viewed; Word files not opened in Word |
| 16 | Test suite | 100 tests pass |
| 17 | Deployment files and guide | Written. Never deployed |

## Test results

25 December 2026, Windows 10, Python 3.10.2: **98 passed, 0 failed** before the push to GitHub (commit 53f70b1). Selected checks also passed on Supabase PostgreSQL with a stand-in for Claude: autonomous run, job locking, crash recovery, cancelling.

Tests per file in an earlier run of 93 tests (five were added later):

| File | Tests |
|---|---|
| test_workflow | 31 |
| test_services | 31 |
| test_agents | 13 |
| test_notifications | 12 |
| test_interface | 6 |

Live checks without cost:

- **Academic search:** OpenAlex and Crossref returned 5 records each, PubMed 1 and arXiv none. Semantic Scholar refused the request (rate limit, no key), and the search continued without it.
- **DOI checks:** two real DOIs were confirmed, and an invented one was rejected.
- **Processes:** the worker and interface ran together. Starting a project without a Claude key failed with a clear configuration error, and the worker stopped cleanly.

## Local run in a browser

25 December 2026, started with `start_local.ps1`, using live paper search and local stand-ins for Claude and the mail server:

- A project was created and a dataset uploaded in the browser. All seven approvals were clicked, and the project reached "Completed".
- 45 real papers were found and 30 selected. All four export files were created.
- 47 emails were delivered to the test server. A simulated Claude overload was retried successfully.
- **Found and fixed:** the first visit to a direct address showed "Page not found". The page folder is now `views` instead of `pages` (see `docs/ARCHITECTURE.md`).

## Analysis without AI

The Data Analysis page has a **Run without AI (free)** button. It uses the researcher's model settings, never calls Claude and writes no interpretation. Without a chosen target it computes descriptive statistics only and says so. Two tests were added (100 passed, 0 failed, Python 3.10.2).

Not tested yet: Streamlit Cloud itself, an online worker, real Telegram and email messages.

## Pending

1. Hosted trial on Streamlit Cloud with an online worker.
2. Real Telegram and email test messages.
3. Open an exported Word file in Microsoft Word.

## Known limits

- With every alert on, one project sends about 47 messages per channel. Turn off "Each agent completion" or "Milestones" to get fewer.
- One researcher per installation. There is one shared password and no user accounts.
- Semantic Scholar often refuses requests without an API key.
- Full text comes only from arXiv and your uploads. Other papers are read as abstracts.
- Scanned PDFs are not readable (no OCR).
- Retracted papers are not detected.
- Only decimals and percentages are traced to a source. Check other whole numbers yourself.
- Complex formulas inside a sentence appear as LaTeX source in PDFs. Word files are not affected.
- A crash at the wrong moment can repeat a Telegram or email event message. Daily summaries are never repeated, but one could be lost.
- PDFs on Linux use DejaVu Serif instead of Times New Roman.

## Configuration needed

| Setting | Needed for |
|---|---|
| `ANTHROPIC_API_KEY` (or `ant auth login` on your own computer) | All agents |
| `APP_SECRET_KEY` | Saving credentials in the interface, and download links |
| Telegram token and chat ID | Telegram notifications |
| SMTP details and recipient | Email notifications |
| `DATABASE_URL`, `APP_PASSWORD`, `DASHBOARD_URL` | Hosted use |

The default model, Claude Opus 5.6, requires 30-day data retention at Anthropic. It is not available to organizations with zero data retention, unless Anthropic has authorized it.
