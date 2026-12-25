# ResearchAgent AI: Architecture

## 1. Environment assessment (25 December 2026)

| Item | Finding | Consequence |
|---|---|---|
| OS / Python | Windows 10 Pro, Python 3.10.2 | Meets "3.10 or later"; code avoids 3.11+ features |
| Disk | C: about 2 GB free, E: about 167 GB free | Virtual environment lives in the project on E: |
| Docker / Redis | Not installed | Job queue is database-backed, so no broker is needed |
| Git | 2.49 installed, folder not yet a repository | See `docs/DEPLOYMENT.md` |
| Credentials | No Anthropic, Telegram or SMTP settings present | Live paid/authenticated calls need configuration |

## 2. Existing project assessment

The folder was empty. There was nothing to preserve or migrate.

## 3. Architecture

```
 Browser ──> Streamlit frontend (app.py, views/)
                 │  reads/writes rows, submits jobs, records decisions
                 ▼
        ┌──────────────── Database (SQLite or PostgreSQL) ───────────────┐
        │ projects · papers · manuscript · jobs (queue) · events ·       │
        │ approvals · notification outbox · files · LangGraph checkpoints│
        └───────▲───────────────────▲──────────────────────▲─────────────┘
                │                   │                      │
   ┌────────────┴─ Background worker process (workers/agent_worker.py) ──┐
   │ job loop ─> LangGraph ─> 11 agents   scheduler      delivery loop   │
   └──────┬───────────────────┬──────────────────────────────┬───────────┘
          ▼                   ▼                              ▼
     Anthropic API   Crossref, OpenAlex, Semantic      Telegram, SMTP
                     Scholar, PubMed, arXiv, DataCite
```

The frontend never runs agents. It only writes jobs and decisions, so closing the browser has no effect on a run.

### Key decisions

| Decision | Reason |
|---|---|
| Database-backed queue with leases instead of Redis | One less paid service. Agent jobs last minutes, so polling is cheap. An expired lease is how a crash is detected |
| Research content in SQL tables, only control data in LangGraph state | Checkpoints stay small, and pages can query content directly |
| Files stored in the database | On hosted deployments the frontend and worker do not share a disk |
| Notification outbox | Notifications are written in the same transaction as the event, so a crash cannot lose them |
| Citation tokens such as `[@P12]` | Every citation points at a stored paper, so an invented one is detected by code |
| Tables and metrics inserted by code | The model places `{{table:ID}}`; it never retypes computed numbers |
| TF-IDF vectors for retrieval | Works without a second paid embedding provider |

## 4. Agent responsibility matrix

| # | Agent | Reads | Writes | Uses Claude | Validation in code |
|---|---|---|---|---|---|
| 1 | Research Planning | Project brief | Plan, objectives, questions, hypotheses | Yes | Schema |
| 2 | Literature Research | Plan | Papers, findings | Queries and ranking | Only database records are stored |
| 3 | Literature Review | Papers | Review | Yes | Citation tokens must exist |
| 4 | Gap Identification | Review, papers | Gaps | Yes | Evidence papers must exist, else marked as hypothesis |
| 5 | Methodology | Plan, gaps, dataset profile | Methodology | Yes | Schema, completeness |
| 6 | Data Analysis | Datasets | Results, charts | Choosing and interpreting (not used by "Run without AI") | All numbers computed by pandas / scikit-learn |
| 7 | Paper Writing | All approved content | Manuscript sections | Yes | Citation tokens, numbers |
| 8 | Reference Verification | Cited papers | Reference status | No | Crossref / DataCite / PubMed lookups |
| 9 | Peer Review | Manuscript | Comments | Yes | Schema |
| 10 | Revision | Comments, sections | Revisions, response document | Yes | Citation tokens |
| 11 | Humanization | Sections | Refined text | Yes | Numbers, citations, equations and tables must be identical |

## 5. Database design

- **Ownership:** `users` → `projects` → every other table by `project_id` (indexed, cascade delete).
- **Research:** `research_plans`, `research_objectives`, `papers`, `literature_findings`, `document_chunks`, `research_notes`, `literature_reviews`, `research_gaps`, `methodologies`, `datasets`, `experiment_results`.
- **Manuscript:** `manuscript_sections`, `references`, `reviewer_comments`, `revision_records` (revision, humanization and manual edits), `integrity_reports`, `stored_files`.
- **Execution:** `jobs`, `workflow_stages`, `agent_executions`, `workflow_checkpoints` (a readable index; LangGraph keeps its own tables), `execution_events`, `approval_requests`, `api_usage`, `llm_cache`.
- **Notification:** `notification_preferences`, `notification_deliveries`, `daily_summaries`.

Unique keys prevent duplicates: `execution_events.dedupe_key`, `notification_deliveries(dedupe_key, channel)`, `daily_summaries(project_id, period_date)`, `approval_requests(run_id, gate, round)`.

## 6. Workflow design

```
plan ─> [problem] ─> [objectives] ─> literature ─(too few, retry)─┐
                                         ▲────────────────────────┘
literature ─> review ─> gaps ─(unsupported)─> review
gaps ─> [gaps] ─> methodology ─(incomplete)─> methodology ─> [methodology]
 ─> analysis ─> [findings] ─> outline ─> [structure] ─> write
write ─> verify ─(bad citations)─> correct ─> verify
verify ─> peer_review ─(open comments and cycles left)─> revise ─> verify
peer_review ─> humanize ─> integrity
integrity ─(citations)─> correct · (claims)─> revise · (still failing)─> [integrity]
integrity ─> [final] ─(rejected)─> revise
[final] ─> export ─> PROJECT_COMPLETED
```

`[name]` is an approval gate. Guided mode uses all of them. Autonomous mode uses only `[integrity]`, plus `[final]` when the project requires final approval (the default). Every loop has a limit.

## 7. Notification architecture

1. An agent records an event.
2. In the same transaction, one outbox row per enabled channel is created.
3. The worker's delivery loop sends each row separately, with exponential backoff. One channel failing does not affect the other.
4. Daily summaries are created by the scheduler loop. They are at-most-once: if a crash leaves delivery uncertain, the row is marked `unknown` and is not re-sent. Other messages are retried in that case, because losing an approval request is worse than seeing it twice.

## 8. Deployment architecture

| Part | Local | Hosted |
|---|---|---|
| Frontend | `streamlit run app.py` | Streamlit Community Cloud |
| Worker | `python -m workers.agent_worker` | Render background worker, or any always-on host |
| Database | SQLite in `data/` | PostgreSQL |

## 9. Roadmap

The 17 stages of the brief are tracked in `DEVELOPMENT_STATUS.md`.

## 10. Cost assessment

| Service | Cost |
|---|---|
| Claude Opus 5.6 | $4 input / $20 output per million tokens (price list cached 10 December 2026; editable in settings). This is the main cost. No per-paper figure is given because none has been measured; the Monitoring page shows the actual usage |
| Crossref, PubMed, arXiv, DataCite | Free |
| OpenAlex, Semantic Scholar | Free access is limited and may need a key; both keys are optional settings |
| Telegram | Free |
| Email | Free with most existing mailboxes, within the provider's limits |
| Worker and PostgreSQL hosting | Usually paid for always-on use. Check the provider's current prices |

A Claude Code or claude.ai subscription does not include API access for this application.

## Why the page folder is called `views`

Streamlit treats a folder named `pages` next to `app.py` as its older multipage system until the first call to `st.navigation`. The first visitor after a start who opened a direct address such as `/projects` saw "Page not found", and `/literature` would have run that file without `app.py`. Do not rename the folder back to `pages`.
