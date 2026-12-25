# Deployment

The application has three parts: the Streamlit frontend, one background worker and a database. The frontend and worker must use the same `DATABASE_URL` and `APP_SECRET_KEY`.

## Limits of free hosting

| Service | Limit | Effect |
|---|---|---|
| Streamlit Community Cloud | Apps sleep after 12 hours without visitors | Suitable for the frontend only. The worker cannot run there |
| Render background worker | No free plan | The worker needs a paid plan, or a computer that stays on |
| Render free PostgreSQL | Expires after 30 days and is then deleted after a 14-day grace period | Do not keep research in it |

Checked on 25 December 2026. See [Render's free plan](https://render.com/docs/free) and [Streamlit's app management page](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) for current rules.

**Without paid hosting:** run everything on your own computer. Notifications, including the 8:00 PM summary, are sent only while the computer is on and the worker is running. If the worker starts within 12 hours after the scheduled time, it sends the missed summary.

## 1. GitHub

```bash
git init
git add .
git status        # check that .env is not listed
git commit -m "ResearchAgent AI"
git branch -M main
git remote add origin https://github.com/YOUR_NAME/YOUR_REPOSITORY.git
git push -u origin main
```

Use a private repository if your work is unpublished.

## 2. Database

Create a PostgreSQL database with any provider and copy its connection URL. Tables are created and updated automatically when either part starts. To do it by hand: `alembic upgrade head`.

All project content, including uploads and generated files, is stored in the database, so back it up. For SQLite, stop the worker and frontend, then copy the `data` folder.

## 3. Worker on Render

1. In Render, choose **New > Blueprint** and select the repository. It reads `render.yaml`.
2. Enter the values it asks for.
3. Deploy, then check the log for `Worker ... started`.

On another Linux host, run `python -m workers.agent_worker` under a service manager such as systemd. Jobs and schedules live in the database, so restarts are safe. One worker is enough for one researcher.

## 4. Frontend on Streamlit Community Cloud

1. Create an app from the repository with `app.py` as the main file. In the advanced settings, choose the same Python version as the worker.
2. Paste the values from `.streamlit/secrets.toml.example` into **Secrets** and fill them in.
3. Set `DASHBOARD_URL` to the app's address, in the worker too, so links in notifications work.

`APP_PASSWORD` is required for hosted use, including behind a reverse proxy. Download links in notifications work without the password for seven days, so do not forward them. Change this with `DOWNLOAD_LINK_HOURS` on the worker.

## 5. Telegram

1. In Telegram, open **@BotFather**, send `/newbot` and copy the token.
2. Open your new bot and send it any message. A bot cannot write to you first.
3. Find your chat ID: open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a private browser window and read `message.chat.id`.
4. Enter both on the **Notifications** page, save, and press **Send test message**.

## 6. Email

Enter your provider's SMTP details on the **Notifications** page and send a test. Many providers, including Gmail, need an app password instead of your normal one. Use port 587 with STARTTLS or port 465 with SSL/TLS. Some hosts block outgoing SMTP ports, so test from the deployed worker as well: the test button sends from the frontend.

## 7. Daily summary

The worker checks the schedule every 30 seconds. The default is 20:00 in `Asia/Kathmandu`. Change the time, timezone and channels on the **Notifications** page. Each project gets at most one summary per day.

## Fonts

PDFs use Times New Roman when created on Windows. Linux hosts do not include it, so they use DejaVu Serif. Word files name the chosen font and use the reader's own copy.
