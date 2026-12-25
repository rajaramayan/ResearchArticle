# Starts the background worker in its own window and the web interface in this one.
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { Write-Error "Create the virtual environment first. See README.md."; exit 1 }
Start-Process -FilePath $python -ArgumentList "-m", "workers.agent_worker" -WorkingDirectory $PSScriptRoot
& $python -m streamlit run app.py --server.address localhost
