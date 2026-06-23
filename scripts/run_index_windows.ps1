if (!(Test-Path .env)) {
  Copy-Item .env.example .env
  Write-Host "Created .env from .env.example. Update CHAT_API_KEY if you want to use app.ask."
}

python -m app.ingest
