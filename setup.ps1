# Deploy annotation-only app to Azure Web App (source code, no Docker)
# Run from the romanian-mwe-detection directory in PowerShell

$ErrorActionPreference = "Stop"

# ── Configuration ──
$RESOURCE_GROUP = "rg-annotation"
$LOCATION = "westeurope"
$WEBAPP_NAME = "vid-annotation-app"
$PLAN_NAME = "plan-annotation"

# ── 1. Create Resource Group ──
az group create --name $RESOURCE_GROUP --location $LOCATION

# ── 2. Create App Service Plan (F1 = free) ──
az appservice plan create `
  --name $PLAN_NAME `
  --resource-group $RESOURCE_GROUP `
  --location $LOCATION `
  --is-linux `
  --sku F1

# ── 3. Create Web App ──
az webapp create `
  --resource-group $RESOURCE_GROUP `
  --plan $PLAN_NAME `
  --name $WEBAPP_NAME `
  --runtime "PYTHON:3.11"

# ── 4. Set startup command ──
az webapp config set `
  --resource-group $RESOURCE_GROUP `
  --name $WEBAPP_NAME `
  --startup-file "pip install flask && python app.py --annotation-only --host 0.0.0.0 --port 8000"

az webapp config appsettings set `
  --resource-group $RESOURCE_GROUP `
  --name $WEBAPP_NAME `
  --settings WEBSITES_PORT=8000

# ── 5. Deploy source code (zip with Linux-compatible forward slashes) ──
$deployZip = Join-Path $env:TEMP "deploy.zip"
if (Test-Path $deployZip) { Remove-Item $deployZip }

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$zip = [System.IO.Compression.ZipFile]::Open($deployZip, 'Create')

# Add app.py
[System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, (Resolve-Path "app.py").Path, "app.py") | Out-Null

# Add golden JSONL with forward slashes
[System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, (Resolve-Path "outputs\vid_golden\golden_vid_simplifications.jsonl").Path, "outputs/vid_golden/golden_vid_simplifications.jsonl") | Out-Null

$zip.Dispose()

az webapp deployment source config-zip `
  --resource-group $RESOURCE_GROUP `
  --name $WEBAPP_NAME `
  --src $deployZip

Remove-Item $deployZip


# ── 6. Show URL ──
Write-Host ""
Write-Host "========================================="
Write-Host "Annotation UI: https://${WEBAPP_NAME}.azurewebsites.net/annotate"
Write-Host "========================================="

# ── Useful commands ──
# Logs:      az webapp log tail --resource-group rg-annotation --name vid-annotation-app
# Stop:      az webapp stop     --resource-group rg-annotation --name vid-annotation-app
# Start:     az webapp start    --resource-group rg-annotation --name vid-annotation-app
# Redeploy:  az webapp deploy   --resource-group rg-annotation --name vid-annotation-app --src-path . --type zip
# SSH:       az webapp ssh      --resource-group rg-annotation --name vid-annotation-app
# Delete:    az group delete    --name rg-annotation --yes --no-wait