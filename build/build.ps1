$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Project virtual environment is missing: $Python"
}

& $Python -m PyInstaller `
    --clean `
    --noconfirm `
    --distpath (Join-Path $ProjectRoot "build\dist") `
    --workpath (Join-Path $ProjectRoot "build\work") `
    (Join-Path $ProjectRoot "build\DeepSeekWriterStudio.spec")

Write-Host "Built: $(Join-Path $ProjectRoot 'build\dist\DeepSeekWriterStudio.exe')"
