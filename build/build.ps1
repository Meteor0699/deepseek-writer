param(
    [ValidatePattern('^[A-Za-z0-9._-]+$')]
    [string]$Name = "DeepSeekWriterStudio"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Project virtual environment is missing: $Python"
}

$PreviousExecutableName = $env:DEEPSEEK_WRITER_EXE_NAME
try {
    $env:DEEPSEEK_WRITER_EXE_NAME = $Name
    & $Python -m PyInstaller `
        --clean `
        --noconfirm `
        --distpath (Join-Path $ProjectRoot "build\dist") `
        --workpath (Join-Path $ProjectRoot "build\work") `
        (Join-Path $ProjectRoot "build\DeepSeekWriterStudio.spec")
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE."
    }
}
finally {
    $env:DEEPSEEK_WRITER_EXE_NAME = $PreviousExecutableName
}

$Output = Join-Path $ProjectRoot "build\dist\$Name.exe"
if (-not (Test-Path -LiteralPath $Output)) {
    throw "PyInstaller did not create the expected executable: $Output"
}
Write-Host "Built: $Output"
