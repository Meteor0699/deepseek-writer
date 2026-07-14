@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem Publish this checkout to its configured GitHub origin without staging build artifacts or secrets.
cd /d "%~dp0"

set "COMMIT_MESSAGE=%~1"
if "%COMMIT_MESSAGE%"=="" set "COMMIT_MESSAGE=Update DeepSeek Writer Studio"

where git >nul 2>&1
if errorlevel 1 (
    echo ERROR: Git is not installed or is not available on PATH.
    exit /b 1
)

where gh >nul 2>&1
if errorlevel 1 (
    echo GitHub CLI was not found. Attempting installation with winget...
    where winget >nul 2>&1
    if errorlevel 1 (
        echo ERROR: winget is unavailable. Install GitHub CLI manually, then run this script again.
        exit /b 1
    )
    winget install --id GitHub.cli --exact --source winget --accept-source-agreements --accept-package-agreements
    if errorlevel 1 (
        echo ERROR: GitHub CLI installation failed.
        exit /b 1
    )
    echo GitHub CLI was installed. Close this window, open a new Command Prompt, and run this script again.
    exit /b 0
)

gh auth status >nul 2>&1
if errorlevel 1 (
    echo GitHub authentication is required. A browser sign-in flow will open now.
    gh auth login --web --git-protocol https
    if errorlevel 1 (
        echo ERROR: GitHub authentication was not completed.
        exit /b 1
    )
)

git rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
    echo ERROR: This script must be run from the DeepSeek Writer repository.
    exit /b 1
)

git remote get-url origin >nul 2>&1
if errorlevel 1 (
    echo ERROR: No GitHub origin remote is configured.
    exit /b 1
)

git diff --check
if errorlevel 1 (
    echo ERROR: Source formatting errors were found. Nothing was committed.
    exit /b 1
)

if exist ".venv\Scripts\python.exe" (
    echo Running the local test suite...
    ".venv\Scripts\python.exe" -m pytest -q
    if errorlevel 1 (
        echo ERROR: Tests failed. Nothing was committed.
        exit /b 1
    )
)

rem Add modified tracked project files and this script only. Ignored build outputs remain untracked.
git add -u -- .
git add -- "%~nx0"

git diff --cached --name-only | findstr /i /e ".exe" ".msi" ".env" ".pem" ".key" ".pfx" ".p12" >nul
if not errorlevel 1 (
    echo ERROR: A protected executable, credential, or secret-like file was staged.
    echo Review the staged files with: git diff --cached --name-only
    exit /b 1
)

git diff --cached --quiet
if not errorlevel 1 (
    echo No tracked changes are available to publish.
    exit /b 0
)

git commit -m "%COMMIT_MESSAGE%"
if errorlevel 1 (
    echo ERROR: Commit failed. Check your Git user.name and user.email configuration.
    exit /b 1
)

for /f "delims=" %%B in ('git branch --show-current') do set "BRANCH=%%B"
if "%BRANCH%"=="" (
    echo ERROR: Detached HEAD is not supported by this publish script.
    exit /b 1
)

git push -u origin "%BRANCH%"
if errorlevel 1 (
    echo ERROR: Push failed. Your commit remains local.
    exit /b 1
)

for /f "delims=" %%B in ('gh repo view --json defaultBranchRef --jq ".defaultBranchRef.name"') do set "BASE_BRANCH=%%B"
if "%BASE_BRANCH%"=="" set "BASE_BRANCH=main"

gh pr view --head "%BRANCH%" --json url >nul 2>&1
if errorlevel 1 (
    gh pr create --draft --base "%BASE_BRANCH%" --head "%BRANCH%" --title "%COMMIT_MESSAGE%" --body "Automated publication of the current DeepSeek Writer Studio changes."
    if errorlevel 1 (
        echo WARNING: The branch was pushed, but a draft pull request could not be created.
        exit /b 0
    )
)

echo Publish complete. The current branch is pushed and has a draft pull request.
exit /b 0
