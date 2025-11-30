# PowerShell helper to initialize a GitHub repo and push, ignoring datasets/
# Usage: edit the $remoteUrl variable, then run in project root (PowerShell)

param(
    [string]$remoteUrl = '',
    [string]$branch = 'main',
    [switch]$useLFS
)

if (-not $remoteUrl) {
    Write-Host "Please provide the remote URL, e.g. --remoteUrl 'git@github.com:username/repo.git'" -ForegroundColor Yellow
    exit 1
}

# Ensure .gitignore contains datasets/ (script doesn't modify it)
Write-Host "Inspecting .gitignore..."
Get-Content .gitignore | Select-String "datasets/" -Quiet | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host ".gitignore does not contain 'datasets/'. Please ensure datasets are ignored before committing." -ForegroundColor Red
    exit 1
}

if ($useLFS) {
    git lfs install
    Write-Host "Git LFS enabled. Use 'git lfs track "*.pt"' etc. as needed." -ForegroundColor Cyan
}

# Initialize repo if needed
if (-not (Test-Path .git)) {
    git init
    git checkout -b $branch
    Write-Host "Initialized new git repo on branch $branch"
}

# Add files but exclude datasets (git will respect .gitignore)
git add .

# Commit
$msg = "initial commit"
git commit -m $msg

# Add remote if provided
if ((git remote) -notcontains 'origin') {
    git remote add origin $remoteUrl
    Write-Host "Added remote origin: $remoteUrl"
}

# Push
git push -u origin $branch
Write-Host "Pushed to origin/$branch" -ForegroundColor Green

Write-Host "Notes:" -ForegroundColor Cyan
Write-Host " - datasets/ is listed in .gitignore, so dataset files won't be committed." -ForegroundColor Cyan
Write-Host " - If you need to include small metadata files inside data/, add explicit entries to .gitignore to allow them." -ForegroundColor Cyan
