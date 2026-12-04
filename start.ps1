# Start whisper-win from its venv.
#
#   .\start.ps1                     dictate into the last active pane
#   .\start.ps1 --dry-run -v        log what would be typed, touch nothing
#   .\start.ps1 --language ru       pin the language
#   .\start.ps1 --install-hook      add the prompt hook to $PROFILE
#   .\start.ps1 --install-profile   add a 'Whisper' Windows Terminal profile (mic icon)
#
# Any flag is passed straight to `python -m whisper_win`.

$ErrorActionPreference = 'Stop'

# config.toml is looked up relative to the current directory.
Set-Location -LiteralPath $PSScriptRoot

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Write-Host "No .venv found at $python - see 'Install' in README.md." -ForegroundColor Red
    exit 1
}

# Without the prompt hook no pane can ever be targeted. Warn, don't block.
$hookFlags = @('--install-hook', '--print-hook', '--install-profile')
if (-not ($args | Where-Object { $hookFlags -contains $_ })) {
    $hook = Join-Path $PSScriptRoot 'whisper_win\hooks\prompt-hook.ps1'
    $profileText = ''
    if (Test-Path -LiteralPath $PROFILE) {
        $profileText = [string](Get-Content -LiteralPath $PROFILE -Raw)
    }
    if (-not ($profileText.Contains('whisper-win shell hook') -or $profileText.Contains($hook))) {
        Write-Warning ("The prompt hook is not in $PROFILE, so no pane can be dictated into. " +
                       "Run '.\start.ps1 --install-hook', then open a new pane.")
    }
}

$Host.UI.RawUI.WindowTitle = 'Whisper'
try {
    & $python -m whisper_win @args
    $code = $LASTEXITCODE
} finally {
    $Host.UI.RawUI.WindowTitle = 'Whisper'
}
exit $code
