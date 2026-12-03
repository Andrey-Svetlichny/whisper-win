# --- whisper-win shell hook -------------------------------------------------
# Tells whisper-win which pane you are working in. Windows Terminal raises no
# pane-focus event, so the shells report for themselves: this stamps a small
# file whenever a prompt is drawn and whenever a command starts.
#
# The command-start stamp is the one that matters for long-running programs. A
# pane sitting in vim or fzf draws no further prompts, so without it that pane
# would go stale and dictation would follow you to whichever pane last returned
# to a prompt.
function global:__WhisperWtStamp {
    if (-not $env:WT_SESSION) { return }   # not a Windows Terminal pane
    try {
        $dir = Join-Path $env:LOCALAPPDATA 'whisper-win\sessions'
        if (-not (Test-Path -LiteralPath $dir)) {
            New-Item -ItemType Directory -Force -Path $dir | Out-Null
        }
        $global:__WhisperWtSeq = [int]$global:__WhisperWtSeq + 1
        $payload = [ordered]@{
            wt_session = $env:WT_SESSION
            pid        = $PID
            kind       = 'win'
            cwd        = (Get-Location).Path
            profile    = $env:WT_PROFILE_ID
            seq        = $global:__WhisperWtSeq
            ts         = [Math]::Round([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000, 3)
        } | ConvertTo-Json -Compress

        # Written to a temporary name in the same directory and moved into
        # place, so a reader never catches the file half-written.
        $final = Join-Path $dir ($env:WT_SESSION + '.json')
        $temp  = "$final.$PID.tmp"
        [System.IO.File]::WriteAllText($temp, $payload, (New-Object System.Text.UTF8Encoding($false)))
        Move-Item -LiteralPath $temp -Destination $final -Force
    } catch {
        # A dictation helper must never be the reason your prompt breaks.
    }
}

# Chain onto any existing prompt rather than replacing it, so this composes with
# oh-my-posh, starship and hand-written prompts instead of fighting them.
if (-not (Test-Path function:global:__WhisperWtInnerPrompt)) {
    Rename-Item function:global:prompt global:__WhisperWtInnerPrompt -ErrorAction SilentlyContinue
    function global:prompt {
        __WhisperWtStamp
        if (Test-Path function:global:__WhisperWtInnerPrompt) { __WhisperWtInnerPrompt }
        else { "PS $($executionContext.SessionState.Path.CurrentLocation)$('>' * ($nestedPromptLevel + 1)) " }
    }
}

# Enter is the moment a command starts. AcceptLine is still what actually runs,
# so multi-line input and validation behave exactly as they did.
if (Get-Module PSReadLine) {
    Set-PSReadLineKeyHandler -Chord Enter -ScriptBlock {
        __WhisperWtStamp
        $accept = [Microsoft.PowerShell.PSConsoleReadLine].GetMethod('ValidateAndAcceptLine')
        if ($accept) { [Microsoft.PowerShell.PSConsoleReadLine]::ValidateAndAcceptLine() }
        else { [Microsoft.PowerShell.PSConsoleReadLine]::AcceptLine() }
    }
}
# --- end whisper-win shell hook ---------------------------------------------
