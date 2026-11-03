# One live-v1 cycle: refresh each contract's minute bars, issue the forecast
# for the next hour, then score forecasts whose hour has finished.
#
# Run by Task Scheduler at 16 minutes past every hour. Yahoo's bars arrive
# about 10 minutes late and the protocol allows 15, so earlier runs would find
# the input hour incomplete. Outside eligible hours `live-issue` refuses and
# logs why; that is expected.

Set-Location (Split-Path $PSScriptRoot -Parent)
$gv = ".venv\Scripts\gold-vol.exe"
$log = "live\hourly.log"

"=== $((Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss')) UTC" |
    Out-File $log -Append -Encoding utf8
foreach ($step in @(
        @("live-fetch"),
        @("--cache", "live\bars.csv", "live-issue"),
        @("--cache", "live\bars.csv", "live-resolve"))) {
    # "$_" keeps only the message from stderr lines PowerShell wraps as errors.
    & $gv @step 2>&1 | ForEach-Object { "$_" } | Out-File $log -Append -Encoding utf8
}
