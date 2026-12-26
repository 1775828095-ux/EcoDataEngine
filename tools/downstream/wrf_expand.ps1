# Continue only the fixed W23 expansion. Run from the repository root via
# & ./tools/downstream/wrf_expand.ps1 -Until 24
[CmdletBinding()]
param(
    [ValidateRange(1, 24)][int] $Until = 1,
    [string] $Root = 'D:/Codex/EcoDataEngine-7/outputs/collab-followup/wrf-expand',
    [string] $Weather = 'D:/Codex/EcoDataEngine-7/work/downstream-data-20261224/wrf',
    [string] $Buoys = 'D:/Codex/EcoDataEngine-7/outputs/Bilingual/wrf-next',
    [string] $Python = 'D:/Codex/EcoDataEngine-7/EcoDataEngine/.venv/Scripts/python.exe',
    [switch] $Status,
    [switch] $ReportOnly
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath $Root).Path
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$ledger = Join-Path $Root 'requests.jsonl'
$journal = Join-Path $Root 'queue.jsonl'
$stopMarker = Join-Path $Root 'STOP'
if ($Status) {
    $requests = if (Test-Path -LiteralPath $ledger) {
        Get-Content -LiteralPath $ledger -Encoding UTF8 | ConvertFrom-Json
    }
    $complete = Get-ChildItem -LiteralPath $Root -Directory | Where-Object {
        $_.Name -match '^2023[0-9]{4}$' -and (Test-Path -LiteralPath (Join-Path $_.FullName 'trial/metrics/trial.json'))
    }
    [pscustomobject]@{
        LocalReceipts = @($complete | Where-Object { $_ }).Count
        Target = 24
        StopRequested = Test-Path -LiteralPath $stopMarker
        GfsRequests = @($requests | Where-Object { $_ }).Count
        ReservedBytes = ($requests | Measure-Object -Property bytes -Sum).Sum
        Output = $Root
    } | Format-List
    if (Test-Path -LiteralPath $journal) { Get-Content -LiteralPath $journal -Tail 5 -Encoding UTF8 }
    return
}
$Python = (Resolve-Path -LiteralPath $Python).Path
$Weather = (Resolve-Path -LiteralPath $Weather).Path
$Buoys = (Resolve-Path -LiteralPath $Buoys).Path
$settings = @{
    TEMP = $Root
    TMP = $Root
    TMPDIR = $Root
    MPLCONFIGDIR = (Join-Path $Root 'mpl')
    XDG_CACHE_HOME = (Join-Path $Root 'cache')
    PYTHONPATH = "$repo;$repo/src;$repo/integrations/existing_air"
    MPLBACKEND = 'Agg'
    PYTHONUTF8 = '1'
    PYTHONDONTWRITEBYTECODE = '1'
    ECODATA_DS_MAX_CALLS = '0'
    OPENBLAS_NUM_THREADS = '1'
    OMP_NUM_THREADS = '1'
    MKL_NUM_THREADS = '1'
    NUMEXPR_NUM_THREADS = '1'
    EDE_WRF_DAY = '20230103'
}
$original = @{}
try {
    foreach ($name in $settings.Keys) {
        $original[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $settings[$name], 'Process')
    }
    if (-not $ReportOnly) {
        & $Python -B (Join-Path $PSScriptRoot 'wrf_expand_batch.py') $Root $Weather $Buoys --until $Until
        if ($LASTEXITCODE -ne 0) { throw "WRF queue paused. Check $journal and $Root/console.log" }
    }
    $id = [guid]::NewGuid().ToString('N')
    $destination = Join-Path $Root "reports/$id"
    & $Python -B (Join-Path $PSScriptRoot 'wrf_expand_report.py') $Root $destination
    if ($LASTEXITCODE -ne 0) { throw 'WRF evidence audit failed' }
    Write-Output "WRF evidence directory $destination"
} finally {
    foreach ($name in $original.Keys) {
        [Environment]::SetEnvironmentVariable($name, $original[$name], 'Process')
    }
}
