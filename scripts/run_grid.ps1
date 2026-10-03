# Full experiment grid, with crash resume.
#
# Safe to re-run at any time. Completed cells are detected from their result
# JSON and skipped; a cell that died mid-training resumes from its last-epoch
# checkpoint. So after a disconnect, power cut, or Ctrl-C, just run this
# script again - it picks up where it stopped instead of starting over.
#
# LAYOUT THIS SCRIPT ASSUMES (repo root, one level above scripts\)
#   Codes\        train.py, aggregate.py, figures.py, common\...
#   Results\      <dataset>\configs\, <dataset>\results\
#   Tables\ Figures\   written by aggregate.py / figures.py
#   diagnostics\  diag_splits.py and friends
#
# WHICH CELLS ARE REALLY COLD START
#
# A directory named `drug_coldstart` is not evidence that the split is cold.
# Measured over all 10 folds of the files shipped in DCGAT's data.zip
# (`python diagnostics\diag_splits.py`), only one of the four prefold
# cold-start directories holds out an unseen entity:
#
#   yamanishi/drug_coldstart      100% of test pairs unseen  -> GENUINE
#   yamanishi/protein_coldstart     0% unseen proteins       -> MISLABELLED
#   luo/drug_coldstart              0% unseen drugs          -> MISLABELLED
#   luo/protein_coldstart           0% unseen proteins       -> MISLABELLED
#
# BindingDB and DrugBank are unaffected: their splits are built at run time by
# utils/utils.py:157-168, which partitions on unique entity ids and is correct.
#
# So the grid treats the three mislabelled directories as what they measurably
# are - extra warm-start cells:
#
#   * ABLATIONS run on GENUINE cold cells only. That is where the modules are
#     predicted to matter, and it is the only place a cold-start claim can be
#     made. This is also the bulk of the compute, so the saving is large.
#   * The MAIN comparison still runs on the mislabelled cells, because
#     reproducing DCGAT's published "cold start" numbers on the exact files
#     they used is evidence for the split finding. Those rows are tagged
#     is_cold_as_labelled=false in every result JSON by train.py, and
#     aggregate.py carries the tag into the tables. Use -SkipMislabelled to
#     drop them entirely.
#
# Replication unit differs by dataset: bindingdb/drugbank use 5 seeds,
# yamanishi/luo use the 10 precomputed folds.
#
# Concurrency: each run peaks around 2 GB, so 4 at once fits a 12 GB GPU.
#
# Usage:
#   .\scripts\run_grid.ps1                    # everything (resumes if partial)
#   .\scripts\run_grid.ps1 -Phase main
#   .\scripts\run_grid.ps1 -Phase ablation
#   .\scripts\run_grid.ps1 -Dataset luo       # one dataset at a time
#   .\scripts\run_grid.ps1 -ValMode cold      # re-derive a cold validation split
#   .\scripts\run_grid.ps1 -SkipMislabelled   # genuine cold + warm only
#   .\scripts\run_grid.ps1 -AblationUnits 5   # fewer replicates for ablations
#   .\scripts\run_grid.ps1 -DryRun            # 2 epochs per run, wiring check
#   .\scripts\run_grid.ps1 -Status            # what is done, run nothing
#   .\scripts\run_grid.ps1 -NoResume          # force a clean rerun

param(
    [ValidateSet("all", "main", "ablation")] [string]$Phase = "all",
    [ValidateSet("all", "bindingdb", "drugbank", "yamanishi", "luo")]
    [string]$Dataset = "all",
    # Every result behind the current defaults was measured with `inherit`,
    # which keeps the baseline's own validation set so the comparison differs
    # in the model and nothing else. `cold` re-derives a validation split that
    # matches the test condition - a different protocol, not a better one.
    # Runs of the two must never be aggregated together.
    [ValidateSet("inherit", "cold")] [string]$ValMode = "inherit",
    [int]$Jobs = 4,
    [int]$AblationUnits = 0,
    [switch]$SkipMislabelled,
    [switch]$DryRun,
    [switch]$Status,
    [switch]$NoResume
)

$ErrorActionPreference = "Stop"
$root        = Split-Path -Parent $PSScriptRoot
$code        = Join-Path $root "Codes"
$resultsRoot = Join-Path $root "Results"
$diagDir     = Join-Path $root "diagnostics"
Set-Location $code

$python = "python"
$extraFlags = " --val-mode $ValMode --out-root `"$resultsRoot`""
if ($DryRun)   { $extraFlags += " --dry-run" }
if ($NoResume) { $extraFlags += " --no-resume" }

$seedDatasets = @("bindingdb", "drugbank")
$foldDatasets = @("yamanishi", "luo")
$splits   = @("random", "cold_drug", "cold_target")
$balances = @("balanced", "unbalanced")

$mainVariants     = @("full", "dcgat_repro")
$ablationVariants = @("no_globalgraph", "no_cns", "no_hardneg",
                      "no_contrastive", "cns_soft", "no_ecfp", "with_proj",
                      "no_profiles", "no_ecfp_profiles", "with_coldsim",
                      "no_csls")

# Measured by diagnostics\diag_splits.py, not assumed from directory names.
# Anything not listed here is constructed at run time by a splitter that is
# correct.
$mislabelled = @("yamanishi|cold_target", "luo|cold_drug", "luo|cold_target")

function Get-Coldness($ds, $split) {
    if ($split -eq "random") { return "warm" }
    if ($mislabelled -contains "$ds|$split") { return "mislabelled" }
    return "genuine"
}

# Cold-start fold dirs are shared across balance for the prefold datasets,
# so running both would duplicate identical work.
function Skip-Duplicate($ds, $split, $balance) {
    return ($foldDatasets -contains $ds) -and
           ($split -ne "random") -and ($balance -eq "unbalanced")
}

function Build-Jobs {
    param(
        [string[]]$Variants,
        [bool]$GenuineColdOnly,
        [int]$UnitCap = 0
    )
    $variants = $Variants
    $genuineColdOnly = $GenuineColdOnly
    $unitCap = $UnitCap
    $out = @()
    foreach ($ds in ($seedDatasets + $foldDatasets)) {
        if ($Dataset -ne "all" -and $ds -ne $Dataset) { continue }
        $isFold = $foldDatasets -contains $ds
        $units  = if ($isFold) { 1..10 } else { 0..4 }
        if ($unitCap -gt 0 -and $units.Count -gt $unitCap) {
            $units = $units[0..($unitCap - 1)]
        }
        $flag = if ($isFold) { "--fold" } else { "--seed" }

        foreach ($split in $splits) {
            $coldness = Get-Coldness $ds $split
            # ablations belong only on cells that are really cold
            if ($genuineColdOnly -and $coldness -ne "genuine") { continue }
            if ($SkipMislabelled -and $coldness -eq "mislabelled") { continue }

            foreach ($balance in $balances) {
                if (Skip-Duplicate $ds $split $balance) { continue }
                foreach ($variant in $variants) {
                    foreach ($u in $units) {
                        $unitName = if ($isFold) { "fold$u" } else { "seed$u" }
                        $out += [PSCustomObject]@{
                            Dataset  = $ds
                            Coldness = $coldness
                            Tag      = "${split}_${balance}_${variant}_${unitName}"
                            Cmd      = "$python train.py --dataset $ds --split $split " +
                                       "--balance $balance --variant $variant $flag $u$extraFlags"
                        }
                    }
                }
            }
        }
    }
    return $out
}

# --- preflight: re-measure the splits rather than trusting this file ------
Write-Host ""
Write-Host "Split audit (measured, not assumed):" -ForegroundColor Cyan
& $python (Join-Path $diagDir "diag_splits.py") 2>&1 |
    Select-String -Pattern "===|mean:" | ForEach-Object { Write-Host "  $($_.Line)" }

# A results directory mixing the two validation protocols produces tables that
# average across them without saying so, so check before adding to it.
$foreign = @()
foreach ($ds in ($seedDatasets + $foldDatasets)) {
    $rd = Join-Path (Join-Path $resultsRoot $ds) "results"
    if (-not (Test-Path $rd)) { continue }
    foreach ($f in Get-ChildItem $rd -Filter "run_*.json" -ErrorAction SilentlyContinue) {
        try { $rec = Get-Content $f.FullName -Raw | ConvertFrom-Json } catch { continue }
        if ($rec.val_mode -and $rec.val_mode -ne $ValMode) { $foreign += $f.Name }
    }
}
if ($foreign.Count -gt 0) {
    Write-Host ""
    Write-Host ("WARNING: $($foreign.Count) existing result(s) used a different " +
                "--val-mode than '$ValMode'.") -ForegroundColor Red
    $foreign | Select-Object -First 5 | ForEach-Object { Write-Host "  $_" }
    if ($foreign.Count -gt 5) { Write-Host "  ... and $($foreign.Count - 5) more" }
    Write-Host ("Delete them, or rerun with -ValMode matching them. aggregate.py " +
                "does not separate the two protocols.") -ForegroundColor Yellow
}

$cells = @()
if ($Phase -eq "all" -or $Phase -eq "main") {
    $cells += Build-Jobs -Variants $mainVariants -GenuineColdOnly $false
}
if ($Phase -eq "all" -or $Phase -eq "ablation") {
    $cells += Build-Jobs -Variants $ablationVariants -GenuineColdOnly $true `
                        -UnitCap $AblationUnits
}

# --- resume: filter out cells that already have a complete result ---------
$done = @()
$todo = @()
if (-not $NoResume) {
    foreach ($j in $cells) {
        $resultFile = Join-Path $resultsRoot "$($j.Dataset)\results\run_$($j.Tag).json"
        $complete = $false
        if (Test-Path $resultFile) {
            try {
                $rec = Get-Content $resultFile -Raw | ConvertFrom-Json
                # a run killed mid-write leaves unparseable or partial JSON
                $complete = ($null -ne $rec.metrics -and $null -ne $rec.metrics.full)
                # a result from the other validation protocol does not count as
                # done for this one - it is re-run and overwritten, so a grid
                # never silently mixes the two
                if ($complete -and $rec.val_mode -and $rec.val_mode -ne $ValMode) {
                    $complete = $false
                }
                # a 2-epoch wiring check is not a result either
                if ($complete -and $rec.dry_run -and -not $DryRun) {
                    $complete = $false
                }
            } catch { $complete = $false }
        }
        if ($complete) { $done += $j } else { $todo += $j }
    }
} else {
    $todo = $cells
}

Write-Host ""
Write-Host "Grid: $($cells.Count) cells total  (--val-mode $ValMode)" -ForegroundColor Cyan
Write-Host "  complete : $($done.Count)" -ForegroundColor Green
Write-Host "  to run   : $($todo.Count)" -ForegroundColor Yellow
foreach ($ds in ($seedDatasets + $foldDatasets)) {
    $d = @($done | Where-Object { $_.Dataset -eq $ds }).Count
    $t = @($cells | Where-Object { $_.Dataset -eq $ds }).Count
    Write-Host ("    {0,-12} {1,4} / {2,-4}" -f $ds, $d, $t)
}
Write-Host ""
foreach ($c in @("warm", "genuine", "mislabelled")) {
    $n = @($cells | Where-Object { $_.Coldness -eq $c }).Count
    if ($n -eq 0) { continue }
    $label = switch ($c) {
        "warm"        { "warm start" }
        "genuine"     { "cold start (genuine)" }
        "mislabelled" { "labelled cold, measured warm - DO NOT report as cold" }
    }
    $colour = if ($c -eq "mislabelled") { "Red" } else { "Gray" }
    Write-Host ("  {0,5} cells  {1}" -f $n, $label) -ForegroundColor $colour
}
Write-Host ""

if ($Status) { return }
if ($todo.Count -eq 0) {
    Write-Host "Nothing to do. Building tables..." -ForegroundColor Green
    & $python aggregate.py
    return
}

$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$i = 0
$running = @()
foreach ($j in $todo) {
    $i++
    $log = Join-Path $logDir "$($j.Dataset)_$($j.Tag).log"
    Write-Host "[$i/$($todo.Count)] $($j.Dataset) $($j.Tag)"
    $running += Start-Process -FilePath "cmd.exe" `
        -ArgumentList "/c", "$($j.Cmd) > `"$log`" 2>&1" `
        -NoNewWindow -PassThru

    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $Jobs) {
        Start-Sleep -Seconds 5
        $running = @($running | Where-Object { -not $_.HasExited })
    }
}

Write-Host "Waiting for the last runs..." -ForegroundColor Cyan
$running | ForEach-Object { $_.WaitForExit() }

# Report any cell that still has no result - these are real failures, and
# re-running the script will retry exactly those.
$failed = @()
foreach ($j in $todo) {
    $resultFile = Join-Path $resultsRoot "$($j.Dataset)\results\run_$($j.Tag).json"
    if (-not (Test-Path $resultFile)) { $failed += $j }
}
if ($failed.Count -gt 0) {
    Write-Host "`n$($failed.Count) cell(s) produced no result:" -ForegroundColor Red
    $failed | ForEach-Object { Write-Host "  $($_.Dataset) $($_.Tag)  (see logs\)" }
    Write-Host "Re-run this script to retry just those." -ForegroundColor Yellow
}

Write-Host "`nBuilding tables..." -ForegroundColor Green
& $python aggregate.py
& $python figures.py
