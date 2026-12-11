<#
.SYNOPSIS
  Builds lookman-ai-v1 into a COLORON VMS "AI Descriptions" model pack (same layout as the VMS's
  frontend\scripts\package-summary-pack.ps1, with the lookman-ai-v1 model in place of stock Qwen3-VL-2B).

.DESCRIPTION
  1. Merges the LoRA adapter into Qwen/Qwen3-VL-2B-Instruct           (merge_lora.py)
  2. Converts to GGUF f16 with llama.cpp at the VMS runtime commit      (convert_hf_to_gguf.py, b12977 / 1579b025)
  3. Quantises to Q4_K_M                                                (llama-quantize)
  4. Stages models\ runtime\ licenses\ + summary-pack.json, verifying every runtime/mmproj file against the
     SHA-256 list recorded when the stock pack was downloaded.

  The stage folder is NOT trusted by the VMS until either its summary-pack.json hash is pinned in
  VlmSummaryService.TrustedPackManifests or it is wrapped in a signed .vmsaddon (ai.summary) by the vendor tool.
  This script signs nothing and changes nothing in the VMS repository.
#>
param(
    [string]$Work     = "D:\ai-models\lookman-ai-v1",
    [string]$StockDir = "D:\ai-models\qwen3vl",
    [string]$LlamaSrc = "D:\ai-src\llama.cpp",
    [switch]$SkipBuild
)
$ErrorActionPreference = "Stop"
$here   = $PSScriptRoot
$python = Join-Path $here "..\.venv\Scripts\python.exe"
$merged = Join-Path $Work "merged-hf"
$f16    = Join-Path $Work "lookman-ai-v1-f16.gguf"
$q4Name = "LookmanAI-v1-Qwen3VL-2B-Q4_K_M.gguf"
$q4     = Join-Path $Work $q4Name
$mmproj = "models\mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"

function Invoke-Checked([string]$exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "$exe failed with exit code $LASTEXITCODE" }
}

if (-not $SkipBuild) {
    $env:HF_HUB_OFFLINE = "1"
    Invoke-Checked $python @((Join-Path $here "merge_lora.py"), "--out", $merged)
    Invoke-Checked $python @((Join-Path $LlamaSrc "convert_hf_to_gguf.py"), $merged, "--outtype", "f16", "--outfile", $f16)
    Invoke-Checked (Join-Path $StockDir "llama-cpu\llama-quantize.exe") @($f16, $q4, "Q4_K_M")
}

$sums = @{}
foreach ($line in Get-Content (Join-Path $StockDir "SHA256SUMS.txt")) {
    if ($line -match '^([0-9a-f]{64}) \*(.+)$') { $sums[$Matches[2].Replace('/', '\')] = $Matches[1] }
}

$stage = Join-Path $Work "pack\AiSummaryPack"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path (Join-Path $stage "runtime"), (Join-Path $stage "models"), (Join-Path $stage "licenses") | Out-Null

$files = [ordered]@{}
function Add-PackFile([string]$src, [string]$rel, [string]$expected) {
    $hash = (Get-FileHash $src -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($expected -and $hash -ne $expected) { throw "SHA-256 mismatch for $src" }
    Copy-Item $src (Join-Path $stage $rel) -Force
    $files[$rel.Replace('\', '/')] = $hash
}

foreach ($f in Get-ChildItem (Join-Path $StockDir "runtime-min\vulkan") -File) {
    $key = "runtime-min\vulkan\" + $f.Name
    if (-not $sums.ContainsKey($key)) { throw "Runtime file not in SHA256SUMS.txt: $($f.Name)" }
    Add-PackFile $f.FullName ("runtime\" + $f.Name) $sums[$key]
}
Add-PackFile $q4 ("models\" + $q4Name) $null
Add-PackFile (Join-Path $StockDir $mmproj) $mmproj $sums[$mmproj]
foreach ($l in Get-ChildItem (Join-Path $StockDir "licenses") -File) { Add-PackFile $l.FullName ("licenses\" + $l.Name) $null }
$card = Join-Path $here "MODEL_CARD.md"
if (Test-Path $card) { Add-PackFile $card "licenses\LookmanAI-v1_MODEL_CARD.md" $null }

$adapterSha = (Get-FileHash (Join-Path $here "..\trained_models\lookman-ai-v1\adapter_model.safetensors") -Algorithm SHA256).Hash.ToLowerInvariant()
$manifest = [ordered]@{
    schema  = 1
    name    = "COLORON VMS AI Summary pack (Lookman AI v1)"
    model   = "models/$q4Name"
    mmproj  = $mmproj.Replace('\', '/')
    server  = "runtime/llama-server.exe"
    sources = [ordered]@{
        model   = "Qwen/Qwen3-VL-2B-Instruct (Apache-2.0) + LoRA lookman-ai-v1 (adapter sha256 $adapterSha), merged, llama.cpp 1579b025 convert, Q4_K_M"
        mmproj  = "huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF (revision 52d6c8ff), Apache-2.0 (vision tower unchanged by the LoRA)"
        runtime = "github.com/ggml-org/llama.cpp build b12977 (commit 1579b0254), win-vulkan-x64, MIT"
    }
    files   = $files
}
# UTF-8 without BOM: VMS 1.7.3 parses the raw bytes and rejects a BOM (Windows PowerShell 5.1 "-Encoding utf8" writes one).
[IO.File]::WriteAllText((Join-Path $stage "summary-pack.json"), ($manifest | ConvertTo-Json -Depth 5), (New-Object System.Text.UTF8Encoding $false))

$mh = (Get-FileHash (Join-Path $stage "summary-pack.json") -Algorithm SHA256).Hash.ToLowerInvariant()
$size = (Get-ChildItem $stage -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("Staged {0} files, {1:N0} MB -> {2}" -f $files.Count, ($size / 1MB), $stage)
Write-Host "summary-pack.json SHA-256: $mh"
Write-Host "Not trusted by the VMS until pinned or wrapped in a signed ai.summary .vmsaddon."
