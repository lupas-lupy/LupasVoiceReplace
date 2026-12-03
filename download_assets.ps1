param(
    [string[]]$Backends = @(),
    [switch]$AllBackends,
    [switch]$SkipModels,
    [switch]$WithDemucs = $true,
    [switch]$OnlyFastModel
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendsDir = Join-Path $RootDir "backends"
$ModelsDir = Join-Path $RootDir "models"
$EngineDir = Join-Path $RootDir "engine"
$TempDir = Join-Path $RootDir ".tmp_downloads"

New-Item -ItemType Directory -Force -Path $BackendsDir, $ModelsDir, $TempDir | Out-Null

function Write-Step($msg) {
    Write-Host "`n==> $msg" -ForegroundColor Cyan
}

# 1. Determine which backends to install
if ($AllBackends) {
    $Backends = @("cpu", "directml", "nvidia")
} elseif ($Backends.Count -eq 0) {
    $hasNvidia = $null -ne (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue)
    if ($hasNvidia) {
        $Backends = @("cpu", "nvidia")
    } else {
        $Backends = @("cpu", "directml")
    }
}
Write-Host "Backends seleccionados: $($Backends -join ', ')" -ForegroundColor Green

# 2. Ensure Seed-VC repository is present
$SeedVcDir = Join-Path $EngineDir "seed_vc"
if (-not (Test-Path (Join-Path $SeedVcDir "inference.py"))) {
    Write-Step "Clonando repositorio Seed-VC en engine/seed_vc..."
    git clone --depth 1 https://github.com/Plachtaa/seed-vc.git $SeedVcDir
}

# 3. Download FFmpeg portable
$FfmpegExe = Join-Path $BackendsDir "ffmpeg\ffmpeg.exe"
if (-not (Test-Path $FfmpegExe)) {
    Write-Step "Descargando FFmpeg portable..."
    $FfmpegZip = Join-Path $TempDir "ffmpeg.zip"
    $FfmpegExtract = Join-Path $TempDir "ffmpeg_extract"
    Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $FfmpegZip -UseBasicParsing
    if (Test-Path $FfmpegExtract) { Remove-Item -Recurse -Force $FfmpegExtract }
    Expand-Archive -Path $FfmpegZip -DestinationPath $FfmpegExtract -Force
    $BinDir = Get-ChildItem -Path $FfmpegExtract -Recurse -Directory -Filter "bin" | Select-Object -First 1
    $TargetFfmpegDir = Join-Path $BackendsDir "ffmpeg"
    New-Item -ItemType Directory -Force -Path $TargetFfmpegDir | Out-Null
    Copy-Item (Join-Path $BinDir.FullName "ffmpeg.exe") $TargetFfmpegDir -Force
    if (Test-Path (Join-Path $BinDir.FullName "ffprobe.exe")) {
        Copy-Item (Join-Path $BinDir.FullName "ffprobe.exe") $TargetFfmpegDir -Force
    }
    Write-Host "FFmpeg instalado en $TargetFfmpegDir" -ForegroundColor Green
}

# 4. Download Python 3.10.11 embeddable + get-pip.py once
$PyZip = Join-Path $TempDir "python-3.10.11-embed-amd64.zip"
if (-not (Test-Path $PyZip)) {
    Write-Step "Descargando Python 3.10.11 embebido (Windows x64)..."
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip" -OutFile $PyZip -UseBasicParsing
}
$GetPip = Join-Path $TempDir "get-pip.py"
if (-not (Test-Path $GetPip)) {
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $GetPip -UseBasicParsing
}

$CommonPackages = @(
    "numpy==1.26.4",
    "scipy==1.13.1",
    "librosa==0.10.2",
    "soundfile==0.12.1",
    "munch==4.0.0",
    "einops==0.8.0",
    "pyyaml",
    "huggingface-hub>=0.28.1",
    "transformers==4.46.3",
    "descript-audio-codec==1.0.0",
    "hydra-core==1.3.2",
    "fastapi",
    "uvicorn",
    "pydantic",
    "demucs"
)

foreach ($b in $Backends) {
    $bLower = $b.ToLower()
    $TargetDir = Join-Path $BackendsDir $bLower
    $PyExe = Join-Path $TargetDir "python.exe"

    Write-Step "Configurando backend '$bLower' en $TargetDir..."
    if (-not (Test-Path $PyExe)) {
        New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
        Expand-Archive -Path $PyZip -DestinationPath $TargetDir -Force

        # Enable site-packages and add engine paths in python310._pth
        $PthFile = Join-Path $TargetDir "python310._pth"
        $pthLines = Get-Content $PthFile
        $newLines = @()
        foreach ($line in $pthLines) {
            if ($line -match "^#\s*import site") {
                $newLines += "import site"
            } else {
                $newLines += $line
            }
        }
        $newLines += "../../engine"
        $newLines += "../../engine/seed_vc"
        Set-Content -Path $PthFile -Value $newLines -Encoding ASCII

        & $PyExe $GetPip --no-warn-script-location
        if ($LASTEXITCODE -ne 0) { throw "Error instalando pip en $bLower" }
    }

    # Install PyTorch variant
    if ($bLower -eq "cpu") {
        & $PyExe -m pip install --no-warn-script-location torch==2.4.1 torchaudio==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
    } elseif ($bLower -eq "nvidia") {
        & $PyExe -m pip install --no-warn-script-location torch==2.4.1 torchaudio==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
    } elseif ($bLower -eq "directml") {
        & $PyExe -m pip install --no-warn-script-location torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cpu
        & $PyExe -m pip install --no-warn-script-location torch-directml==0.2.5.dev240914 --no-deps
    } else {
        throw "Backend no soportado: $bLower"
    }
    if ($LASTEXITCODE -ne 0) { throw "Error instalando PyTorch para $bLower" }

    # Install common Seed-VC & server dependencies (pin torch/torchaudio/torchvision so demucs doesn't upgrade them)
    & $PyExe -m pip install --no-warn-script-location @CommonPackages "torch==2.4.1" "torchaudio==2.4.1" "torchvision==0.19.1"
    if ($LASTEXITCODE -ne 0) { throw "Error instalando dependencias Python para $bLower" }
}

# 5. Download AI models offline into models/
if (-not $SkipModels) {
    $ModelRunnerPy = Join-Path $BackendsDir "$($Backends[0].ToLower())\python.exe"
    Write-Step "Descargando modelos de IA Seed-VC en $ModelsDir..."
    $dlArgs = @((Join-Path $EngineDir "download_models.py"))
    if ($WithDemucs) { $dlArgs += "--with-demucs" }
    if ($OnlyFastModel) { $dlArgs += "--only-fast" }
    & $ModelRunnerPy @dlArgs
    if ($LASTEXITCODE -ne 0) { throw "Error descargando los modelos de IA" }
}

# Cleanup temp zip downloads
if (Test-Path $TempDir) {
    Remove-Item -Recurse -Force $TempDir
}

Write-Host "`n=======================================================" -ForegroundColor Green
Write-Host " Descarga completada. Todo listo para trabajar offline!" -ForegroundColor Green
Write-Host "=======================================================" -ForegroundColor Green
