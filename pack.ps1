# Build dist\business-card-<date>.zip for another computer.
# Usage:  powershell -ExecutionPolicy Bypass -File pack.ps1
#           -> Windows one-click package: Python and all packages inside; unzip, double-click start.bat.
#         powershell -ExecutionPolicy Bypass -File pack.ps1 -SourceOnly
#           -> small source package (NAS / Docker, or a PC that installs Python itself).
param([switch]$SourceOnly)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = $PSScriptRoot
$dist = Join-Path $root 'dist'
$stage = Join-Path $dist 'stage'
$suffix = if ($SourceOnly) { 'source' } else { 'windows' }
$zip = Join-Path $dist ('business-card-{0}-{1}.zip' -f $suffix, (Get-Date -Format 'yyyyMMdd'))
$pyVersion = '3.11.9'   # last 3.11 release with Windows binaries

# Allow-list: anything not listed here (data, .venv, training, tests, ...) is never packed.
$items = @('app', 'start.bat', 'requirements.txt', 'constraints.txt', 'settings.example.json', 'README.md')
if ($SourceOnly) { $items += 'start.sh', 'Dockerfile', 'docker-compose.yml', '.dockerignore' }

if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
if (Test-Path $zip) { Remove-Item $zip -Force }
New-Item -ItemType Directory -Force $stage | Out-Null

foreach ($item in $items) {
    Copy-Item -LiteralPath (Join-Path $root $item) -Destination $stage -Recurse
}

if (-not $SourceOnly) {
    # 1. official embeddable Python (downloaded once, kept in dist\cache)
    $cache = Join-Path $dist 'cache'
    New-Item -ItemType Directory -Force $cache | Out-Null
    $embed = Join-Path $cache "python-$pyVersion-embed-amd64.zip"
    if (-not (Test-Path $embed)) {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing "https://www.python.org/ftp/python/$pyVersion/python-$pyVersion-embed-amd64.zip" -OutFile "$embed.part"
        Move-Item "$embed.part" $embed
    }
    $py = Join-Path $stage 'python'
    Expand-Archive $embed $py
    # search path of the bundled Python: its packages, and the program folder (for "-m app")
    Set-Content -Encoding Ascii (Join-Path $py 'python311._pth') 'python311.zip', '.', 'Lib\site-packages', '..'    # no "import site": never pick up packages installed on the PC

    # 2. packages, installed by this computer's Python 3.11 into the bundled folder
    $builder = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path $builder)) { throw 'Run start.bat once first (.venv is needed to build the package).' }
    & $builder -m pip install --disable-pip-version-check --only-binary=:all: `
        --target (Join-Path $py 'Lib\site-packages') `
        -r (Join-Path $root 'requirements.txt') -c (Join-Path $root 'constraints.txt')
    if ($LASTEXITCODE -ne 0) { throw "pip failed ($LASTEXITCODE)" }

    # 3. Visual C++ runtime next to python.exe: a clean Windows may not have it (onnxruntime needs it)
    foreach ($dll in 'msvcp140.dll', 'msvcp140_1.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
        $dest = Join-Path $py $dll
        if (-not (Test-Path $dest)) { Copy-Item "$env:SystemRoot\System32\$dll" $dest }
    }
}

Get-ChildItem $stage -Recurse -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force

# tar.exe (built into Windows 10+) writes "/" paths, so the zip also unpacks correctly on a NAS.
$top = (Get-ChildItem $stage -Force).Name
& "$env:SystemRoot\System32\tar.exe" -a -c -f $zip -C $stage $top
if ($LASTEXITCODE -ne 0) { throw "tar failed ($LASTEXITCODE)" }
Remove-Item $stage -Recurse -Force

'{0}  ({1:N1} MB)' -f $zip, ((Get-Item $zip).Length / 1MB)
