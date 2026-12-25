# Queens Kiss on the real NexArm: start the RL policy server (if needed), then the client.
#
# Ported from marius788/BlackForestLabFluxAction3 (nexarm-f3a/tools/run_queens_kiss.ps1, with the
# confirmation of 8-inference-execute.cmd). Run by humans at the arm only, from any folder:
#
#   powershell -ExecutionPolicy Bypass -File deploy\lab\run_queens_kiss.ps1              # dry-run
#   powershell -ExecutionPolicy Bypass -File deploy\lab\run_queens_kiss.ps1 -Execute     # arm moves
#
# Default is a dry-run: plans are requested, checked and recorded, nothing is sent to the arm, and
# --home only prints how far the arm is from the training start pose. -Execute asks for "JA" first.
# Weights come from $env:NEXARM_POLICY_DIR (default: policies\ in the repository root).
# Every run is recorded to outputs\runs\qk3_park_NN (see: uv run nexarm-review-run outputs\runs\...).

param(
    [string]$PolicyDir = $(if ($env:NEXARM_POLICY_DIR) { $env:NEXARM_POLICY_DIR } else { "policies" }),
    [string]$QkPolicy = "",
    [string]$QkModel2 = "",
    [string]$QkVisionWeights = "",
    [string]$QkCalibration = "packages\nexarm-vision\src\nexarm_vision\configs\scene_20261223_1848_empty.json",
    [string]$QkPark = "start",
    [string]$QkPushSteps = "62,70",
    [string]$QkPlaceShift = "17,22",
    [string]$ServerUrl = "http://127.0.0.1:8000",
    [string]$Config = "configs\inference.yaml",
    [string]$FollowerPort = $env:NEXARM_FOLLOWER_PORT,
    [string]$Task = "Queens Kiss",
    [string]$JointLimits = "packages\nexarm-rl\src\nexarm_rl\qk\assets\joint_limits_qk.json",
    [int]$Duration = 150,
    [int]$Timeout = 20,
    [string]$SceneSize = "640x480",
    [int]$History = 2,
    [int]$ArmJump = 25,
    [int]$GripperJump = 100,
    [int]$ChunkGripperSpan = 100,
    [string]$RangeMargin = "5.05",
    [string]$RunPrefix = "qk3_park_",
    [string]$RunName = "",
    [int]$ReadyTimeoutSec = 120,
    [switch]$ServerOnly,
    [switch]$ClientOnly,
    [switch]$Execute,
    [switch]$Live,
    [switch]$Once
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RootDir
if ($QkPolicy -eq "") { $QkPolicy = Join-Path $PolicyDir "queens_kiss_v2\qk_residual\seed4\policy.pt" }
if ($QkModel2 -eq "") { $QkModel2 = Join-Path $PolicyDir "queens_kiss_v2\qk_p2_residual\seed0\policy.pt" }
if ($QkVisionWeights -eq "") { $QkVisionWeights = Join-Path $PolicyDir "queens_kiss_v2\vision\julius_b_e003.pt" }

function Get-ServerHealth {
    param([string]$Url)
    try {
        return Invoke-RestMethod -Uri "$Url/health" -TimeoutSec 2 -ErrorAction Stop
    } catch {
        return $null
    }
}

function Get-NextRunDir {
    param(
        [string]$BaseRunsDir,
        [string]$Prefix
    )
    $maxNum = 0
    if (Test-Path $BaseRunsDir) {
        $pattern = "^" + [regex]::Escape($Prefix) + "(\d+)$"
        Get-ChildItem -Path $BaseRunsDir -Directory -ErrorAction SilentlyContinue | ForEach-Object {
            if ($_.Name -match $pattern) {
                $n = [int]$Matches[1]
                if ($n -gt $maxNum) {
                    $maxNum = $n
                }
            }
        }
    }
    $nextNum = $maxNum + 1
    $name = "{0}{1:D2}" -f $Prefix, $nextNum
    return "outputs\runs\$name"
}

function Quote-PsSingle {
    param([string]$Value)
    return "'" + ($Value -replace "'", "''") + "'"
}

# 1. Server pruefen oder in eigenem Fenster starten
$health = Get-ServerHealth -Url $ServerUrl
if ($null -ne $health -and $health.status -eq "ready") {
    Write-Host "Server laeuft bereits auf $ServerUrl (status: ready)." -ForegroundColor Green
    if ($health.model) {
        Write-Host "  Modell: $($health.model)"
    }
} else {
    if ($ClientOnly) {
        Write-Host "Fehler: Kein laufender Server unter $ServerUrl erreichbar (-ClientOnly aktiv)." -ForegroundColor Red
        exit 1
    }

    foreach ($reqFile in @($QkPolicy, $QkModel2, $QkVisionWeights, $QkCalibration)) {
        if (-not (Test-Path $reqFile)) {
            Write-Host "Fehler: Datei nicht gefunden: $reqFile (NEXARM_POLICY_DIR=$PolicyDir)" -ForegroundColor Red
            exit 1
        }
    }

    $serverPort = ([System.Uri]$ServerUrl).Port
    Write-Host "Starte Queens-Kiss-Server in neuem Fenster (bitte offen lassen)..." -ForegroundColor Cyan
    $serverCommand = @(
        "`$Host.UI.RawUI.WindowTitle = 'NexArm - Queens Kiss Server (nicht schliessen)'"
        "Set-Location " + (Quote-PsSingle $RootDir)
        "uv run nexarm-rl-serve " +
            "--qk-policy " + (Quote-PsSingle $QkPolicy) + " " +
            "--qk-model2 " + (Quote-PsSingle $QkModel2) + " " +
            "--qk-vision-weights " + (Quote-PsSingle $QkVisionWeights) + " " +
            "--qk-calibration " + (Quote-PsSingle $QkCalibration) + " " +
            "--qk-park " + (Quote-PsSingle $QkPark) + " " +
            "--qk-push-steps " + (Quote-PsSingle $QkPushSteps) + " " +
            "--qk-place-shift " + (Quote-PsSingle $QkPlaceShift) + " " +
            "--port $serverPort"
    ) -join "; "

    Start-Process -FilePath "powershell.exe" -WorkingDirectory $RootDir -ArgumentList @(
        "-NoProfile",
        "-NoExit",
        "-Command",
        $serverCommand
    ) | Out-Null

    Write-Host "Warte auf Server-Status 'ready' ($ServerUrl/health)..."
    $deadline = (Get-Date).AddSeconds($ReadyTimeoutSec)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 1
        $health = Get-ServerHealth -Url $ServerUrl
        if ($null -ne $health) {
            if ($health.status -eq "ready") {
                $ready = $true
                break
            }
            if ($health.status -eq "error") {
                Write-Host "Server meldet Fehler: $($health.error)" -ForegroundColor Red
                exit 1
            }
        }
    }

    if (-not $ready) {
        Write-Host "Timeout: Server wurde innerhalb von $ReadyTimeoutSec s nicht 'ready'." -ForegroundColor Red
        exit 1
    }

    Write-Host "Server ist ready!" -ForegroundColor Green
    if ($health.model) {
        Write-Host "  Modell: $($health.model)"
    }
}

if ($health.qk_live) {
    $liveUrl = $ServerUrl.TrimEnd('/') + $health.qk_live
    Write-Host "Live-Ansicht: $liveUrl" -ForegroundColor Cyan
    if ($Live) {
        try {
            Start-Process $liveUrl
        } catch {
            Write-Warning "Browser konnte nicht geoeffnet werden. Link manuell aufrufen: $liveUrl"
        }
    }
} elseif ($Live) {
    Write-Warning "Der laufende Server meldet keine Queens-Kiss-Live-Ansicht. Bei einem alten Server das Serverfenster schliessen und neu starten."
}

if ($ServerOnly) {
    exit 0
}

# 2. Sicherheitsabfrage vor JEDEM Lauf mit Bewegung (wie 8-inference-execute.cmd, das SRC pro Lauf aufrief)
function Confirm-Execute {
    Write-Host "====================================================================" -ForegroundColor Red
    Write-Host "ACHTUNG: Dieser Lauf SENDET BEFEHLE an den NexArm ($Config $FollowerPort)!"
    Write-Host "Bitte vorher pruefen:"
    Write-Host "  1. Arbeitsbereich frei und eine Person am Netzschalter?"
    Write-Host "  2. Koordinatenlimits in der Hiwonder-Software gesetzt?"
    Write-Host "  3. Ein Dry-Run (ohne -Execute) ohne Auffaelligkeiten gelaufen?"
    Write-Host "Der Arm faehrt zuerst langsam (15 Grad/s) in die Trainings-Startpose (--home)."
    Write-Host "====================================================================" -ForegroundColor Red
    $confirm = Read-Host "Wirklich mit Bewegung starten? (tippe JA)"
    if ($confirm -cne "JA") {
        Write-Host "Abgebrochen. Es wurden keine Befehle gesendet."
        exit 0
    }
}

# 3. Client-Lauf (oder mehrere Laeufe hintereinander mit automatischem Hochzaehlen)
$runsBase = Join-Path $RootDir "outputs\runs"
$explicitRunUsed = $false

while ($true) {
    if ($RunName -ne "" -and -not $explicitRunUsed) {
        $recordDir = if ($RunName -match "[\\/]") { $RunName } else { "outputs\runs\$RunName" }
        $explicitRunUsed = $true
    } else {
        $recordDir = Get-NextRunDir -BaseRunsDir $runsBase -Prefix $RunPrefix
    }

    Write-Host ""
    Write-Host "====================================================================" -ForegroundColor Yellow
    Write-Host "Modus:            $(if ($Execute) { 'EXECUTE (Arm bewegt sich!)' } else { 'DRY-RUN (keine Bewegung)' })"
    Write-Host "Record-Dir:       $recordDir"
    Write-Host "====================================================================" -ForegroundColor Yellow
    Write-Host ""

    $clientArgs = @(
        "run", "nexarm-client",
        "--config", $Config,
        "--url", $ServerUrl,
        "--task", $Task,
        "--joint-limits", $JointLimits,
        "--duration", $Duration,
        "--timeout", $Timeout,
        "--scene-size", $SceneSize,
        "--history", $History,
        "--arm-jump", $ArmJump,
        "--gripper-jump", $GripperJump,
        "--chunk-gripper-span", $ChunkGripperSpan,
        "--range-margin", $RangeMargin,
        "--record-dir", $recordDir,
        "--home"
    )
    if ($FollowerPort) {
        $clientArgs += @("--port", $FollowerPort)
    }
    if ($Execute) {
        Confirm-Execute
        $clientArgs += "--execute"
    }
    & uv @clientArgs

    $exitCode = $LASTEXITCODE
    if ($Once) {
        exit $exitCode
    }

    Write-Host ""
    $again = Read-Host "Noch einen Lauf mit naechster Nummer starten? (Server bleibt offen) [j/N]"
    if ($again -notmatch "^[jJyY]") {
        exit $exitCode
    }
}
