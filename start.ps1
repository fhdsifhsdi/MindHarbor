# 心屿 MindHarbor — Windows 一键启动脚本（后端 FastAPI + 前端 Vite）
#
# 用法：
#   .\start.ps1
#   .\start.ps1 -Python "C:\path\to\python.exe"
#   .\start.ps1 -CheckOnly
#   $env:MINDHARBOR_PYTHON = "C:\path\to\python.exe"; .\start.ps1
# 若 PowerShell 执行策略拦截：
#   powershell -ExecutionPolicy Bypass -File .\start.ps1
param(
    [string]$Python = $env:MINDHARBOR_PYTHON,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

function Get-PythonCandidates {
    param([string]$Requested)
    $list = New-Object System.Collections.Generic.List[string]
    if ($Requested) { $list.Add($Requested) }
    if ($env:CONDA_PREFIX) {
        $condaPy = Join-Path $env:CONDA_PREFIX "python.exe"
        if (Test-Path $condaPy) { $list.Add($condaPy) }
    }
    $venvPy = Join-Path $Root ".venv\Scripts\python.exe"
    if (Test-Path $venvPy) { $list.Add($venvPy) }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { $list.Add($cmd.Source) }
    $cmd3 = Get-Command python3 -ErrorAction SilentlyContinue
    if ($cmd3 -and $cmd3.Source) { $list.Add($cmd3.Source) }
    return $list
}

function Test-PythonDeps {
    param([string]$Exe)
    $prev = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $Exe -c "import fastapi, uvicorn, langgraph" *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prev
    }
}

$explicit = [bool]$Python
$resolved = $null
$depsOk = $false
foreach ($candidate in (Get-PythonCandidates $Python)) {
    if (-not $candidate -or -not (Test-Path $candidate)) { continue }
    if (Test-PythonDeps $candidate) {
        $resolved = $candidate
        $depsOk = $true
        break
    }
    if ($explicit -and ($candidate -eq $Python)) {
        $resolved = $candidate
        $depsOk = $false
    }
}

if (-not $resolved) {
    Write-Host "未找到可用的 Python 解释器。" -ForegroundColor Red
    Write-Host "请先安装 requirements.txt 中的依赖（推荐 Python 3.11+），然后任选其一：" -ForegroundColor Yellow
    Write-Host "  1) 激活虚拟环境 / Conda 环境后再运行 .\start.ps1" -ForegroundColor Yellow
    Write-Host "  2) .\start.ps1 -Python 'C:\path\to\python.exe'" -ForegroundColor Yellow
    Write-Host "  3) 设置环境变量 MINDHARBOR_PYTHON='C:\path\to\python.exe' 后运行 .\start.ps1" -ForegroundColor Yellow
    exit 1
}

if (-not $depsOk) {
    Write-Host "Python: $resolved" -ForegroundColor Yellow
    Write-Host "该解释器缺少后端依赖（fastapi / uvicorn / langgraph）。" -ForegroundColor Red
    Write-Host "请先执行: & '$resolved' -m pip install -r requirements.txt" -ForegroundColor Yellow
    exit 1
}

if ($CheckOnly) {
    Write-Host "Python: $resolved"
    Write-Host "后端依赖检查: OK"
    if (Test-Path (Join-Path $Root "frontend\node_modules")) {
        Write-Host "前端依赖: node_modules 已存在"
    } else {
        Write-Host "前端依赖: 未安装，请执行 cd frontend; npm.cmd install" -ForegroundColor Yellow
    }
    exit 0
}

Write-Host "=== 启动 心屿 MindHarbor ===" -ForegroundColor Green
Write-Host "Python: $resolved"

if (-not (Test-Path (Join-Path $Root "frontend\node_modules"))) {
    Write-Host "未检测到 frontend\node_modules，请先执行: cd frontend; npm.cmd install" -ForegroundColor Yellow
}
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
    Write-Host "未找到 npm.cmd，请先安装 Node.js 并确保其已加入 PATH。" -ForegroundColor Yellow
}

# 启动后端
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; & '$resolved' -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

Start-Sleep -Seconds 2

# 启动前端（使用 npm.cmd 绕过 PowerShell 对 npm.ps1 的执行策略限制）
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\frontend'; npm.cmd run dev"

Write-Host "后端地址: http://127.0.0.1:8000 (API 文档: http://127.0.0.1:8000/docs)" -ForegroundColor Cyan
Write-Host "前端地址: http://127.0.0.1:5173" -ForegroundColor Cyan
