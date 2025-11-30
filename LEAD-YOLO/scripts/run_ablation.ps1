<#
PowerShell 脚本：按序运行 4 个消融实验（参考用户示例），并把每个实验的 stdout/stderr 重定向到 `runs/ablation/<name>.log`。
在运行前请保证：
- 已在虚拟环境中安装好 ultralytics 或 yolov5（否则 train.py 会进入回退模式）
- data YAML 已经准备好（例如 data/SSDD.yaml）

用法：在项目根运行：
powershell -ExecutionPolicy Bypass -File .\scripts\run_ablation.ps1 -DataYaml .\data\SSDD.yaml -Img 640 -Epochs 300 -Weights yolov5s.pt
#>
param(
    [string]$DataYaml = '.\data\SSDD.yaml',
    [int]$Img = 640,
    [int]$Epochs = 300,
    [string]$Weights = 'yolov5s.pt',
    [string]$OutDir = '.\runs\ablation'
)

if (-not (Test-Path $DataYaml)) {
    Write-Host "Data yaml not found: $DataYaml" -ForegroundColor Red
    exit 1
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$exps = @(
    @{name='exp1_baseline'; cfg='models/yolov5s.yaml'},
    @{name='exp2_fasternet'; cfg='models/yolov5s-FasterNet.yaml'},
    @{name='exp3_fasternet_rfcbam'; cfg='models/yolov5s-FasterNet+RFCBAMConv.yaml'},
    @{name='exp4_lead_yolo'; cfg='models/LEAD-YOLO.yaml'}
)

foreach ($e in $exps) {
    $name = $e.name
    $cfg = $e.cfg
    $log = Join-Path $OutDir ($name + '.log')
    $cmd = "python train.py --data $DataYaml --cfg $cfg --weights $Weights --img $Img --epochs $Epochs --name $name"
    Write-Host "Running: $cmd" -ForegroundColor Cyan
    # Start-Process could be used to run in background. Here run synchronously and capture output
    & cmd /c $cmd *> $log 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Completed $name, log -> $log" -ForegroundColor Green
    } else {
        Write-Host "Experiment $name failed (exit $LASTEXITCODE). See $log" -ForegroundColor Red
    }
}

Write-Host "All experiments attempted. Use scripts\collect_ablation.py to summarize results." -ForegroundColor Cyan
