# 原神角色识别 - 一键训练脚本
# 使用方法: PowerShell 中运行 .\train_genshin.ps1

$CONDA = "C:/Users/16947/anaconda3/Scripts/conda.exe"
$ENV = "c:\Users\16947\Downloads\project_characterRecognition\.conda"
$PROJECT = "c:\Users\16947\Downloads\project_characterRecognition"

cd $PROJECT

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "原神角色识别 - 完整训练流程" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

Write-Host "`n[第1步] 下载原神角色头像..." -ForegroundColor Green
Write-Host "预计耗时: 10-30 分钟`n" -ForegroundColor Yellow
& $CONDA run -p $ENV python bug.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "错误: 下载失败！" -ForegroundColor Red
    exit 1
}

Write-Host "`n[第2步] 分割数据集..." -ForegroundColor Green
Write-Host "预计耗时: <1 分钟`n" -ForegroundColor Yellow
& $CONDA run -p $ENV python split_genshin_data.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "错误: 分割失败！" -ForegroundColor Red
    exit 1
}

Write-Host "`n[第3步] 训练模型..." -ForegroundColor Green
Write-Host "预计耗时: 30-60 分钟`n" -ForegroundColor Yellow
& $CONDA run -p $ENV python train.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "错误: 训练失败！" -ForegroundColor Red
    exit 1
}

Write-Host "`n[第4步] 测试识别效果..." -ForegroundColor Green
Write-Host "按 'q' 退出`n" -ForegroundColor Yellow
& $CONDA run -p $ENV python recognizer.py

Write-Host "`n======================================================================" -ForegroundColor Cyan
Write-Host "✓ 完成！" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
