@echo off
REM 原神角色识别 - 一键训练脚本
REM 使用方法: 双击运行此文件

setlocal enabledelayedexpansion

set CONDA=C:/Users/16947/anaconda3/Scripts/conda.exe
set ENV=c:\Users\16947\Downloads\project_characterRecognition\.conda

cd /d c:\Users\16947\Downloads\project_characterRecognition

echo.
echo ======================================================================
echo 原神角色识别 - 完整训练流程
echo ======================================================================

echo.
echo [第1步] 下载原神角色头像...
echo 预计耗时: 10-30 分钟
echo.
call %CONDA% run -p %ENV% python bug.py
if errorlevel 1 (
    echo 错误: 下载失败！
    pause
    exit /b 1
)

echo.
echo [第2步] 分割数据集...
echo 预计耗时: ^<1 分钟
echo.
call %CONDA% run -p %ENV% python split_genshin_data.py
if errorlevel 1 (
    echo 错误: 分割失败！
    pause
    exit /b 1
)

echo.
echo [第3步] 训练模型...
echo 预计耗时: 30-60 分钟
echo.
call %CONDA% run -p %ENV% python train.py
if errorlevel 1 (
    echo 错误: 训练失败！
    pause
    exit /b 1
)

echo.
echo [第4步] 测试识别效果...
echo 按 'q' 退出
echo.
call %CONDA% run -p %ENV% python recognizer.py

echo.
echo ======================================================================
echo 完成！
echo ======================================================================
pause
