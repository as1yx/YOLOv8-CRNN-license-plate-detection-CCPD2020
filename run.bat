@echo off
chcp 65001 >nul
echo ========================================
echo   YOLOv3 车牌检测项目 - 快速启动脚本
echo ========================================
echo.

cd /d "%~dp0"

:menu
echo 请选择操作:
echo.
echo [1] 安装依赖
echo [2] 转换数据集 (CCPD -> YOLO)
echo [3] 开始训练
echo [4] 运行预测
echo [5] 查看帮助
echo [6] 退出
echo.
echo ========================================
set /p choice=请输入选项 (1-6): 

if "%choice%"=="1" goto install
if "%choice%"=="2" goto convert
if "%choice%"=="3" goto train
if "%choice%"=="4" goto predict
if "%choice%"=="5" goto help
if "%choice%"=="6" goto end

echo 无效选项，请重新选择
goto menu

:install
echo.
echo 正在安装依赖...
pip install -r requirements.txt
echo.
echo 安装完成!
goto menu

:convert
echo.
echo 正在转换数据集...
python convert_dataset.py
echo.
echo 转换完成! 数据已保存到 dataset/ 目录
goto menu

:train
echo.
echo 正在启动训练...
python train.py
echo.
echo 训练完成! 模型保存在 yolov3_plate/weights/ 目录
goto menu

:predict
echo.
echo 正在启动预测程序...
python predict.py
echo.
goto menu

:help
echo.
echo ========================================
echo              使用说明
echo ========================================
echo.
echo 1. 数据准备:
echo    - 确保 CCPD2020 数据集在 ccpd_green/ 目录下
echo    - 包含 train/, val/, test/ 三个子目录
echo.
echo 2. 训练模型:
echo    - 运行 convert_dataset.py 转换数据格式
echo    - 运行 train.py 进行模型训练
echo.
echo 3. 使用模型:
echo    - 运行 predict.py 进行图片/视频检测
echo.
echo 4. 注意事项:
echo    - 建议使用 GPU 加速训练
echo    - 可根据显存调整 batch 大小
echo.
echo ========================================
pause
goto menu

:end
echo.
echo 再见!
exit /b 0