@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0backend"

where python >nul 2>nul
if errorlevel 1 (
  echo [错误] 未找到 python，请先安装 Python 3.10+ 并加入 PATH。
  pause & exit /b 1
)

if not exist .env (
  copy .env.example .env >nul
  echo [提示] 已生成 backend\.env，请填入 LLM_API_KEY 后重新运行本脚本。
  notepad .env
)

echo [1/2] 安装依赖...
python -m pip install -q -r requirements.txt || (echo [错误] 依赖安装失败 & pause & exit /b 1)

echo [2/2] 启动服务：http://localhost:8000
python -m uvicorn main:app --host 0.0.0.0 --port 8000
pause
