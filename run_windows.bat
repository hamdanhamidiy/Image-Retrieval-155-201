@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.13 -m venv .venv || goto :error
)
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :error
.venv\Scripts\python.exe -m streamlit run app.py
if errorlevel 1 goto :error
exit /b 0
:error
echo Gagal. Pastikan Python 3.13 terpasang dan internet tersedia untuk instalasi.
pause
exit /b 1
