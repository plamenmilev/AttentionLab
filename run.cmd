@echo off
REM Стартира уеб интерфейса.
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" call .venv\Scripts\activate.bat

streamlit run app\Home.py
