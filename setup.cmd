@echo off
REM Еднократна настройка: виртуална среда + зависимости.
REM Ембедингите (PyTorch, ~2 GB) се инсталират отделно:
REM     .venv\Scripts\activate ^&^& pip install -r requirements-embeddings.txt
setlocal
cd /d "%~dp0"

if not exist ".venv" (
    echo Създаване на виртуална среда...
    python -m venv .venv || goto :error
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :error
python -m pip install -r requirements.txt || goto :error

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Създаден е .env — попълни ANTHROPIC_API_KEY, ако ще ползваш анотация.
)

echo.
echo Готово. Пусни run.cmd, за да стартираш приложението.
echo За E6 и E8 (ембединги) добави: pip install -r requirements-embeddings.txt
goto :eof

:error
echo.
echo Настройката се провали. Провери съобщението по-горе.
exit /b 1
