# Project-superconductor

Это версия FastAPI-приложения для поиска параметров ВТСП по изображению фазовой диаграммы
В качестве модели используется предобученная двухэтапная архитекрута U-Net

## Запуск приложения
## 1. Создание окружения в PowerShell

Из корня проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-min.txt
```


Если PowerShell запрещает активацию окружения:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## 2. Запуск сайта

Перейдите в папку `app`:

```powershell
cd app
uvicorn main:app --host 127.0.0.1 --port 8080
```

Открыть в браузере:

```text
http://127.0.0.1:8080
```

На странице можно выбрать любую картинку из:

```text
tests/tests_files/
```

## 3. Проверка через консоль

Сервер должен быть запущен. Во втором терминале:

```powershell
cd app
python console_predictor.py
```

Или с конкретной картинкой:

```powershell
python console_predictor.py ..\tests\tests_files\L32_D0.0821_V0.3536_tb0.7561_tp0.5453_tn0.0000_tpn0.0000_J0.2500_results.jpg
```
