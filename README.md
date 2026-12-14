# HFGR-app Backend

Backend local de inspección de cerámica. Esta instantánea conserva la estructura `backend/` para que las importaciones, scripts y comandos coincidan con el proyecto integrado.

## Stack

Python, FastAPI, Uvicorn, Pydantic, SQLAlchemy, SQLite y OpenCV. Las dependencias opcionales de entrenamiento del detector se encuentran en `backend/requirements-ml.txt`.

## Instalación y ejecución en Windows

Desde la raíz de este repositorio:

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

La documentación interactiva de FastAPI queda en `http://127.0.0.1:8000/docs`; la API usa el prefijo `/api/v1`.

Para ejecutar las pruebas:

```powershell
$env:PYTHONPATH='.'
.\backend\.venv\Scripts\python.exe -m pytest -q backend\tests
```

## Datos y límites

Los videos, anotaciones, SQLite, evidencias y checkpoints se mantienen localmente en `backend/data/` y no se incluyen aquí. El detector requiere anotaciones reales y un checkpoint validado para habilitar la simulación normal. Un candidato experimental no equivale a validación y solo se usa en la vista experimental.
