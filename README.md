# AI-ассистент для прогнозирования спортивных травм

[Interactive study](https://danlikendy.github.io/formcheck-project/) · An audit of timing assumptions in a sports injury prototype.

The exercise checks data availability only. It provides no injury estimate or training advice. Independent prospective validation is needed.

## Возможности прототипа

- Прогноз риска травм с учётом типа, тяжести и восстановления
- Визуализация зависимости травм от рейтингов и показателей
- Персональные рекомендации по тренировкам и восстановлению
- Веб-интерфейс на Streamlit и полноценный API (FastAPI)

## Стек технологий

- **Python 3.10+**
- `pandas`, `xgboost`, `scikit-learn`, `seaborn`, `matplotlib`, `Streamlit`, `FastAPI`, `Docker`

## Структура проекта

```
FormCheck/
│
├── apps/                   
│   ├── main.py               
│   ├── streamlit_app.py      
│   └── dockerfile            
│
├── data/
│   └── formcheck_data.csv    ← Исходные данные
│
├── docks/
│   ├── Empathy map.png       
│   ├── UX Persona.png        
│   └── Статья ВАК            
│
├── models/
│   └── rf_model.pkl          ← Обученная модель
│
├── requirements.txt
├── docker-compose.yml
└── README.md
```

## Установка и запуск

```bash
git clone https://github.com/danlikendy/formcheck-project.git
cd formcheck-project
pip install -r requirements.txt
```

### Запуск API

```bash
export FORMCHECK_MODEL="/absolute/path/to/trusted-model.pkl"
uvicorn apps.main:app --reload
```

### Запуск Streamlit-интерфейса

```bash
streamlit run apps/streamlit_app.py
```

### Запуск через Docker Compose (API и Streamlit вместе)

```bash
docker-compose up --build
```

## Автор

Цыганцов Артём Сергеевич — [danlikendy](https://github.com/danlikendy)

## Inference contract

Use Python 3.10+ and Pydantic 2. Set `FORMCHECK_MODEL` to a trusted, locally trained
joblib artifact with binary labels 0 and 1. Loading pickle files can execute
code. The API starts without weights and returns HTTP 503 until configured.
Restart the server after changing weights. Invalid features return HTTP 422.
Scores use a 0–100 scale. Recovery duration must already be known at scoring time.
These scores are for research only.

Install pytest and httpx alongside the application dependencies and run
`python -m pytest tests/test_api.py` from the repository root. Tests use a stub.
