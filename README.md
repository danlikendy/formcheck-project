# AI-ассистент для прогнозирования спортивных травм

[Interactive study](https://danlikendy.github.io/formcheck_project/) · An audit of timing assumptions in a sports injury prototype.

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
git clone https://github.com/danlikendy/formcheck_project.git
cd formcheck_project
pip install -r requirements.txt
```

### Запуск API

```bash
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
