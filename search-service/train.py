import random
import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# 1. Генерация синтетического датасета
templates = [
    # Backend
    (
        "Разработка микросервисов на C# ASP.NET Core, PostgreSQL, RabbitMQ, опыт"
        " 4 года",
        "Backend",
        "Middle",
        "Full-time",
    ),
    (
        "Архитектура высоконагруженных систем на Java Spring Boot, Kafka,"
        " Kubernetes, 7 лет опыта, техлид",
        "Backend",
        "Senior",
        "Full-time",
    ),
    (
        "Выпускник вуза, пет-проекты на Python FastAPI и SQLAlchemy, ищу"
        " стажировку в бэкенд",
        "Backend",
        "Junior",
        "Internship",
    ),
    (
        "Проектная доработка REST API на Go и Redis на 3 месяца по договору"
        " ГПХ",
        "Backend",
        "Middle",
        "Project",
    ),
    # Frontend
    (
        "Верстка и разработка SPA на React, TypeScript, Redux Toolkit, опыт 3"
        " года",
        "Frontend",
        "Middle",
        "Full-time",
    ),
    (
        "Проектирование дизайн-систем, Next.js, оптимизация Web Vitals, 6 лет"
        " коммерческой разработки",
        "Frontend",
        "Senior",
        "Full-time",
    ),
    (
        "Базовые знания HTML, CSS, JavaScript, React, готов к стажировке на"
        " неполный день",
        "Frontend",
        "Junior",
        "Internship",
    ),
    (
        "Фриланс: создание лендинга и личного кабинета на Vue 3 под ключ",
        "Frontend",
        "Middle",
        "Project",
    ),
    # Data Science
    (
        "Обучение моделей NLP, PyTorch, HuggingFace, развертывание в продакшн,"
        " опыт 5 лет",
        "Data Science",
        "Senior",
        "Full-time",
    ),
    (
        "Анализ данных на Python, Pandas, Scikit-learn, A/B тесты, SQL, 2.5 года"
        " опыта",
        "Data Science",
        "Middle",
        "Full-time",
    ),
    (
        "Студент магистратуры, базовый ML, классификация текстов, ищу"
        " стажировку",
        "Data Science",
        "Junior",
        "Internship",
    ),
    (
        "Разовый проект по прогнозированию оттока клиентов и построению"
        " скоринга",
        "Data Science",
        "Senior",
        "Project",
    ),
    # DevOps
    (
        "Настройка CI/CD GitLab, Docker, Kubernetes, Terraform, AWS, опыт 4"
        " года",
        "DevOps",
        "Middle",
        "Full-time",
    ),
    (
        "Построение отказоустойчивой инфраструктуры, Prometheus, Grafana,"
        " Ansible, Linux, 6 лет",
        "DevOps",
        "Senior",
        "Full-time",
    ),
    (
        "Начинающий системный администратор Linux, базовый Docker и Bash,"
        " стажер",
        "DevOps",
        "Junior",
        "Internship",
    ),
    (
        "Проектная миграция сервисов в облако и настройка мониторинга за 2"
        " месяца",
        "DevOps",
        "Senior",
        "Project",
    ),
    # QA
    (
        "Автоматизация тестирования на Python Pytest и Selenium, CI/CD, опыт 3"
        " года",
        "QA",
        "Middle",
        "Full-time",
    ),
    (
        "Построение процессов QA с нуля, нагрузочное тестирование JMeter,"
        " наставничество, 5 лет",
        "QA",
        "Senior",
        "Full-time",
    ),
    (
        "Ручное тестирование веб-приложений, Postman, SQL, чек-листы, без опыта"
        " работы",
        "QA",
        "Junior",
        "Internship",
    ),
    (
        "Временное подключение на регрессионное тестирование перед релизом"
        " мобильного приложения",
        "QA",
        "Middle",
        "Project",
    ),
]

noise_phrases = [
    "Готов к удаленной работе.",
    "Быстро обучаюсь, умею работать в команде.",
    "Есть опыт работы по Scrum и Kanban.",
    "Английский язык B2, читаю техническую документацию.",
    "Ищу интересные задачи в продуктовой компании.",
]

rows = []
for _ in range(300):
  text, dept, grade, emp = random.choice(templates)
  full_text = f"{text}. {random.choice(noise_phrases)}"
  rows.append({
      "text": full_text,
      "department": dept,
      "grade": grade,
      "employment_type": emp,
  })

df = pd.DataFrame(rows)

# 2. Получение эмбеддингов (Embeddings)
print("Загрузка модели эмбеддингов...")
embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
X_embeddings = embedder.encode(df["text"].tolist(), show_progress_bar=False)


# 3. Обучение и оценка моделей по каждому целевому признаку
def train_target(target_name):
  X_train, X_test, y_train, y_test = train_test_split(
      X_embeddings,
      df[target_name],
      test_size=0.2,
      random_state=42,
      stratify=df[target_name],
  )
  clf = LogisticRegression(max_iter=1000)
  clf.fit(X_train, y_train)
  preds = clf.predict(X_test)
  print(f"\n=== Метрики классификации: {target_name} ===")
  print(classification_report(y_test, preds))
  joblib.dump(clf, f"clf_{target_name}.joblib")


train_target("department")
train_target("grade")
train_target("employment_type")
print("Обучение завершено, модели сохранены.")