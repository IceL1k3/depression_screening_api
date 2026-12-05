import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # --- Пути к файлам ---
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    WEIGHTS_DIR: str = os.path.join(BASE_DIR, "app", "ML", "weights")
    
    # --- Физические параметры сигнала ---
    TARGET_FREQUENCY: float = 4.0  # Целевая частота дискретизации (4 Гц)
    SIGNAL_TOTAL_POINTS: int = 3600  # Строгое количество точек на выходе валидатора
    
    # --- Гиперпараметры скользящего окна ---
    WINDOW_SIZE: int = 800  # Длина окна (из вашего скрипта обучения)
    STEP_SIZE: int = 100    # Шаг окна (из вашего скрипта обучения)
    
    # --- Медицинские параметры классификации ---
    DEFAULT_THRESHOLD: float = 0.33  # Оптимальный порог отсечки из Главы 3
    
    class Config:
        env_file = ".env"  # Позволяет переопределять настройки через файл .env

# Инициализируем объект настроек для импорта в другие файлы
settings = Settings()
