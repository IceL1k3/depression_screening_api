from pydantic import BaseModel, Field, computed_field
from typing import List
from app.config import settings  # ИМПОРТ НАСТРОЕК

class SignalRequest(BaseModel):
    signal_tensor: List[List[float]] = Field(..., description="Входной тензор 2xN (Время и СВЧ)")
    probe_start_second: float = Field(..., description="Начало устного счета в секундах")
    probe_end_second: float = Field(..., description="Конец устного счета в секундах")
    
    # Значение по умолчанию теперь берется из конфига
    threshold: float = Field(default=settings.DEFAULT_THRESHOLD, description="Порог отсечки для Soft Voting")


class PredictionResponse(BaseModel):
    probability: float = Field(..., description="Усредненная вероятность депрессивного расстройства")
    threshold_used: float = Field(..., description="Использованный порог отсечки")

    # Используем декоратор @computed_field, чтобы Pydantic сам рассчитывал 
    # эти поля «на лету» на основе полученной probability
    @computed_field
    @property
    def risk_level(self) -> str:
        """Динамический расчет скринингового уровня риска."""
        # Если вероятность значительно ниже вашего порога 0.33
        if self.probability < (self.threshold_used * 0.7): 
            return "Низкий риск (Low Risk)"
        # Если вероятность близка к порогу (зона неопределенности / серая зона)
        elif self.probability <= (self.threshold_used * 1.2):
            return "Умеренный риск / Серая зона (Moderate Risk)"
        # Если вероятность явно выше вашего порога 0.33
        else:
            return "Высокий риск (High Risk)"

    @computed_field
    @property
    def clinical_recommendation(self) -> str:
        """Автоматическая клиническая маршрутизация на основе уровня риска."""
        level = self.risk_level
        if "Низкий" in level:
            return "Признаков депрессивного расстройства не обнаружено. Рекомендован плановый повторный скрининг при изменении соматического состояния."
        elif "Умеренный" in level:
            return "Выявлены пограничные изменения СВЧ-излучения головного мозга. Рекомендовано проведение клинического интервью по шкалам PHQ-9 / HDRS-17 или повторный скрининг."
        else:
            return "Внимание! Выявлены паттерны СВЧ-сигнала, характерные для депрессивных расстройств. Рекомендована обязательная консультация врача-психиатра/психотерапевта для постановки диагноза."
