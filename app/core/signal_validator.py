import numpy as np
from app.config import settings  # ИМПОРТ НАСТРОЕК

def extract_fixed_window(
    timestamps: np.ndarray, 
    microwave_values: np.ndarray, 
    probe_start_second: float, 
    probe_end_second: float,
    target_fs: float = 4.0
) -> np.ndarray:
    """
    Ресемплирует сигнал в 4 Гц, находит центр нагрузочной пробы 
    и симметрично вырезает/достраивает окно в строго 3600 точек (по 1800 от центра).
    
    :param timestamps: 1-я строка входного тензора (время в секундах)
    :param microwave_values: 2-я строка входного тензора (значения СВЧ)
    :param probe_start_second: Метка начала устного счета в секундах
    :param probe_end_second: Метка окончания устного счета в секундах
    :param target_fs: Целевая частота дискретизации (4 Гц)
    :return: Одномерный массив СВЧ-сигнала длиной ровно 3600 точек.
    """
    # 1. Проверки корректности входных данных
    if len(timestamps) != len(microwave_values):
        raise ValueError("Длины массивов времени и значений СВЧ-сигнала не совпадают.")
    if probe_start_second >= probe_end_second:
        raise ValueError("Время начала пробы должно быть меньше времени ее окончания.")

    # 2. Интерполяция на равномерную сетку 4 Гц (шаг 0.25 сек)
    t_start_real = timestamps[0]
    t_end_real = timestamps[-1]
    
    t_uniform = np.arange(t_start_real, t_end_real, 1.0 / target_fs)
    mw_uniform = np.interp(t_uniform, timestamps, microwave_values)

    # 3. Перевод секундных меток в индексы на новой сетке 4 Гц
    start_idx = int((probe_start_second - t_start_real) * target_fs)
    end_idx = int((probe_end_second - t_start_real) * target_fs)

    # Находим геометрический центр нагрузочной пробы в индексах
    probe_center_idx = (start_idx + end_idx) // 2

    # Шаг 4: Используем константу общего количества точек из конфига (3600)
    total_pts_required = settings.SIGNAL_TOTAL_POINTS  # 3600
    pts_before = 1800
    
    ideal_start_idx = probe_center_idx - pts_before
    ideal_end_idx = probe_center_idx + pts_before

    # Шаг 5: Вырезка сигнала с безопасным заполнением нулями
    fixed_signal = np.zeros(total_pts_required, dtype=np.float32)

    actual_start = max(0, ideal_start_idx)
    actual_end = min(len(mw_uniform), ideal_end_idx)

    pad_start = max(0, -ideal_start_idx)
    pad_end = pad_start + (actual_end - actual_start)

    if actual_start < actual_end:
        fixed_signal[pad_start:pad_end] = mw_uniform[actual_start:actual_end]
    else:
        raise ValueError("Ошибка центрирования: нагрузочная проба вне диапазона сигнала.")

    # Страховка размера
    if len(fixed_signal) != total_pts_required:
        if len(fixed_signal) < total_pts_required:
            diff = total_pts_required - len(fixed_signal)
            fixed_signal = np.append(fixed_signal, [fixed_signal[-1]] * diff)
        else:
            fixed_signal = fixed_signal[:total_pts_required]

    return fixed_signal
