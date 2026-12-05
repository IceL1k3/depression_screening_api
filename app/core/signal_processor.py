import numpy as np
import pywt #type:ignore


class WaveletFeatureExtractor:
    def __init__(self, sampling_rate: float = 4.0, wavelet: str = 'gaus8'):
        """
        Инициализация процессора вейвлет-обработки сигналов.
        :param sampling_rate: Частота дискретизации сигнала (4.0 Гц).
        :param wavelet: Материнский вейвлет ('gaus8').
        """
        self.fs = sampling_rate
        self.sampling_period = 1.0 / self.fs
        self.wavelet = wavelet
        
        # Четко фиксируем ваши 3 диапазона частот из экспериментов
        self.freqs = np.array([
            [0.009, 0.025],  # 1 канал
            [0.025, 0.1],    # 2 канал
            [0.1, 1.0]       # 3 канал
        ], dtype=np.float32)

    def _get_wavelets_icwt_matrix(self, signal: np.ndarray, f_start: float, f_end: float) -> tuple:
        """
        Точный перенос вашей функции __get_wavelets. 
        Рассчитывает матрицу для обратного восстановления (ICWT) с логарифмическим шагом.
        """
        fc = pywt.central_frequency(self.wavelet)
        
        a1 = fc / (self.sampling_period * f_start)
        a2 = fc / (self.sampling_period * f_end)
        
        lna1 = np.log(a1)
        lna2 = np.log(a2)
        ln_a = np.linspace(lna1, lna2, 300)
        
        A = np.exp(ln_a)
        F = fc / (self.sampling_period * A)
        
        # Шаг изменения масштаба для интеграла при логарифмической сетке
        dA = np.diff(A)
        dA = np.append(dA, dA[-1])
        
        # Получаем сырые коэффициенты вейвлет-преобразования
        cwt, _ = pywt.cwt(signal, A, self.wavelet, sampling_period=self.sampling_period)

        # Матрица для точного восстановления сигнала в градусах (ICWT)
        icwt_matrix = cwt * (dA[:, None] / (A[:, None] ** 1.5))
        
        return icwt_matrix, F

    def transform(self, signal: np.ndarray) -> np.ndarray:
        """
        Преобразует одномерный СВЧ-сигнал (3600 точек) в трехканальный тензор (3, 3600).
        Реализует вашу логику CWT -> ICWT -> Сбор полос -> Калибровка по общему сигналу.
        """
        if len(signal) != 3600:
            raise ValueError(f"Процессор ожидает ровно 3600 точек. Получено: {len(signal)}")

        # 1. Центрируем оригинал, как в вашем коде: value - np.mean(value)
        original_centered = signal - np.mean(signal)
        
        # Определяем общие границы частот для логарифмической сетки (от 1.0 до 0.009 Гц)
        start_freq = float(np.max(self.freqs))
        end_freq = float(np.min(self.freqs))
        
        # 2. Получаем матрицу восстановления и массив частот F
        icwt_matrix, F = self._get_wavelets_icwt_matrix(original_centered, start_freq, end_freq)
        
        # Находим индексы частот для каждого из ваших 3-х диапазонов
        range_indices = [np.argwhere((F > np.min(x)) & (F < np.max(x))).flatten() for x in self.freqs]
        
        # Добавляем 4-й элемент: индексы для ОБЩЕГО восстановленного сигнала (весь спектр от 0.009 до 1.0)
        range_indices.append(np.argwhere((F > end_freq) & (F < start_freq)).flatten())
        
        # 3. Сырое восстановление (суммирование вещественной части вдоль выбранных частотных полос)
        raw_signals = [np.sum(icwt_matrix[idx, :].real, axis=0) for idx in range_indices]
        
        # 4. Расчет калибровочного коэффициента k по размаху (Peak-to-Peak)
        amp_orig = np.ptp(original_centered)
        amp_recon = np.ptp(raw_signals[-1])  # raw_signals[-1] — это общий восстановленный сигнал
        k = amp_orig / amp_recon if amp_recon > 0 else 1.0
        
        # 5. Применяем коэффициент k к полосам и формируем 3 канала для нейросети
        # Берем только первые 3 сигнала (индексы 0, 1, 2), отбрасывая вспомогательный общий
        calibrated_channels = [raw_signals[i] * k for i in range(3)]
        
        # Собираем каналы вместе в тензор формы (3, 3600)
        three_channel_tensor = np.stack(calibrated_channels, axis=0)
        return three_channel_tensor.astype(np.float32)

    @staticmethod
    def make_sliding_windows(tensor_3d: np.ndarray, window_size: int = 800, step: int = 100) -> np.ndarray:
        """
        Нарезает трехканальный тензор (3, 3600) на перекрывающиеся скользящие окна.
        :return: Нампи-массив формы (Количество_окон, 3, 800) под инференс 1D-CNN.
        """
        num_channels, total_points = tensor_3d.shape
        windows = []
        
        start_idx = 0
        while start_idx + window_size <= total_points:
            end_idx = start_idx + window_size
            window = tensor_3d[:, start_idx:end_idx]
            windows.append(window)
            start_idx += step
            
        return np.array(windows, dtype=np.float32)
