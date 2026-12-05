import os
import torch
import numpy as np
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

from app.config import settings  # НОВЫЙ ИМПОРТ
from app.schemas import SignalRequest, PredictionResponse
from app.ML.model import MicrowaveMultiHeadCNN
from app.core.signal_processor import WaveletFeatureExtractor
from app.core.signal_validator import extract_fixed_window

MODELS_POOL = []
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODELS_POOL
    # Используем путь из конфигурации
    weights_dir = settings.WEIGHTS_DIR
    
    try:
        if os.path.exists(weights_dir):
            fold_files = sorted([f for f in os.listdir(weights_dir) if f.endswith('.pt')])
        else:
            fold_files = []
            
        if not fold_files:
            print(f"Предупреждение: В папке {weights_dir} не найдено файлов весов (.pt)!")
        else:
            for file_name in fold_files:
                file_path = os.path.join(weights_dir, file_name)
                model = MicrowaveMultiHeadCNN().to(DEVICE)
                model.load_state_dict(torch.load(file_path, map_location=DEVICE))
                model.eval()
                MODELS_POOL.append(model)
            print(f"Успешно: Ансамбль инициализирован. Загружено моделей: {len(MODELS_POOL)}")
    except Exception as e:
        print(f"Критическая ошибка при загрузке ансамбля моделей: {e}")
        
    yield
    MODELS_POOL.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Работа сервера завершена. Память очищена.")

app = FastAPI(
    title="Depression Screening API",
    description=f"Ансамбль 1D-CNN с мягким голосованием (Порог по умолчанию: {settings.DEFAULT_THRESHOLD})",
    lifespan=lifespan
)

@app.post("/predict", response_model=PredictionResponse)
def predict_depression(payload: SignalRequest):
    if not MODELS_POOL:
        raise HTTPException(status_code=503, detail="Ансамбль моделей не инициализирован на сервере.")
    
    tensor = np.array(payload.signal_tensor, dtype=np.float32)
    if tensor.ndim != 2 or tensor.shape[0] != 2:
        raise HTTPException(
            status_code=400, 
            detail=f"Неверная форма тензора. Ожидалось (2, N), получено {tensor.shape}"
        )
    
    try:
        timestamps = tensor[0]
        microwave_values = tensor[1]
        
        # Передаем целевую частоту из конфига
        resampled_3600_signal = extract_fixed_window(
            timestamps, 
            microwave_values, 
            payload.probe_start_second, 
            payload.probe_end_second,
            target_fs=settings.TARGET_FREQUENCY
        )
        
        # Передаем целевую частоту из конфига
        extractor = WaveletFeatureExtractor(sampling_rate=settings.TARGET_FREQUENCY)
        three_channel_signal = extractor.transform(resampled_3600_signal)
        
        # Передаем параметры окна из конфига
        windows_batch = WaveletFeatureExtractor.make_sliding_windows(
            three_channel_signal, 
            window_size=settings.WINDOW_SIZE, 
            step=settings.STEP_SIZE
        )
        
        windows_tensor = torch.tensor(windows_batch, dtype=torch.float32).to(DEVICE)
        
        all_windows_probabilities = []
        with torch.no_grad():
            for model in MODELS_POOL:
                outputs = model(windows_tensor)
                probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                all_windows_probabilities.extend(probs)
        
        mean_probability = float(np.mean(all_windows_probabilities))
        
        return PredictionResponse(
            probability=round(mean_probability, 4),
            threshold_used=payload.threshold
        )
        
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка в пайплайне ансамбля: {str(e)}")
