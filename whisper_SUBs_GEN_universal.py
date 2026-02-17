import os
import sys

# Заглушаване на предупреждения преди импортиране на библиотеки
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import torch
from faster_whisper import WhisperModel
from datetime import timedelta
import warnings

# Допълнително заглушаване на warnings
warnings.filterwarnings('ignore')

def format_timestamp(seconds: float):
    """Форматира секунди в SRT timestamp формат"""
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"

def save_srt(segments, output_path, max_line_length=42):
    """Запазва субтитри в SRT формат с разделяне на дълги редове"""
    with open(output_path, "w", encoding="utf-8") as f:
        for i, segment in enumerate(segments, start=1):
            start = format_timestamp(segment.start)
            end = format_timestamp(segment.end)
            text = segment.text.strip()

            # Разделяне на по-къси редове
            lines = []
            while len(text) > max_line_length:
                split_at = text.rfind(" ", 0, max_line_length)
                if split_at == -1:
                    split_at = max_line_length
                lines.append(text[:split_at])
                text = text[split_at:].strip()
            lines.append(text)

            f.write(f"{i}\n{start} --> {end}\n")
            for line in lines:
                f.write(line + "\n")
            f.write("\n")

def detect_compute_capability():
    """
    Интелигентно откриване на хардуерни възможности
    Връща: (device, compute_type, info_message)
    """
    # Проверка за CUDA
    cuda_available = torch.cuda.is_available()
    
    if cuda_available:
        try:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            cuda_version = torch.version.cuda
            
            # Проверка дали GPU реално работи
            test_tensor = torch.zeros(1).cuda()
            del test_tensor
            torch.cuda.empty_cache()
            
            info = f"✅ GPU: {gpu_name} ({gpu_memory:.1f} GB VRAM)"
            if cuda_version:
                info += f"\n   CUDA версия: {cuda_version}"
            
            return "cuda", "float16", info, True
            
        except Exception as e:
            # GPU е открит, но не работи правилно
            info = f"⚠️  GPU открит, но не е функционален: {str(e)[:50]}\n   Превключване към CPU..."
            return "cpu", "int8", info, False
    else:
        # Няма CUDA - проверка за други акселератори
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            # Apple Silicon (M1/M2/M3)
            info = "✅ Apple Silicon GPU (MPS) открит"
            return "cpu", "int8", info, False  # faster-whisper не поддържа MPS директно
        else:
            # Само CPU
            info = "💻 CPU режим (GPU не е наличен)"
            return "cpu", "int8", info, False

def get_optimal_model_for_hardware(has_gpu, gpu_memory=0):
    """Препоръчва оптимален модел базиран на хардуера"""
    if not has_gpu:
        return "small", "Препоръчано за CPU: small (баланс скорост/качество)"
    
    if gpu_memory < 2:
        return "tiny", f"За {gpu_memory:.1f}GB VRAM: tiny модел"
    elif gpu_memory < 4:
        return "small", f"За {gpu_memory:.1f}GB VRAM: small модел (оптимално)"
    elif gpu_memory < 6:
        return "medium", f"За {gpu_memory:.1f}GB VRAM: medium модел"
    else:
        return "large", f"За {gpu_memory:.1f}GB VRAM: large модел (най-добро качество)"

def load_model_safe(model_size, device, compute_type):
    """Зарежда модела с интелигентна обработка на грешки"""
    model_dir = os.path.join(os.path.expanduser("~"), ".cache", "whisper")
    
    print(f"\n{'='*60}")
    print(f"⚙️  Конфигурация:")
    print(f"   Модел: {model_size}")
    print(f"   Устройство: {device.upper()}")
    print(f"   Compute type: {compute_type}")
    print(f"{'='*60}")
    
    attempts = [
        # Опит 1: Желаната конфигурация
        (model_size, device, compute_type, "основна конфигурация"),
        # Опит 2: Същия модел на CPU ако GPU се провали
        (model_size, "cpu", "int8", "CPU fallback"),
        # Опит 3: По-малък модел на CPU
        ("base", "cpu", "int8", "по-малък модел (base) на CPU"),
        # Опит 4: Най-малък модел
        ("tiny", "cpu", "int8", "минимален модел (tiny)")
    ]
    
    for i, (m_size, m_device, m_compute, description) in enumerate(attempts, 1):
        try:
            if i == 1:
                print(f"\n⏳ Зареждане на модел...")
                print(f"   (Първото изтегляне може да отнеме 1-5 минути)")
            else:
                print(f"\n💡 Опит {i}: {description}...")
            
            model = WhisperModel(
                m_size,
                device=m_device,
                compute_type=m_compute,
                download_root=model_dir,
                num_workers=4 if m_device == "cpu" else 1
            )
            
            if i > 1:
                print(f"✅ Успешно зареден с {description}!")
            else:
                print("✅ Моделът е зареден успешно!")
            
            return model, m_size, m_device
            
        except Exception as e:
            if i == len(attempts):
                # Последен опит се провали
                raise Exception(f"Всички опити за зареждане се провалиха. Последна грешка: {e}")
            else:
                print(f"   ⚠️  Неуспешно: {str(e)[:80]}")
                continue
    
    raise Exception("Неочаквана грешка в load_model_safe")

def validate_file(file_path):
    """Валидира аудио/видео файла"""
    if not os.path.exists(file_path):
        return False, "❌ Файлът не съществува"
    
    valid_extensions = ['.mp3', '.wav', '.m4a', '.flac', '.mp4', '.avi', '.mkv', 
                       '.mov', '.ogg', '.wma', '.aac', '.webm', '.opus']
    _, ext = os.path.splitext(file_path.lower())
    
    if ext not in valid_extensions:
        return False, f"❌ Неподдържан формат '{ext}'\n   Валидни: {', '.join(valid_extensions)}"
    
    file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
    print(f"📁 Размер: {file_size:.1f} MB")
    
    if file_size > 1000:
        print(f"⚠️  Големият файл може да отнеме дълго време за обработка")
    
    return True, "OK"

def estimate_processing_time(file_size_mb, device):
    """Приблизителна оценка на времето за обработка"""
    # Грубо изчисление: CPU ~5-10x по-бавен от GPU
    if device == "cuda":
        minutes = file_size_mb / 10  # ~10MB/min на GPU
    else:
        minutes = file_size_mb / 2   # ~2MB/min на CPU
    
    if minutes < 1:
        return "под 1 минута"
    elif minutes < 5:
        return f"~{int(minutes)} минути"
    else:
        return f"~{int(minutes)} минути (бъдете търпеливи)"

def main():
    print("=" * 60)
    print("    🎙️  WHISPER PRO - Универсална версия")
    print("    Работи на GPU и CPU | Автоматична оптимизация")
    print("=" * 60)

    # === АВТОМАТИЧНО ОТКРИВАНЕ НА ХАРДУЕР ===
    print("\n🔍 Анализ на системата...")
    device, compute_type, hw_info, has_gpu = detect_compute_capability()
    print(hw_info)
    
    # Вземане на препоръка за модел
    if has_gpu:
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        recommended_model, model_info = get_optimal_model_for_hardware(True, gpu_memory)
    else:
        recommended_model, model_info = get_optimal_model_for_hardware(False)
    
    # === ИЗБОР НА МОДЕЛ ===
    print("\n" + "=" * 60)
    print("📊 НАЛИЧНИ МОДЕЛИ:")
    print("  tiny   - Най-бърз, базова точност (~75MB, ~1GB VRAM)")
    print("  base   - Бърз, добра точност (~140MB, ~1GB VRAM)")
    print("  small  - Балансиран (~460MB, ~2GB VRAM)")
    print("  medium - Много точен (~1.5GB, ~5GB VRAM)")
    print("  large  - Най-висока точност (~3GB, ~10GB VRAM)")
    print(f"\n💡 {model_info}")
    
    model_size = input(f"\n➤ Модел [{recommended_model}]: ").strip().lower() or recommended_model
    
    if model_size not in ["tiny", "base", "small", "medium", "large"]:
        print(f"⚠️  Невалиден избор, използва се '{recommended_model}'")
        model_size = recommended_model

    # === НАСТРОЙКА НА УСТРОЙСТВО (опционално) ===
    if has_gpu:
        print(f"\n⚡ GPU е наличен и ще се използва автоматично")
        override = input("   Искате ли да принудите CPU режим? (y/n) [n]: ").strip().lower()
        if override == "y":
            device = "cpu"
            compute_type = "int8"
            print("   ✅ Принудителен CPU режим")
    
    # === ЕЗИК ===
    print("\n" + "=" * 60)
    print("🌍 ЕЗИК НА АУДИОТО:")
    print("  bg   - Български")
    print("  en   - Английски")
    print("  de   - Немски")
    print("  fr   - Френски")
    print("  es   - Испански")
    print("  ru   - Руски")
    print("  auto - Автоматично (препоръчано)")
    
    language = input("\n➤ Език [auto]: ").strip().lower() or "auto"
    if language == "auto":
        language = None
        print("✅ Автоматично разпознаване на език")

    # === ЗАДАЧА ===
    print("\n" + "=" * 60)
    print("🎯 ЗАДАЧА:")
    print("  1 - Transcribe (транскрипция на оригинален език)")
    print("  2 - Translate (превод към английски)")
    
    task_choice = input("\n➤ Избор [1]: ").strip() or "1"
    task = "translate" if task_choice == "2" else "transcribe"

    # === VAD ФИЛТЪР ===
    print("\n" + "=" * 60)
    print("🎤 VAD ФИЛТЪР (Voice Activity Detection):")
    print("  ✅ Премахва тишина и шум")
    print("  ✅ Подобрява качеството за разговори")
    print("  ⚠️  Може да отнеме малко повече време")
    
    vad_choice = input("\n➤ Включи VAD? (y/n) [y]: ").strip().lower() or "y"
    use_vad = vad_choice == "y"

    # === ТЕМПЕРАТУРА ===
    print("\n" + "=" * 60)
    print("🌡️  ТЕМПЕРАТУРА (креативност vs стабилност):")
    print("  0.0 - Максимална стабилност (препоръчано)")
    print("  0.2 - Малко разнообразие")
    print("  0.5 - Балансирано")
    print("  1.0 - Максимална креативност (може да има грешки)")
    
    temperature_input = input("\n➤ Температура [0.0]: ").strip()
    try:
        temperature = float(temperature_input) if temperature_input else 0.0
        temperature = max(0.0, min(1.0, temperature))
    except:
        temperature = 0.0
        print("⚠️  Невалидна стойност, използва се 0.0")

    # === ИЗБОР НА ФАЙЛ ===
    print("\n" + "=" * 60)
    print("📁 ИЗБОР НА ФАЙЛ:")
    file_path = input("➤ Път до аудио/видео: ").strip().strip('"').strip("'")
    
    is_valid, message = validate_file(file_path)
    if not is_valid:
        print(message)
        input("\nEnter за изход...")
        return

    # === ЗАРЕЖДАНЕ НА МОДЕЛ ===
    try:
        model, actual_model, actual_device = load_model_safe(model_size, device, compute_type)
    except Exception as e:
        print(f"\n{'='*60}")
        print("❌ КРИТИЧНА ГРЕШКА ПРИ ЗАРЕЖДАНЕ НА МОДЕЛ")
        print(f"{'='*60}")
        print(f"\n{e}\n")
        print("💡 ВЪЗМОЖНИ РЕШЕНИЯ:")
        print("  1. Проверете интернет връзката")
        print("  2. Опитайте: pip install --upgrade faster-whisper")
        print("  3. Опитайте: pip install --upgrade huggingface-hub")
        print("  4. Изтрийте кеша: удалете ~/.cache/whisper")
        input("\nEnter за изход...")
        return

    # === ОБРАБОТКА ===
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    estimated_time = estimate_processing_time(file_size_mb, actual_device)
    
    print("\n" + "=" * 60)
    print("⏳ ЗАПОЧВАНЕ НА ОБРАБОТКА...")
    print(f"   Очаквано време: {estimated_time}")
    print(f"   Моля, не затваряйте прозореца!")
    print("=" * 60 + "\n")

    try:
        segments, info = model.transcribe(
            file_path,
            language=language,
            task=task,
            vad_filter=use_vad,
            temperature=temperature,
            beam_size=5,
            best_of=5,
            word_timestamps=False,
            condition_on_previous_text=True
        )

        print("📊 Обработка на сегменти...")
        segments = list(segments)
        
        if not segments:
            print("\n⚠️  НЕ СА ОТКРИТИ ДУМИ В АУДИОТО")
            print("   Възможни причини:")
            print("   - Файлът е празен или само с тишина")
            print("   - Погрешно избран език")
            print("   - Твърде лошо качество на записа")
            input("\nEnter за изход...")
            return

        # Информация за разпознаването
        print(f"\n{'='*60}")
        print("✅ ОБРАБОТКАТА ЗАВЪРШИ УСПЕШНО!")
        print(f"{'='*60}")
        print(f"📊 Статистика:")
        print(f"   Разпознат език: {info.language} ({info.language_probability:.1%} сигурност)")
        print(f"   Брой сегменти: {len(segments)}")
        
        # Изчисляване на обща продължителност
        total_duration = segments[-1].end if segments else 0
        print(f"   Продължителност: {int(total_duration // 60)}м {int(total_duration % 60)}с")

    except Exception as e:
        print(f"\n{'='*60}")
        print("❌ ГРЕШКА ПРИ ОБРАБОТКА НА АУДИОТО")
        print(f"{'='*60}")
        print(f"\n{e}\n")
        print("💡 Възможни решения:")
        print("  1. Проверете дали файлът е валиден аудио/видео")
        print("  2. Опитайте с по-малък модел (tiny/base)")
        print("  3. Конвертирайте файла в MP3 или WAV формат")
        input("\nEnter за изход...")
        return

    # === ЗАПАЗВАНЕ ===
    base_name = os.path.splitext(file_path)[0]
    srt_path = base_name + ".srt"
    txt_path = base_name + ".txt"

    try:
        print(f"\n💾 Записване на файлове...")
        
        # SRT субтитри
        save_srt(segments, srt_path)
        
        # Текстов файл
        with open(txt_path, "w", encoding="utf-8") as f:
            full_text = " ".join(segment.text.strip() for segment in segments)
            f.write(full_text)

        print(f"\n{'='*60}")
        print("🎉 ВСИЧКО ГОТОВО!")
        print(f"{'='*60}")
        print(f"\n📄 Създадени файлове:")
        print(f"   SRT (субтитри): {os.path.basename(srt_path)}")
        print(f"   TXT (текст):    {os.path.basename(txt_path)}")
        print(f"\n📂 Локация: {os.path.dirname(os.path.abspath(srt_path))}")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Грешка при запазване на файлове: {e}")
        input("\nEnter за изход...")
        return

    input("\n✅ Натиснете Enter за изход...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Програмата е спряна от потребителя")
        sys.exit(0)
    except Exception as e:
        print(f"\n{'='*60}")
        print("❌ НЕОЧАКВАНА ГРЕШКА")
        print(f"{'='*60}")
        print(f"\nТип: {type(e).__name__}")
        print(f"Съобщение: {e}\n")
        
        # Показване на пълен traceback само при debug
        import traceback
        print("Детайли за разработчици:")
        print("-" * 60)
        traceback.print_exc()
        
        input("\nEnter за изход...")
        sys.exit(1)
