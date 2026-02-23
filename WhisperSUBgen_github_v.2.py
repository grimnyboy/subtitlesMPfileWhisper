import os
import sys
import json
import glob
import torch
from faster_whisper import WhisperModel
from datetime import timedelta
from pathlib import Path
import warnings

# Заглушаване на предупреждения преди импортиране на библиотеки
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Допълнително заглушаване на warnings
warnings.filterwarnings('ignore')

# === КОНФИГУРАЦИОНЕН ФАЙЛ ===
CONFIG_FILE = "whisper_config.json"

DEFAULT_CONFIG = {
    "model_size": "small",
    "language": "auto",
    "task": "transcribe",
    "use_vad": True,
    "temperature": 0.0,
    "force_cpu": False,
    "max_line_length": 42,
    "output_formats": ["srt", "txt"],
    "beam_size": 5,
    "best_of": 5
}

def load_config():
    """Зарежда конфигурация от файл или връща default"""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return DEFAULT_CONFIG.copy()
    return DEFAULT_CONFIG.copy()

def save_config(config):
    """Запазва текущата конфигурация в файл"""
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"💾 Конфигурация запазена в {CONFIG_FILE}")
    except Exception as e:
        print(f"⚠️  Не успя да запази конфигурацията: {e}")

def format_timestamp(seconds: float):
    """Форматира секунди в SRT timestamp формат"""
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    # По-точно закръгляне на милисекундите
    millis = int(round((seconds % 1) * 1000))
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

def save_vtt(segments, output_path, max_line_length=42):
    """Запазва субтитри в WebVTT формат"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        
        for segment in segments:
            start = format_timestamp(segment.start).replace(",", ".")
            end = format_timestamp(segment.end).replace(",", ".")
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

            f.write(f"{start} --> {end}\n")
            for line in lines:
                f.write(line + "\n")
            f.write("\n")

def save_ass(segments, output_path, max_line_length=42):
    """Запазва субтитри в ASS формат"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("[Script Info]\n")
        f.write("Title: Whisper Subtitles\n")
        f.write("ScriptType: v4.00+\n\n")
        
        f.write("[V4+ Styles]\n")
        f.write("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, ")
        f.write("OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ")
        f.write("ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, ")
        f.write("Alignment, MarginL, MarginR, MarginV, Encoding\n")
        f.write("Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,")
        f.write("0,0,0,0,100,100,0,0,1,0,0,2,0,0,0,1\n\n")
        
        f.write("[Events]\n")
        f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
        
        for segment in segments:
            start = format_timestamp(segment.start).replace(",", ".")
            end = format_timestamp(segment.end).replace(",", ".")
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
            
            text = "\\n".join(lines)
            f.write(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}\n")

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
            return "cpu", "int8", info, False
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

def load_model_safe(model_size, device, compute_type):
    """Зарежда модела с интелигентна обработка на грешки"""
    model_dir = os.path.join(os.path.expanduser("~"), ".cache", "whisper")
    
    print(f"\n{'='*60}")
    print(f"⚙️  Конфигурация:")
    print(f"   Модел: {model_size}")
    print(f"   Устройст��о: {device.upper()}")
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
    
    cpu_count = max(1, os.cpu_count() or 1)
    
    for i, (m_size, m_device, m_compute, description) in enumerate(attempts, 1):
        try:
            if i == 1:
                print(f"\n⏳ Зареждане на модел...")
                print(f"   (Първото изтегляне може да отнеме 1-5 минути)")
            else:
                print(f"\n💡 Опит {i}: {description}...")
            
            num_workers = cpu_count if m_device == "cpu" else 1
            
            model = WhisperModel(
                m_size,
                device=m_device,
                compute_type=m_compute,
                download_root=model_dir,
                num_workers=num_workers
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
    # Разширена валидация на пътя
    try:
        file_path = os.path.expanduser(file_path)
        file_path = os.path.abspath(file_path)
    except Exception as e:
        return False, f"❌ Невалиден път: {e}"
    
    if not os.path.exists(file_path):
        return False, "❌ Файлът не съществува"
    
    if not os.path.isfile(file_path):
        return False, "❌ Пътят е директория, не файл"
    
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

def find_batch_files(pattern):
    """Намира файлове по pattern за batch обработка"""
    files = glob.glob(os.path.expanduser(pattern))
    
    valid_extensions = ['.mp3', '.wav', '.m4a', '.flac', '.mp4', '.avi', '.mkv', 
                       '.mov', '.ogg', '.wma', '.aac', '.webm', '.opus']
    
    files = [f for f in files if os.path.splitext(f.lower())[1] in valid_extensions]
    
    return sorted(files)

def process_file(file_path, model, config, output_formats):
    """Обработва един файл със дадена конфигурация"""
    try:
        is_valid, message = validate_file(file_path)
        if not is_valid:
            print(f"  ❌ {message}")
            return False
        
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        estimated_time = estimate_processing_time(file_size_mb, "cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"\n  ⏳ Обработка: {os.path.basename(file_path)}")
        print(f"     Очаквано време: {estimated_time}")
        
        segments, info = model.transcribe(
            file_path,
            language=config.get("language") or None,
            task=config.get("task", "transcribe"),
            vad_filter=config.get("use_vad", True),
            temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],  # fallback температури против халюцинации
            beam_size=config.get("beam_size", 5),
            best_of=config.get("best_of", 5),
            word_timestamps=False,
            condition_on_previous_text=False,   # ФИКС: спира повтарящи се субтитри
            no_speech_threshold=0.6,            # игнорира сегменти без реч
            compression_ratio_threshold=2.4,    # засича и спира повторения
            log_prob_threshold=-1.0
        )
        
        segments = list(segments)
        
        if not segments:
            print(f"     ⚠️  НЕ СА ОТКРИТИ ДУМИ")
            return False
        
        # Информация за разпознаването
        print(f"     ✅ Разпознат език: {info.language} ({info.language_probability:.1%} сигурност)")
        print(f"     📊 Брой сегменти: {len(segments)}")
        
        total_duration = segments[-1].end if segments else 0
        print(f"     ⏱️  Продължителност: {int(total_duration // 60)}м {int(total_duration % 60)}с")
        
        # Запазване на файлове
        base_name = os.path.splitext(file_path)[0]
        
        for fmt in output_formats:
            fmt = fmt.lower()
            try:
                if fmt == "srt":
                    srt_path = base_name + ".srt"
                    save_srt(segments, srt_path, config.get("max_line_length", 42))
                    print(f"     📄 SRT: {os.path.basename(srt_path)}")
                
                elif fmt == "vtt":
                    vtt_path = base_name + ".vtt"
                    save_vtt(segments, vtt_path, config.get("max_line_length", 42))
                    print(f"     ���� VTT: {os.path.basename(vtt_path)}")
                
                elif fmt == "ass":
                    ass_path = base_name + ".ass"
                    save_ass(segments, ass_path, config.get("max_line_length", 42))
                    print(f"     📄 ASS: {os.path.basename(ass_path)}")
                
                elif fmt == "txt":
                    txt_path = base_name + ".txt"
                    with open(txt_path, "w", encoding="utf-8") as f:
                        full_text = " ".join(segment.text.strip() for segment in segments)
                        f.write(full_text)
                    print(f"     📄 TXT: {os.path.basename(txt_path)}")
            
            except Exception as e:
                print(f"     ❌ Грешка при запазване {fmt.upper()}: {e}")
        
        return True
    
    except Exception as e:
        print(f"  ❌ Грешка при обработка: {e}")
        return False

def log_processing_results(results):
    """Логва резултатите от batch обработка"""
    log_file = "whisper_processing_log.txt"
    
    try:
        with open(log_file, "a", encoding="utf-8") as f:
            from datetime import datetime
            f.write(f"\n{'='*60}\n")
            f.write(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Обработени файлове: {results['total']}\n")
            f.write(f"Успешни: {results['successful']}\n")
            f.write(f"Неуспешни: {results['failed']}\n")
            
            if results['failed_files']:
                f.write(f"\nНеуспешни файлове:\n")
                for fname in results['failed_files']:
                    f.write(f"  - {fname}\n")
    except Exception as e:
        print(f"⚠️  Не успя да логва резултатите: {e}")

def main():
    print("=" * 60)
    print("    🎙️  WHISPER PRO - Универсална версия")
    print("    Работи на GPU и CPU | Автоматична оптимизация")
    print("=" * 60)

    # Зареждане на конфигурация
    config = load_config()
    
    if os.path.exists(CONFIG_FILE):
        print(f"\n💾 Зареденa конфигурация от {CONFIG_FILE}")
        use_saved = input("Искате ли да използвате запазените настройки? (y/n) [y]: ").strip().lower() or "y"
        if use_saved != "y":
            config = DEFAULT_CONFIG.copy()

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
    
    # === ИЗБОР НА РЕЖИМ ===
    print("\n" + "=" * 60)
    print("🎯 РЕЖИМ НА РАБОТА:")
    print("  1 - Един файл")
    print("  2 - Batch (няколко файла по pattern)")
    
    mode_choice = input("\n➤ Режим [1]: ").strip() or "1"
    batch_mode = mode_choice == "2"

    # === ИЗБОР НА МОДЕЛ ===
    print("\n" + "=" * 60)
    print("📊 НАЛ��ЧНИ МОДЕЛИ:")
    print("  tiny   - Най-бърз, базова точност (~75MB, ~1GB VRAM)")
    print("  base   - Бърз, добра точност (~140MB, ~1GB VRAM)")
    print("  small  - Балансиран (~460MB, ~2GB VRAM)")
    print("  medium - Много точен (~1.5GB, ~5GB VRAM)")
    print("  large  - Най-висока точност (~3GB, ~10GB VRAM)")
    print(f"\n💡 {model_info}")
    
    model_size = input(f"\n➤ Модел [{config.get('model_size', recommended_model)}]: ").strip().lower() or config.get('model_size', recommended_model)
    
    if model_size not in ["tiny", "base", "small", "medium", "large"]:
        print(f"⚠️  Невалиден избор, използва се '{recommended_model}'")
        model_size = recommended_model
    
    config['model_size'] = model_size

    # === НАСТРОЙКА НА УСТРОЙСТВО (опционално) ===
    if has_gpu:
        print(f"\n⚡ GPU е наличен и ще се използва автоматично")
        override = input("   Искате ли да принудите CPU режим? (y/n) [n]: ").strip().lower()
        if override == "y":
            device = "cpu"
            compute_type = "int8"
            config['force_cpu'] = True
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
    
    language = input(f"\n➤ Език [{config.get('language', 'auto')}]: ").strip().lower() or config.get('language', 'auto')
    if language == "auto":
        language = None
        print("✅ Автоматично разпознаване на език")
    
    config['language'] = language or 'auto'

    # === ЗАДАЧА ===
    print("\n" + "=" * 60)
    print("🎯 ЗАДАЧА:")
    print("  1 - Transcribe (транскрипция на оригинален език)")
    print("  2 - Translate (превод към английски)")
    
    task_choice = input(f"\n➤ Избор [{config.get('task', 'transcribe')}]: ").strip() or "1"
    task = "translate" if task_choice == "2" else "transcribe"
    config['task'] = task

    # === VAD ФИЛТЪР ===
    print("\n" + "=" * 60)
    print("🎤 VAD ФИЛТЪР (Voice Activity Detection):")
    print("  ✅ Премахва тишина и шум")
    print("  ✅ Подобрява качеството за разговори")
    print("  ⚠️  Може да отнеме малко повече време")
    
    vad_choice = input(f"\n➤ Включи VAD? (y/n) [{('y' if config.get('use_vad', True) else 'n')}]: ").strip().lower() or ('y' if config.get('use_vad', True) else 'n')
    use_vad = vad_choice == "y"
    config['use_vad'] = use_vad

    # === ТЕМПЕРАТУРА ===
    print("\n" + "=" * 60)
    print("🌡️  ТЕМПЕРАТУРА (креативност vs стабилност):")
    print("  0.0 - Максимална стабилност (препоръчано)")
    print("  0.2 - Малко разнообразие")
    print("  0.5 - Балансирано")
    print("  1.0 - Максимална креативност (може да има грешки)")
    
    temperature_input = input(f"\n➤ Температура [{config.get('temperature', 0.0)}]: ").strip()
    try:
        temperature = float(temperature_input) if temperature_input else config.get('temperature', 0.0)
        temperature = max(0.0, min(1.0, temperature))
    except ValueError:
            temperature = 0.0
            print("⚠️  Невалидна стойност, използва се 0.0")
    
    config['temperature'] = temperature

    # === ИЗХОДНИ ФОРМАТИ ===
    print("\n" + "=" * 60)
    print("📄 ИЗХОДНИ ФОРМАТИ:")
    print("  srt - SubRip (препоръчано)")
    print("  vtt - WebVTT")
    print("  ass - Advanced SubStation Alpha")
    print("  txt - Обикновен текст")
    
    formats_input = input("\n➤ Формати, разделени със запетая [srt,txt]: ").strip().lower() or "srt,txt"
    output_formats = [f.strip() for f in formats_input.split(",")]
    
    valid_formats = ["srt", "vtt", "ass", "txt"]
    output_formats = [f for f in output_formats if f in valid_formats]
    if not output_formats:
        output_formats = ["srt", "txt"]
    
    config['output_formats'] = output_formats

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

    # === ИЗБОР НА ФАЙЛОВЕ ===
    print("\n" + "=" * 60)
    print("📁 ИЗБОР НА ФАЙЛОВЕ:")
    
    if batch_mode:
        pattern = input("➤ Pattern (напр. *.mp3 или /път/*.wav): ").strip().strip('"').strip("'")
        files = find_batch_files(pattern)
        
        if not files:
            print("❌ Не намерени файлове по този pattern")
            input("\nEnter за изход...")
            return
        
        print(f"\n✅ Намерени {len(files)} файла(а)")
        for i, f in enumerate(files[:10], 1):
            print(f"   {i}. {os.path.basename(f)}")
        if len(files) > 10:
            print(f"   ... и още {len(files) - 10}")
        
        confirm = input("\nПотвърждавате ли обработката на тези файлове? (y/n) [y]: ").strip().lower() or "y"
        if confirm != "y":
            input("\nEnter за изход...")
            return
    else:
        file_path = input("➤ Път до аудио/видео: ").strip().strip('"').strip("'")
        is_valid, message = validate_file(file_path)
        if not is_valid:
            print(message)
            input("\nEnter за изход...")
            return
        
        files = [file_path]

    # === ОБРАБОТКА ===
    print("\n" + "=" * 60)
    print("⏳ ЗАПОЧВАНЕ НА ОБРАБОТКА...")
    print(f"   Моля, не затваряйте прозореца!")
    print("=" * 60 + "\n")

    results = {"total": len(files), "successful": 0, "failed": 0, "failed_files": []}
    
    try:
        for idx, file_path in enumerate(files, 1):
            print(f"\n[{idx}/{len(files)}] Обработка на файл...")
            success = process_file(file_path, model, config, output_formats)
            
            if success:
                results["successful"] += 1
            else:
                results["failed"] += 1
                results["failed_files"].append(os.path.basename(file_path))
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Програмата е спряна от потребителя")
        log_processing_results(results)
        sys.exit(0)
    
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

    # === ФИНАЛЕН РЕЗУЛТАТ ===
    print(f"\n{'='*60}")
    print("🎉 ОБРАБОТКА ЗАВЪРШЕНА!")
    print(f"{'='*60}")
    print(f"\n📊 Резултати:")
    print(f"   Общо файлове: {results['total']}")
    print(f"   Успешни: {results['successful']} ✅")
    print(f"   Неуспешни: {results['failed']} ❌")
    
    if results['failed_files']:
        print(f"\n⚠️  Неуспешни файлове:")
        for fname in results['failed_files']:
            print(f"   - {fname}")
    
    # Запазване на конфигурацията
    save_config(config)
    
    # Логване на резултатите
    log_processing_results(results)
    
    print("\n" + "=" * 60)
    input("✅ Натиснете Enter за изход...")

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