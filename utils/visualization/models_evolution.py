"""Визуализация схем моделей (iter1 - iter6_full) и дифференциальных сравнений."""
from __future__ import annotations

MODEL_DIFFS = {
    'iter1': {
        'name': '1D Baseline Transformer',
        'input': 'Сырые 1D временные ряды плазмы (10 каналов)',
        'architecture': 'Linear Embedding + Стандартный 1D Transformer Encoder',
        'diff': 'Базовая начальная реализация (Vanilla 1D-Transformer)',
    },
    'iter2': {
        'name': 'Multi-Scale Window Transformer',
        'input': '1D ряды с многомасштабным контекстом',
        'architecture': 'Transformer с разделением окон разной длины',
        'diff': 'Добавлено раздельное кодирование локального масштаба скачков и макро-тренда',
    },
    'iter3': {
        'name': 'Physics-Informed Haar Wavelets',
        'input': '1D ряды + 1-минутные скачки параметров Хаара',
        'architecture': 'Decoupled Router + эвристические пороги',
        'diff': 'Добавлены знаковые скачки (Signed Haar Jumps) для разделения волн FF vs FR',
    },
    'iter4': {
        'name': 'Dual-Stream Time-Frequency Transformer',
        'input': '1D ряды + 2D Log-Mel спектрограммы флуктуаций (B, V, Np)',
        'architecture': '1D-CNN + 2D-CNN + Cross-Attention Time-Frequency Fusion',
        'diff': 'Добавлен частотный Mel-поток для захвата турбулентного каскада Колмогорова',
    },
    'iter5': {
        'name': 'Top-Down Cascaded Cross-Attention (Текущий SOTA)',
        'input': '12 каналов (включая Tp/Texp и beta_p) + 2D Mel спектрограммы',
        'architecture': 'Иерархический каскад: Objectness Gate -> Structure (Cross-Attn) -> Subtype (Cross-Attn)',
        'diff': 'Добавлены физические инварианты Ричардсона-Кейна, нисходящий опрос токена h_obj и Focal Loss',
    },
    'iter6': {
        'name': 'SolarDINO Self-Supervised Distillation',
        'input': 'Непрерывные ряды + Multi-Crop аугментации (Global & Local crops)',
        'architecture': 'Student-Teacher параллельные трансформеры с EMA и динамическим центрированием',
        'diff': 'Добавлено обучение представлений без меток (Self-Distillation) для неразмеченных данных',
    },
    'iter7': {
        'name': 'Curriculum Post-Event Masking (Early Warning SOTA)',
        'input': 'Предыстория [-120 .. 0] мин + динамическое окно ожидания [0 .. +m] мин',
        'architecture': 'Dual-Stream Transformer с обучаемыми Mask-токенами и Curriculum расписанием',
        'diff': 'Ранняя детекция и классификация (CIR vs CME) уже через 0–30 минут после удара фронта',
    },
    'iter_full': {
        'name': 'Full-Taxonomy Solar Transformer',
        'input': 'Мультимодальный вход + полная иерархическая разметка всех подтипов',
        'architecture': 'Top-Down Cross-Attention с расширенной головой подтипов ICME (MC vs Non-MC, Sheath vs Sheathless)',
        'diff': 'Масштабирование до полной физической классификации ICME по Kilpua et al. 2017',
    }
}


def print_model_evolution_summary():
    """Выводит текстовую сводку эволюции архитектур от iter1 до iter_full."""
    print("=" * 75)
    print("  ЭВОЛЮЦИЯ АРХИТЕКТУРНЫХ РЕШЕНИЙ ПРОЕКТА (ITER1 -> ITER_FULL)")
    print("=" * 75)
    for k, v in MODEL_DIFFS.items():
        print(f"\n[{k.upper()}] - {v['name']}")
        print(f"  * Вход:       {v['input']}")
        print(f"  * Архитектура:{v['architecture']}")
        print(f"  * Прирост:    {v['diff']}")

