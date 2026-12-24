"""Read saved HTML tables from ML.ipynb without running the notebook."""

import html
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
SECTIONS = [
    (
        5,
        2,
        "Итерации",
        "Архивная сводка раздела 2. Задачи и выборки различаются. Для iter1–3 значения вписаны в код таблицы. Для iter7 и iter7_v2 приведена Accuracy типа из исходных отчётов. Для iter_full и iter7_full приведена Balanced Accuracy типа среди известных событий.",
    ),
    (
        2,
        1,
        "Разбиение",
        "Пересечения окон между обучением и валидацией на расширенной выборке.",
    ),
    (
        5,
        1,
        "Бейзлайны",
        "Результаты из раздела 2.1. RF использует 40 статистик каналов Wind. Пропуски в таблице означают отсутствие оценки.",
    ),
    (
        6,
        1,
        "Precision–Recall",
        "Сводка Average Precision из раздела 2.3. Модели оценивались в разных условиях.",
    ),
    (
        9,
        0,
        "Устойчивость",
        "Пять запусков базовой 1D-CNN с разными начальными значениями генератора.",
    ),
    (12, 2, "Ошибки", "Направления ошибок классификации базовой 1D-CNN."),
    (
        12,
        3,
        "Подтипы ICME",
        "Разбор ошибок базовой 1D-CNN на разметке Richardson–Cane.",
    ),
    (13, 2, "Примеры ошибок", "Десять уверенных ошибок 1D-CNN из раздела 4.2."),
    (
        16,
        0,
        "Объём обучения",
        "Качество 1D-CNN в зависимости от доли обучающих данных.",
    ),
    (
        19,
        1,
        "Аугментации",
        "Шесть конфигураций 1D-CNN. Сравнение на полном окне, раннем срезе и при потере канала SWE.",
    ),
    (
        22,
        2,
        "SolarDINO",
        "Линейная классификация по представлениям после предобучения на расширенном корпусе. Для сравнения приведена модель со случайными весами.",
    ),
]
MODELS = [
    "RF_Wind",
    "SimpleVanilla1DCNN",
    "iter1",
    "iter2",
    "iter3",
    "iter4",
    "iter5",
    "iter5_dinolike",
    "iter6",
    "iter7",
    "iter7_v2",
    "iter_full",
    "iter7_full",
]


def table(output):
    markup = "".join(output["data"]["text/html"])
    rows = []
    for line in re.findall(r"<tr\b[^>]*>(.*?)</tr>", markup, re.DOTALL):
        cells = [
            html.unescape(re.sub(r"<[^>]*>", "", x)).strip()
            for x in re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", line, re.DOTALL)
        ]
        rows.append(cells[1:])
    if len(rows) < 2 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Check notebook table structure")
    return rows[0], rows[1:]


def export():
    cells = json.loads((HERE.parent / "ML.ipynb").read_text())["cells"]
    chapters = []
    for i, j, title, note in SECTIONS:
        headers, rows = table(cells[i]["outputs"][j])
        if title == "Итерации":
            headers = ["Модель", "Показатель", "Значение", "Контекст", "Особенности"]
            report = HERE.parent / "models"
            original = json.loads(
                (
                    report / "iter7/reports/curriculum_waiting_times_results.json"
                ).read_text()
            )
            v2 = json.loads(
                (
                    report / "iter7_v2/reports/curriculum_6h_waiting_times_results.json"
                ).read_text()
            )
            type_accuracy = {
                "iter7": next(
                    r["structure_accuracy"] for r in original if r["m_minutes"] == 30
                ),
                "iter7_v2": next(
                    r["structure_accuracy"] for r in v2 if r["m_minutes"] == 0
                ),
            }
            cleaned = []
            for name, r in zip(MODELS, rows, strict=True):
                metric = (
                    "BA из сводки"
                    if name in {"iter1", "iter2", "iter3"}
                    else "BA трёх классов"
                )
                val = r[1]
                if name in type_accuracy:
                    metric = "Accuracy типа"
                    val = f"{type_accuracy[name]:.4f}"
                if name in {"iter_full", "iter7_full"}:
                    metric = "BA типа"
                context = {
                    "iter7": "+30 мин",
                    "iter7_v2": "0 мин",
                    "iter7_full": "+30 мин",
                }.get(name, r[5])
                cleaned.append(
                    [
                        name,
                        metric,
                        val,
                        context,
                        r[-1].split(":")[0].replace(" (0% leak)", ""),
                    ]
                )
            rows = cleaned
        elif title == "Precision–Recall":
            headers.pop(1)
            for row in rows:
                row.pop(1)
        elif title == "Разбиение":
            rows[1][0] = "Purged StratifiedGroupKFold"
        chapters.append(
            {"title": title, "note": note, "columns": headers, "rows": rows}
        )
    (HERE / "assets/ml_studies.json").write_text(
        json.dumps(
            {"models": MODELS, "sections": chapters}, ensure_ascii=False, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    export()
