"""
Копирует актуальный датасет из каталога парсера в data/ (замороженный снимок) и пишет хеш.

Зачем: модели не должны молча менять результаты, если кто-то пересобрал данные. Снимок фиксирует
ровно те данные, на которых получены результаты; хеш попадает в run_info.json каждого запуска.
Запускается вручную и только тогда, когда осознанно обновляется версия данных.

Использование: python sync_data.py [путь_к_master_dataset_districts.csv]
Без аргумента ищет файл в соседней папке с парсером: ../<папка датасета>/output/.
"""

import datetime
import glob
import hashlib
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(ROOT, "data", "master_dataset_districts.csv")
NOTE = os.path.join(ROOT, "data", "SNAPSHOT.md")


def find_source() -> str:
    parent = os.path.dirname(ROOT)
    hits = glob.glob(os.path.join(parent, "*", "output", "master_dataset_districts.csv"))
    if len(hits) != 1:
        raise SystemExit(f"Укажите путь явно: найдено {len(hits)} кандидатов: {hits}")
    return hits[0]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else find_source()
    shutil.copyfile(src, DEST)
    digest = sha256(DEST)
    with open(DEST, encoding="utf-8") as f:
        rows = sum(1 for _ in f) - 1
    with open(NOTE, "w", encoding="utf-8") as f:
        f.write(
            "# Снимок датасета\n\n"
            "Файл `master_dataset_districts.csv` в этой папке — **замороженная копия** районного датасета "
            "из каталога парсера. Не редактировать вручную; обновляется только через `sync_data.py`.\n\n"
            f"- Дата снимка: {datetime.date.today().isoformat()}\n"
            f"- Источник: `{os.path.relpath(src, ROOT)}`\n"
            f"- Строк: {rows}\n"
            f"- SHA-256: `{digest}`\n\n"
            "## Условия использования\n\n"
            "Копия сделана только для исследовательских целей и не предназначена для передачи третьим лицам. "
            "Данные составлены из сторонних источников (stat.gov.kz, FAOSTAT, ERA5-Land, SoilGrids, OpenStreetMap), "
            "права на которые автору не принадлежат. Условия каждого источника и открытые вопросы (в частности, "
            "ODbL для столбцов `lat` и `lon`) описаны в `DATA_LICENSE.md` репозитория парсера. "
            "Использование «как есть», на свой риск.\n"
        )
    print(f"Снимок обновлён: {rows} строк, sha256={digest[:16]}...")


if __name__ == "__main__":
    main()
