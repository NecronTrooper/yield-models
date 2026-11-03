#!/usr/bin/env bash
# Очередь (итоговый набор моделей после отбора): SVR, MLP, XGBoost на 35 фолдах, затем проверка вперёд для всех семи.
# Отобраны: Ridge, KNN, SVR, MLP, ExtraTrees, LightGBM, XGBoost (остальные дублируют их по ошибкам, см. docs/literature_methods_review.md).
# Запуск: bash run_study_queue.sh   (из каталога yield_models; готовые части пропускаются)
set -u
cd "$(dirname "$0")"
PY=./.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
NEW=SVR,MLP,XGBoost
FINAL=Ridge,KNN,SVR,MLP,ExtraTrees,LightGBM,XGBoost

$PY -u src/validation_study.py nested --name wheat_study35 --schemes loyo,loyo_purged --models $NEW --include $FINAL
$PY -u src/validation_study.py nested --name wheat_study35 --schemes random,spatial --models $NEW --include $FINAL
$PY -u src/forward.py --scope wheat --features A --name wheat_forward_A --models $FINAL
echo "очередь завершена"
