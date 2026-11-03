#!/usr/bin/env bash
# Очередь 2: набор B (к моменту посева) и абляция блоков признаков на 35 фолдах (исключение года).
# Запуск: bash run_study2_queue.sh   (из каталога yield_models; готовые части пропускаются)
set -u
cd "$(dirname "$0")"
PY=./.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
FINAL=Ridge,KNN,SVR,MLP,ExtraTrees,LightGBM,XGBoost

$PY -u src/validation_study.py nested --name wheat_study35_B --features B --schemes loyo,random --models $FINAL --include $FINAL

ABL=Ridge,SVR,ExtraTrees,LightGBM
for SUB in climate+soil+coords climate+lags+coords soil+lags+coords climate soil+coords lags climate+soil; do
  NAME=wheat_abl35_$(echo $SUB | tr '+' '-')
  $PY -u src/validation_study.py nested --name $NAME --features $SUB --schemes loyo --models $ABL
done
echo "очередь 2 завершена"
