#!/usr/bin/env bash
# Очередь длинных экспериментов: ждёт завершения wheat_B, затем запускает абляцию и проверку «вперёд по времени».
# Запуск: bash run_queue.sh   (из каталога yield_models; логи пишутся в results/<эксперимент>/run.log)
set -u
cd "$(dirname "$0")"
PY=./.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8

echo "жду завершения wheat_B..."
until grep -a -q "Готово" results/wheat_B/run.log 2>/dev/null; do sleep 30; done

mkdir -p results/wheat_ablation results/wheat_forward_A results/wheat_forward_B
$PY -u src/run_ablation.py --scope wheat --name wheat_ablation > results/wheat_ablation/run.log 2>&1
$PY -u src/forward.py --scope wheat --features A --name wheat_forward_A > results/wheat_forward_A/run.log 2>&1
$PY -u src/forward.py --scope wheat --features B --name wheat_forward_B --compare wheat_B > results/wheat_forward_B/run.log 2>&1
echo "очередь завершена"
