#!/usr/bin/env bash
set -e

echo "============================================================"
echo "    NSight Compute SRAM Residency Profiler for ds-jf"
echo "============================================================"

# Ensure NSight Compute is available
if ! command -v ncu &> /dev/null; then
    echo "Warning: 'ncu' command not found."
    echo "NSight Compute is required for hardware profiling."
    echo "Skipping profiling execution, but scripts are ready."
    exit 0
fi

OUTPUT_FILE="ncu_sram_profiling"
SCRIPT="scripts/profile_kernels.py"

# Key metrics for verifying SRAM residency:
# dram__bytes_read.sum: Total bytes read from HBM
# dram__bytes_write.sum: Total bytes written to HBM
# l1tex__t_bytes.sum: Total bytes accessed in L1/TMEM/SRAM
# lts__t_bytes.sum: Total bytes accessed in L2
# smsp__inst_executed.sum: Total instructions executed

METRICS="dram__bytes_read.sum,dram__bytes_write.sum,l1tex__t_bytes.sum,lts__t_bytes.sum"

echo "[1/3] Running NSight Compute to collect memory metrics..."
ncu \
    --metrics $METRICS \
    --target-processes all \
    --csv \
    --page raw \
    -o $OUTPUT_FILE \
    python $SCRIPT > ${OUTPUT_FILE}.csv

echo "[2/3] Analyzing SRAM vs HBM Residency..."
python3 -c "
import csv
import sys

def parse_ncu_csv(filename):
    try:
        kernels = []
        with open(filename, 'r') as f:
            reader = csv.reader(f)
            headers = []
            for row in reader:
                if not row or row[0].startswith('==') or not row[0]:
                    continue
                if row[0] == 'ID':
                    headers = row
                    continue
                if headers and len(row) == len(headers):
                    kernel_info = dict(zip(headers, row))
                    kernels.append(kernel_info)
        return kernels
    except FileNotFoundError:
        return []

kernels = parse_ncu_csv('${OUTPUT_FILE}.csv')
if not kernels:
    print('Error: Could not parse CSV or no kernels profiled.')
    sys.exit(0)

print('\n--- SRAM Residency Report ---')
for k in kernels:
    name = k.get('Kernel Name', 'Unknown')
    try:
        dram_read = float(k.get('dram__bytes_read.sum', 0))
        dram_write = float(k.get('dram__bytes_write.sum', 0))
        l1_bytes = float(k.get('l1tex__t_bytes.sum', 0))
        
        dram_total = dram_read + dram_write
        
        if dram_total > 0 and l1_bytes > 0:
            ratio = l1_bytes / dram_total
            residency_status = '✅ PASS' if ratio > 5.0 else '⚠️ WARN'
            print(f'{residency_status} | Kernel: {name[:40]}...')
            print(f'         | HBM Traffic: {dram_total / 1e6:.2f} MB')
            print(f'         | L1/SRAM Traffic: {l1_bytes / 1e6:.2f} MB')
            print(f'         | Ratio (SRAM/HBM): {ratio:.2f}x')
        else:
            print(f'ℹ️ INFO  | Kernel: {name[:40]}... (Missing metrics)')
    except ValueError:
        pass

print('-----------------------------\n')
"

echo "[3/3] Profiling complete."
echo "Results saved to: ${OUTPUT_FILE}.ncu-rep"
echo "Use 'ncu-ui' to open the detailed visual report."
