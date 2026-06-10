# ============================================================
# [0] 기본 설정
# ============================================================

import os
import re
import json
import shutil
import subprocess
import time
import math
import gc
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.io as sio

# ------------------------------------------------------------
# 실험 설정
# ------------------------------------------------------------

# 각 행렬당 측정 반복 횟수
RUNS = 500

# CUDA warm-up 횟수
WARMUP = 0

# 안정화 판단용 sliding window 길이
STABLE_WINDOW = 10

# 안정화 판단 기준: window 내부 CV가 이 값보다 작으면 안정화로 판단
# CV = 표준편차 / 평균
STABLE_CV_THRESHOLD = 0.03

# 전체 반복 실험 횟수
# 5~10번 반복하려면 5 또는 10으로 바꾸면 됨
EXPERIMENT_REPEATS = 5

# 매 반복마다 새 랜덤 행렬을 다시 만들지 여부
# True이면 repeat마다 uniform/banded/rmat이 새로 생성되어 매번 다른 행렬로 실험됨
GENERATE_NEW_MATRICES_EACH_REPEAT = True

# 생성한 .mtx 파일을 결과 zip 안에 같이 보관할지 여부
# 파일 크기가 매우 커지므로 보통 False 추천
# 결과 전달용으로는 summary.csv, all_runs_long_format.csv, xlsx, graphs만 zip에 넣는 것이 안전함
KEEP_GENERATED_MTX_FILES = False

# 결과 저장 폴더
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
BASE_DIR = Path("/content")
MTX_DIR = BASE_DIR / "mtxs"
RESULT_DIR = BASE_DIR / "spmv_research_results" / timestamp

RAW_DIR = RESULT_DIR / "raw_outputs"
CSV_DIR = RESULT_DIR / "per_matrix_csv"
GRAPH_DIR = RESULT_DIR / "graphs"
MANIFEST_DIR = RESULT_DIR / "matrix_manifest"

for d in [MTX_DIR, RESULT_DIR, RAW_DIR, CSV_DIR, GRAPH_DIR, MANIFEST_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print("결과 저장 폴더:", RESULT_DIR)
print("전체 반복 실험 횟수:", EXPERIMENT_REPEATS)
print("반복 1회당 행렬 수: 18개 예정")


#----------------------------------------------------------------------------------------------------------
# ============================================================
# [1] 행렬 생성 함수 및 실험 행렬 목록
#     - Drive에서 받지 않고, 실행할 때마다 새 .mtx를 생성함
# ============================================================

def generate_uniform_random(N, nnz):
    print(f"[*] 균일 무작위 행렬 생성 중... (N={N}, NNZ={nnz})")
    start = time.time()

    # 중복 좌표 제거를 고려해 목표 NNZ보다 조금 더 많이 생성
    oversample = int(nnz * 1.05)
    rows = np.random.randint(0, N, size=oversample, dtype=np.int64)
    cols = np.random.randint(0, N, size=oversample, dtype=np.int64)

    # N이 매우 크므로 int64 사용
    flat_indices = rows * np.int64(N) + cols
    unique_indices = np.unique(flat_indices)

    # 정렬 편향 방지를 위해 섞은 뒤 목표 nnz만큼 사용
    np.random.shuffle(unique_indices)

    if len(unique_indices) < nnz:
        print("  -> (경고) 중복이 많아 목표 NNZ보다 조금 적게 생성되었습니다.")
        actual_nnz = len(unique_indices)
    else:
        unique_indices = unique_indices[:nnz]
        actual_nnz = nnz

    final_rows = unique_indices // N
    final_cols = unique_indices % N

    data = np.ones(actual_nnz, dtype=np.float32)
    matrix = sp.coo_matrix((data, (final_rows, final_cols)), shape=(N, N)).tocsr()

    print(f"  -> 완료 (소요시간: {time.time() - start:.2f}초 / 실제 NNZ: {matrix.nnz})")
    return matrix


def generate_banded(N, nnz):
    print(f"[*] 밴드형 행렬 생성 중... (N={N}, 목표 NNZ={nnz})")
    start = time.time()

    # 2*half_band+1개 대각선이 생성되므로 목표 NNZ에 맞게 대각선 수 계산
    num_diagonals = max(1, int(nnz / N))
    half_band = num_diagonals // 2
    actual_num_diag = 2 * half_band + 1

    print(f"  -> 대각선 수: {actual_num_diag}개 / 예상 NNZ: ~{actual_num_diag * N}")

    diagonals, offsets = [], []
    for k in range(-half_band, half_band + 1):
        offsets.append(k)
        diagonals.append(np.random.rand(N - abs(k)).astype(np.float32))

    matrix = sp.diags(diagonals, offsets, shape=(N, N), format="csr", dtype=np.float32)

    print(f"  -> 완료 (소요시간: {time.time() - start:.2f}초 / 실제 NNZ: {matrix.nnz})")
    return matrix


def generate_rmat(N, nnz, chunk_size=2_000_000):
    print(f"[*] R-MAT 행렬 생성 중... (N={N}, NNZ={nnz})")
    start = time.time()

    scale = math.ceil(math.log2(N))
    a, b, c = 0.57, 0.19, 0.19

    rows_list, cols_list = [], []

    # 메모리 절약을 위해 chunk 단위로 생성
    for offset in range(0, nnz, chunk_size):
        current_chunk = min(chunk_size, nnz - offset)
        rand_vals = np.random.rand(scale, current_chunk)

        chunk_rows = np.zeros(current_chunk, dtype=np.int64)
        chunk_cols = np.zeros(current_chunk, dtype=np.int64)

        for step in range(scale):
            bit = 1 << (scale - step - 1)
            r = rand_vals[step]

            chunk_rows += (r > (a + b)) * bit
            chunk_cols += (((r > a) & (r <= (a + b))) | (r > (a + b + c))) * bit

        rows_list.append(chunk_rows)
        cols_list.append(chunk_cols)

        del rand_vals, chunk_rows, chunk_cols
        gc.collect()

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)

    valid_mask = (rows < N) & (cols < N)

    # COO -> CSR 변환 시 중복 좌표는 값이 합산되므로 1로 다시 정규화
    matrix = sp.coo_matrix(
        (np.ones(np.sum(valid_mask), dtype=np.float32), (rows[valid_mask], cols[valid_mask])),
        shape=(N, N)
    ).tocsr()

    matrix.data[:] = 1.0

    print(f"  -> 완료 (소요시간: {time.time() - start:.2f}초 / 실제 NNZ: {matrix.nnz})")

    del rows_list, cols_list, rows, cols, valid_mask
    gc.collect()

    return matrix


# 과제연구_연습에 있던 6개 크기 조건
# 각 조건마다 uniform, banded, rmat 3종 생성 → 반복 1회당 총 18개
MATRIX_CONFIGS = [
    {"config_id": 1, "N": 131072,  "NNZ": 2097152,  "note": "small_cache_possible"},
    {"config_id": 2, "N": 524288,  "NNZ": 8388608,  "note": "medium"},
    {"config_id": 3, "N": 1048576, "NNZ": 16777216, "note": "graph500_like"},
    {"config_id": 4, "N": 1048576, "NNZ": 33554432, "note": "double_density"},
    {"config_id": 5, "N": 2097152, "NNZ": 33554432, "note": "large"},
    {"config_id": 6, "N": 4194304, "NNZ": 67108864, "note": "very_large"},
]

MATRIX_TYPES = ["uniform", "banded", "rmat"]


def build_matrix(matrix_type, N, NNZ):
    if matrix_type == "uniform":
        return generate_uniform_random(N, NNZ)
    elif matrix_type == "banded":
        return generate_banded(N, NNZ)
    elif matrix_type == "rmat":
        return generate_rmat(N, NNZ)
    else:
        raise ValueError(f"알 수 없는 matrix_type: {matrix_type}")


def write_generated_matrix(repeat_id, matrix_type, N, NNZ, output_dir):
    """
    행렬 1개를 새로 생성해서 .mtx로 저장하고 경로를 반환한다.
    시드를 고정하지 않으므로, 매번 실행할 때마다 다른 행렬이 생성된다.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"rep{repeat_id:02d}_{matrix_type}_N{N}_NNZ{NNZ}.mtx"
    mtx_path = output_dir / filename

    matrix = build_matrix(matrix_type, N, NNZ)
    actual_nnz = matrix.nnz

    sio.mmwrite(str(mtx_path), matrix)

    del matrix
    gc.collect()

    return mtx_path, actual_nnz


print("행렬 생성 함수 준비 완료")
print(f"반복 1회당 행렬 수: {len(MATRIX_CONFIGS) * len(MATRIX_TYPES)}개")


#----------------------------------------------------------------------------------------------------------
# ============================================================
# [2] CUDA SpMV 벤치마크 코드 작성
# ============================================================

cuda_code = r'''
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = call;                                               \
        if (err != cudaSuccess) {                                             \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)           \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

struct COOEntry {
    int row;
    int col;
    float val;
};

__global__ void spmv_csr_kernel(
    int n_rows,
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float* __restrict__ x,
    float* __restrict__ y
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n_rows) {
        float sum = 0.0f;
        int start = row_ptr[row];
        int end = row_ptr[row + 1];

        for (int j = start; j < end; j++) {
            sum += vals[j] * x[col_idx[j]];
        }

        y[row] = sum;
    }
}

static inline std::string lower_str(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    return s;
}

bool read_matrix_market(
    const std::string& filename,
    int& n_rows,
    int& n_cols,
    std::vector<COOEntry>& entries
) {
    std::ifstream fin(filename);
    if (!fin.is_open()) {
        std::cerr << "파일을 열 수 없습니다: " << filename << std::endl;
        return false;
    }

    std::string line;
    bool is_pattern = false;
    bool is_symmetric = false;

    // 첫 줄 banner 읽기
    if (!std::getline(fin, line)) {
        std::cerr << "빈 파일입니다." << std::endl;
        return false;
    }

    std::string banner = lower_str(line);

    if (banner.find("pattern") != std::string::npos) {
        is_pattern = true;
    }

    if (banner.find("symmetric") != std::string::npos) {
        is_symmetric = true;
    }

    // 주석 skip
    while (std::getline(fin, line)) {
        if (line.size() == 0) continue;
        if (line[0] != '%') break;
    }

    std::stringstream ss(line);
    int declared_nnz;
    ss >> n_rows >> n_cols >> declared_nnz;

    if (n_rows <= 0 || n_cols <= 0 || declared_nnz <= 0) {
        std::cerr << "Matrix Market 크기 정보를 읽지 못했습니다." << std::endl;
        return false;
    }

    entries.clear();
    entries.reserve(is_symmetric ? declared_nnz * 2 : declared_nnz);

    int r, c;
    double v;

    while (std::getline(fin, line)) {
        if (line.size() == 0) continue;
        if (line[0] == '%') continue;

        std::stringstream ls(line);

        if (is_pattern) {
            ls >> r >> c;
            v = 1.0;
        } else {
            ls >> r >> c >> v;
        }

        // Matrix Market은 1-based index
        r -= 1;
        c -= 1;

        if (r < 0 || r >= n_rows || c < 0 || c >= n_cols) {
            continue;
        }

        entries.push_back({r, c, static_cast<float>(v)});

        if (is_symmetric && r != c) {
            entries.push_back({c, r, static_cast<float>(v)});
        }
    }

    return true;
}

void coo_to_csr(
    int n_rows,
    std::vector<COOEntry>& entries,
    std::vector<int>& row_ptr,
    std::vector<int>& col_idx,
    std::vector<float>& vals
) {
    std::sort(entries.begin(), entries.end(),
        [](const COOEntry& a, const COOEntry& b) {
            if (a.row != b.row) return a.row < b.row;
            return a.col < b.col;
        }
    );

    int nnz = static_cast<int>(entries.size());

    row_ptr.assign(n_rows + 1, 0);
    col_idx.resize(nnz);
    vals.resize(nnz);

    for (const auto& e : entries) {
        row_ptr[e.row + 1]++;
    }

    for (int i = 0; i < n_rows; i++) {
        row_ptr[i + 1] += row_ptr[i];
    }

    for (int i = 0; i < nnz; i++) {
        col_idx[i] = entries[i].col;
        vals[i] = entries[i].val;
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "사용법: ./spmv_bench matrix.mtx runs warmup" << std::endl;
        return 1;
    }

    std::string filename = argv[1];
    int runs = std::stoi(argv[2]);
    int warmup = std::stoi(argv[3]);

    int n_rows, n_cols;
    std::vector<COOEntry> entries;

    auto read_start = std::chrono::high_resolution_clock::now();

    bool ok = read_matrix_market(filename, n_rows, n_cols, entries);
    if (!ok) return 1;

    std::vector<int> h_row_ptr;
    std::vector<int> h_col_idx;
    std::vector<float> h_vals;

    coo_to_csr(n_rows, entries, h_row_ptr, h_col_idx, h_vals);

    auto read_end = std::chrono::high_resolution_clock::now();
    double load_convert_ms =
        std::chrono::duration<double, std::milli>(read_end - read_start).count();

    int nnz = static_cast<int>(h_vals.size());

    std::cout << "[INFO] matrix: " << filename << std::endl;
    std::cout << "[INFO] rows: " << n_rows << std::endl;
    std::cout << "[INFO] cols: " << n_cols << std::endl;
    std::cout << "[INFO] nnz: " << nnz << std::endl;
    std::cout << "[INFO] load_convert_ms: " << load_convert_ms << std::endl;

    int* d_row_ptr = nullptr;
    int* d_col_idx = nullptr;
    float* d_vals = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;

    CUDA_CHECK(cudaMalloc(&d_row_ptr, sizeof(int) * (n_rows + 1)));
    CUDA_CHECK(cudaMalloc(&d_col_idx, sizeof(int) * nnz));
    CUDA_CHECK(cudaMalloc(&d_vals, sizeof(float) * nnz));
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(float) * n_cols));
    CUDA_CHECK(cudaMalloc(&d_y, sizeof(float) * n_rows));

    std::vector<float> h_x(n_cols, 1.0f);

    CUDA_CHECK(cudaMemcpy(d_row_ptr, h_row_ptr.data(), sizeof(int) * (n_rows + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_idx, h_col_idx.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vals, h_vals.data(), sizeof(float) * nnz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), sizeof(float) * n_cols, cudaMemcpyHostToDevice));

    int block = 256;
    int grid = (n_rows + block - 1) / block;

    // warm-up
    for (int i = 0; i < warmup; i++) {
        spmv_csr_kernel<<<grid, block>>>(n_rows, d_row_ptr, d_col_idx, d_vals, d_x, d_y);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 1; i <= runs; i++) {
        CUDA_CHECK(cudaEventRecord(start));

        spmv_csr_kernel<<<grid, block>>>(n_rows, d_row_ptr, d_col_idx, d_vals, d_x, d_y);

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

        std::cout << "[ " << i << " 회차] 실행 시간: " << ms << " ms" << std::endl;
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_row_ptr));
    CUDA_CHECK(cudaFree(d_col_idx));
    CUDA_CHECK(cudaFree(d_vals));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));

    return 0;
}
'''

with open("/content/spmv_bench.cu", "w") as f:
    f.write(cuda_code)

print("CUDA 코드 저장 완료: /content/spmv_bench.cu")
#----------------------------------------------------------------------------------------------------------
# ============================================================
# [3] CUDA 코드 컴파일
# ============================================================

compile_cmd = [
    "nvcc",
    "-O3",
    "-std=c++17",
    "/content/spmv_bench.cu",
    "-o",
    "/content/spmv_bench"
]

print("[*] 컴파일 중...")
result = subprocess.run(
    compile_cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True
)

print(result.stdout)
print(result.stderr)

if result.returncode != 0:
    raise RuntimeError("CUDA 컴파일 실패")

print("[*] 컴파일 완료")
#----------------------------------------------------------------------------------------------------------
# ============================================================
# [4] 실행 결과 파싱 함수 및 안정화 지점 계산 함수
# ============================================================

def parse_spmv_output(text):
    """
    CUDA 출력에서 회차별 실행시간을 추출한다.
    예:
    [ 1 회차] 실행 시간: 0.12345 ms
    """
    pattern = r"\[\s*(\d+)\s*회차\]\s*실행 시간:\s*([\d.]+)\s*ms"
    matches = re.findall(pattern, text)

    rows = []
    for it, ms in matches:
        rows.append({
            "iteration": int(it),
            "runtime_ms": float(ms)
        })

    return pd.DataFrame(rows)


def parse_info_output(text):
    """
    CUDA 출력의 [INFO] 정보 추출
    """
    info = {}

    patterns = {
        "rows": r"\[INFO\]\s*rows:\s*(\d+)",
        "cols": r"\[INFO\]\s*cols:\s*(\d+)",
        "nnz": r"\[INFO\]\s*nnz:\s*(\d+)",
        "load_convert_ms": r"\[INFO\]\s*load_convert_ms:\s*([\d.]+)"
    }

    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            if key == "load_convert_ms":
                info[key] = float(m.group(1))
            else:
                info[key] = int(m.group(1))

    return info


def find_stabilization_iteration(df, window=10, cv_threshold=0.03):
    """
    기존 sliding window 방식 안정화 지점 추정.
    window 안의 CV가 threshold보다 처음 작아지는 구간의 중앙 iteration을 반환한다.

    이 방식은 초반에 일시적으로 안정한 구간을 안정화 시점으로 오판할 수 있으므로,
    아래 find_baseline_shifts 함수와 함께 해석해야 한다.
    """
    times = df["runtime_ms"].values
    iterations = df["iteration"].values

    if len(times) < window:
        return None

    for i in range(0, len(times) - window + 1):
        segment = times[i:i+window]
        mean = np.mean(segment)
        std = np.std(segment, ddof=1)

        if mean == 0:
            continue

        cv = std / mean

        if cv <= cv_threshold:
            center_idx = i + window // 2
            return int(iterations[center_idx])

    return None


def find_baseline_shifts(
    df,
    matrix_name=None,
    window=20,
    shift_threshold=0.01,
    final_cv_threshold=0.03,
    existing_stable_iteration=None
):
    """
    기준선 변화율 D_i를 이용해 실행 시간의 평균 수준 변화 여부를 분석한다.

    D_i = |mu_after - mu_before| / mu_before

    - mu_before: 기준점 i 앞쪽 window개 실행 시간 평균
    - mu_after : 기준점 i 뒤쪽 window개 실행 시간 평균
    - D_i      : 기준점 전후 평균 실행 시간의 상대 변화율

    논문 해석용 핵심:
    - baseline_shift_count가 크면 기준선 전이가 자주 발생한 행렬
    - max_baseline_shift_rate가 크면 특정 시점에서 실행 시간 수준이 크게 바뀐 행렬
    - final_cv가 작고 전체 cv가 크면 초기/중간 전이는 컸지만 최종 안정 구간은 재현성이 좋은 행렬
    - whole_to_final_mean_diff_rate가 크면 전체 평균이 최종 안정 성능을 잘 대표하지 못하는 행렬
    """

    if matrix_name is None:
        if "matrix" in df.columns and len(df) > 0:
            matrix_name = str(df["matrix"].iloc[0])
        else:
            matrix_name = "unknown_matrix"

    times = df["runtime_ms"].to_numpy(dtype=float)
    iterations = df["iteration"].to_numpy(dtype=int)

    n = len(times)

    # 기본 반환값
    empty_shift_df = pd.DataFrame(columns=[
        "matrix",
        "iteration",
        "mu_before",
        "mu_after",
        "baseline_shift_rate",
        "shift_candidate",
        "shift_direction"
    ])

    if n < 2 * window:
        mean_ms = np.mean(times) if n > 0 else np.nan
        std_ms = np.std(times, ddof=1) if n > 1 else np.nan
        cv = std_ms / mean_ms if mean_ms and mean_ms != 0 else np.nan

        metrics = {
            "baseline_shift_count": 0,
            "max_baseline_shift_rate": np.nan,
            "max_baseline_shift_iteration": np.nan,
            "last_baseline_shift_iteration": np.nan,
            "mean_before_max_shift_ms": np.nan,
            "mean_after_max_shift_ms": np.nan,
            "max_shift_direction": "none",
            "final_stable_start_iteration": iterations[0] if n > 0 else np.nan,
            "final_mean_ms": mean_ms,
            "final_std_ms": std_ms,
            "final_cv": cv,
            "whole_to_final_mean_diff_rate": 0.0,
            "stability_type": "not_enough_data"
        }

        return metrics, empty_shift_df

    shift_rows = []

    # 기준점 pos를 중심으로 앞 window, 뒤 window 비교
    # before: [pos-window, pos)
    # after : [pos, pos+window)
    for pos in range(window, n - window + 1):
        before = times[pos-window:pos]
        after = times[pos:pos+window]

        mu_before = np.mean(before)
        mu_after = np.mean(after)

        if mu_before == 0:
            D_i = np.nan
        else:
            D_i = abs(mu_after - mu_before) / mu_before

        if np.isnan(D_i):
            shift_candidate = False
        else:
            shift_candidate = D_i >= shift_threshold

        if mu_after < mu_before:
            direction = "decrease"
        elif mu_after > mu_before:
            direction = "increase"
        else:
            direction = "same"

        shift_rows.append({
            "matrix": matrix_name,
            "iteration": int(iterations[pos]),
            "mu_before": mu_before,
            "mu_after": mu_after,
            "baseline_shift_rate": D_i,
            "shift_candidate": shift_candidate,
            "shift_direction": direction
        })

    shift_df = pd.DataFrame(shift_rows)

    candidate_df = shift_df[shift_df["shift_candidate"] == True].copy()

    baseline_shift_count = len(candidate_df)

    # 전체 D_i 중 최댓값
    if shift_df["baseline_shift_rate"].notna().any():
        max_idx = shift_df["baseline_shift_rate"].idxmax()
        max_row = shift_df.loc[max_idx]

        max_baseline_shift_rate = float(max_row["baseline_shift_rate"])
        max_baseline_shift_iteration = int(max_row["iteration"])
        mean_before_max_shift_ms = float(max_row["mu_before"])
        mean_after_max_shift_ms = float(max_row["mu_after"])
        max_shift_direction = str(max_row["shift_direction"])
    else:
        max_baseline_shift_rate = np.nan
        max_baseline_shift_iteration = np.nan
        mean_before_max_shift_ms = np.nan
        mean_after_max_shift_ms = np.nan
        max_shift_direction = "none"

    # 마지막 기준선 변화 후보
    if baseline_shift_count > 0:
        last_baseline_shift_iteration = int(candidate_df["iteration"].iloc[-1])
        final_stable_start_iteration = last_baseline_shift_iteration
    else:
        last_baseline_shift_iteration = np.nan

        if existing_stable_iteration is not None:
            final_stable_start_iteration = existing_stable_iteration
        else:
            final_stable_start_iteration = int(iterations[0])

    # 최종 안정 구간: final_stable_start_iteration 이후
    final_df = df[df["iteration"] >= final_stable_start_iteration].copy()

    # 너무 뒤에서 잡혀서 구간이 너무 짧으면 마지막 window개라도 사용
    if len(final_df) < window and len(df) >= window:
        final_df = df.iloc[-window:].copy()
        final_stable_start_iteration = int(final_df["iteration"].iloc[0])

    final_mean_ms = final_df["runtime_ms"].mean()
    final_std_ms = final_df["runtime_ms"].std(ddof=1)
    final_cv = final_std_ms / final_mean_ms if final_mean_ms != 0 else np.nan

    whole_mean_ms = df["runtime_ms"].mean()
    whole_std_ms = df["runtime_ms"].std(ddof=1)
    whole_cv = whole_std_ms / whole_mean_ms if whole_mean_ms != 0 else np.nan

    whole_to_final_mean_diff_rate = (
        abs(final_mean_ms - whole_mean_ms) / whole_mean_ms
        if whole_mean_ms != 0 else np.nan
    )

    # 초반 안정 여부 확인
    initial_window = df["runtime_ms"].iloc[:window]
    initial_mean = initial_window.mean()
    initial_std = initial_window.std(ddof=1)
    initial_cv = initial_std / initial_mean if initial_mean != 0 else np.nan

    initial_is_stable = (
        not np.isnan(initial_cv)
        and initial_cv <= final_cv_threshold
    )

    # 안정화 유형 분류
    if not np.isnan(final_cv) and final_cv > final_cv_threshold:
        stability_type = "unstable"
    elif baseline_shift_count == 0:
        stability_type = "initial_overhead_only"
    elif initial_is_stable and baseline_shift_count > 0:
        stability_type = "initially_stable_but_shifted"
    elif max_shift_direction == "decrease":
        stability_type = "stepwise_decrease"
    elif max_shift_direction == "increase":
        stability_type = "stepwise_increase"
    else:
        stability_type = "unclear"

    metrics = {
        "baseline_shift_count": baseline_shift_count,
        "max_baseline_shift_rate": max_baseline_shift_rate,
        "max_baseline_shift_iteration": max_baseline_shift_iteration,
        "last_baseline_shift_iteration": last_baseline_shift_iteration,
        "mean_before_max_shift_ms": mean_before_max_shift_ms,
        "mean_after_max_shift_ms": mean_after_max_shift_ms,
        "max_shift_direction": max_shift_direction,
        "final_stable_start_iteration": final_stable_start_iteration,
        "final_mean_ms": final_mean_ms,
        "final_std_ms": final_std_ms,
        "final_cv": final_cv,
        "whole_to_final_mean_diff_rate": whole_to_final_mean_diff_rate,
        "stability_type": stability_type
    }

    return metrics, shift_df


def safe_filename(name):
    """
    파일 이름에 쓰기 어려운 문자를 정리
    """
    name = Path(name).stem
    return re.sub(r"[^a-zA-Z0-9가-힣_\-\.]+", "_", name)
#----------------------------------------------------------------------------------------------------------
# ============================================================
# [5] 반복 실험 자동 실행
#     - repeat마다 행렬 18개를 새로 생성
#     - 행렬 1개 생성 → 바로 CUDA 실행 → 필요 없으면 .mtx 삭제
#     - 0번째 측정값, 즉 첫 번째 측정 데이터 제외
#     - 기준선 변화율 D_i 분석 추가
# ============================================================

all_run_dfs = []
summary_rows = []
manifest_rows = []

# 첫 번째 측정값 제거 여부
DROP_FIRST_MEASUREMENT = True

# 기준선 변화율 분석 설정
BASELINE_WINDOW = 20
BASELINE_SHIFT_THRESHOLD = 0.01      # 1%
FINAL_CV_THRESHOLD = STABLE_CV_THRESHOLD


def run_one_matrix(mtx_path, repeat_id, config_id, matrix_type, target_N, target_NNZ, generated_actual_nnz=None):
    matrix_name = safe_filename(Path(mtx_path).name)

    print("=" * 80)
    print(f"[repeat {repeat_id}/{EXPERIMENT_REPEATS}] 실행 중: {Path(mtx_path).name}")
    print("=" * 80)

    cmd = [
        "/content/spmv_bench",
        str(mtx_path),
        str(RUNS),
        str(WARMUP)
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    output_text = result.stdout + "\n" + result.stderr

    # raw output 저장
    raw_output_path = RAW_DIR / f"{matrix_name}_raw_output.txt"
    with open(raw_output_path, "w", encoding="utf-8") as f:
        f.write(output_text)

    if result.returncode != 0:
        print("[!] 실행 실패:", Path(mtx_path).name)
        print(output_text[-1000:])

        summary_rows.append({
            "repeat_id": repeat_id,
            "config_id": config_id,
            "matrix_type": matrix_type,
            "matrix": matrix_name,
            "status": "failed",
            "target_N": target_N,
            "target_NNZ": target_NNZ,
            "generated_actual_nnz": generated_actual_nnz,
            "rows": None,
            "cols": None,
            "nnz": None,
            "runs": RUNS,
            "warmup": WARMUP,
            "drop_first_measurement": DROP_FIRST_MEASUREMENT,
            "used_measurements": None,
            "removed_measurements": None,
            "load_convert_ms": None,
            "mean_ms": None,
            "std_ms": None,
            "cv": None,
            "min_ms": None,
            "max_ms": None,
            "median_ms": None,
            "stable_iteration": None,

            "baseline_shift_count": None,
            "max_baseline_shift_rate": None,
            "max_baseline_shift_iteration": None,
            "last_baseline_shift_iteration": None,
            "mean_before_max_shift_ms": None,
            "mean_after_max_shift_ms": None,
            "max_shift_direction": None,
            "final_stable_start_iteration": None,
            "final_mean_ms": None,
            "final_std_ms": None,
            "final_cv": None,
            "whole_to_final_mean_diff_rate": None,
            "stability_type": None,

            "csv_file": None,
            "baseline_shift_csv_file": None,
            "graph_file": None,
            "raw_output_file": str(raw_output_path)
        })
        return

    info = parse_info_output(output_text)
    df_raw = parse_spmv_output(output_text)

    if df_raw.empty:
        print("[!] 실행 시간 파싱 실패:", Path(mtx_path).name)
        print(output_text[-1000:])

        summary_rows.append({
            "repeat_id": repeat_id,
            "config_id": config_id,
            "matrix_type": matrix_type,
            "matrix": matrix_name,
            "status": "parse_failed",
            "target_N": target_N,
            "target_NNZ": target_NNZ,
            "generated_actual_nnz": generated_actual_nnz,
            "rows": info.get("rows"),
            "cols": info.get("cols"),
            "nnz": info.get("nnz"),
            "runs": RUNS,
            "warmup": WARMUP,
            "drop_first_measurement": DROP_FIRST_MEASUREMENT,
            "used_measurements": None,
            "removed_measurements": None,
            "load_convert_ms": info.get("load_convert_ms"),
            "mean_ms": None,
            "std_ms": None,
            "cv": None,
            "min_ms": None,
            "max_ms": None,
            "median_ms": None,
            "stable_iteration": None,

            "baseline_shift_count": None,
            "max_baseline_shift_rate": None,
            "max_baseline_shift_iteration": None,
            "last_baseline_shift_iteration": None,
            "mean_before_max_shift_ms": None,
            "mean_after_max_shift_ms": None,
            "max_shift_direction": None,
            "final_stable_start_iteration": None,
            "final_mean_ms": None,
            "final_std_ms": None,
            "final_cv": None,
            "whole_to_final_mean_diff_rate": None,
            "stability_type": None,

            "csv_file": None,
            "baseline_shift_csv_file": None,
            "graph_file": None,
            "raw_output_file": str(raw_output_path)
        })
        return

    # ------------------------------------------------------------
    # 첫 번째 측정값 제거
    # ------------------------------------------------------------
    if DROP_FIRST_MEASUREMENT and len(df_raw) > 1:
        df = df_raw.iloc[1:].copy()
        df = df.reset_index(drop=True)
    else:
        df = df_raw.copy()

    df.insert(0, "matrix", matrix_name)
    df.insert(0, "matrix_type", matrix_type)
    df.insert(0, "config_id", config_id)
    df.insert(0, "repeat_id", repeat_id)

    df["target_N"] = target_N
    df["target_NNZ"] = target_NNZ
    df["generated_actual_nnz"] = generated_actual_nnz
    df["rows"] = info.get("rows")
    df["cols"] = info.get("cols")
    df["nnz"] = info.get("nnz")

    # 개별 회차 CSV 저장
    csv_path = CSV_DIR / f"{matrix_name}_runs.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------
    # 기본 통계 계산
    # ------------------------------------------------------------
    mean_ms = df["runtime_ms"].mean()
    std_ms = df["runtime_ms"].std(ddof=1)
    cv = std_ms / mean_ms if mean_ms != 0 else np.nan
    min_ms = df["runtime_ms"].min()
    max_ms = df["runtime_ms"].max()
    median_ms = df["runtime_ms"].median()

    # ------------------------------------------------------------
    # 기존 CV 기반 안정화 시점
    # ------------------------------------------------------------
    stable_iteration = find_stabilization_iteration(
        df,
        window=STABLE_WINDOW,
        cv_threshold=STABLE_CV_THRESHOLD
    )

    # ------------------------------------------------------------
    # 새 기준선 변화율 D_i 기반 분석
    # ------------------------------------------------------------
    baseline_metrics, baseline_shift_df = find_baseline_shifts(
        df,
        matrix_name=matrix_name,
        window=BASELINE_WINDOW,
        shift_threshold=BASELINE_SHIFT_THRESHOLD,
        final_cv_threshold=FINAL_CV_THRESHOLD,
        existing_stable_iteration=stable_iteration
    )

    # 행렬별 기준선 변화율 분석 CSV 저장
    baseline_csv_path = CSV_DIR / f"{matrix_name}_baseline_shift_analysis.csv"
    baseline_shift_df.to_csv(baseline_csv_path, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------
    # 그래프 저장
    # ------------------------------------------------------------
    plt.figure(figsize=(10, 5))

    plt.plot(
        df["iteration"],
        df["runtime_ms"],
        marker="o",
        linewidth=1,
        markersize=3,
        label="Runtime"
    )

    plt.xlabel("Iteration")
    plt.ylabel("Runtime (ms)")
    plt.title(f"SpMV Runtime per Iteration\n{matrix_name}")

    plt.grid(True, alpha=0.3)

    # 전체 평균선
    plt.axhline(
        mean_ms,
        linestyle="--",
        linewidth=1,
        label=f"Whole Mean = {mean_ms:.4f} ms"
    )

    # 최종 안정 구간 평균선
    final_mean_ms = baseline_metrics.get("final_mean_ms")
    if final_mean_ms is not None and not pd.isna(final_mean_ms):
        plt.axhline(
            final_mean_ms,
            linestyle="-.",
            linewidth=1.2,
            label=f"Final Mean = {final_mean_ms:.4f} ms"
        )

    # 기존 CV 기반 안정화 지점 표시
    if stable_iteration is not None and not pd.isna(stable_iteration):
        plt.axvline(
            stable_iteration,
            linestyle=":",
            linewidth=1.5,
            label=f"CV Stable ≈ {stable_iteration}"
        )

    # 마지막 기준선 변화 지점 표시
    last_shift = baseline_metrics.get("last_baseline_shift_iteration")
    if last_shift is not None and not pd.isna(last_shift):
        plt.axvline(
            last_shift,
            linestyle="--",
            linewidth=1.5,
            label=f"Last Baseline Shift ≈ {int(last_shift)}"
        )

    # 최대 기준선 변화 지점 표시
    max_shift_iter = baseline_metrics.get("max_baseline_shift_iteration")
    if max_shift_iter is not None and not pd.isna(max_shift_iter):
        plt.axvline(
            max_shift_iter,
            linestyle="-",
            linewidth=1.0,
            alpha=0.7,
            label=f"Max Shift ≈ {int(max_shift_iter)}"
        )

    plt.legend()
    plt.tight_layout()

    graph_path = GRAPH_DIR / f"{matrix_name}_runtime_graph.png"
    plt.savefig(graph_path, dpi=200)
    plt.show()
    plt.close()

    # ------------------------------------------------------------
    # summary에 저장
    # ------------------------------------------------------------
    row = {
        "repeat_id": repeat_id,
        "config_id": config_id,
        "matrix_type": matrix_type,
        "matrix": matrix_name,
        "status": "success",
        "target_N": target_N,
        "target_NNZ": target_NNZ,
        "generated_actual_nnz": generated_actual_nnz,
        "rows": info.get("rows"),
        "cols": info.get("cols"),
        "nnz": info.get("nnz"),
        "runs": RUNS,
        "warmup": WARMUP,
        "drop_first_measurement": DROP_FIRST_MEASUREMENT,
        "used_measurements": len(df),
        "removed_measurements": len(df_raw) - len(df),
        "load_convert_ms": info.get("load_convert_ms"),
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "cv": cv,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "median_ms": median_ms,
        "stable_iteration": stable_iteration,
        "csv_file": str(csv_path),
        "baseline_shift_csv_file": str(baseline_csv_path),
        "graph_file": str(graph_path),
        "raw_output_file": str(raw_output_path)
    }

    # 기준선 변화율 지표 추가
    row.update(baseline_metrics)

    summary_rows.append(row)
    all_run_dfs.append(df)

    # ------------------------------------------------------------
    # 콘솔 요약 출력
    # ------------------------------------------------------------
    print(f"[요약] {matrix_name}")
    print(f" - mean_ms: {mean_ms:.6f}")
    print(f" - cv: {cv:.6f}")
    print(f" - stable_iteration 기존 CV 방식: {stable_iteration}")
    print(f" - baseline_shift_count: {baseline_metrics['baseline_shift_count']}")
    print(f" - max_baseline_shift_rate: {baseline_metrics['max_baseline_shift_rate']}")
    print(f" - last_baseline_shift_iteration: {baseline_metrics['last_baseline_shift_iteration']}")
    print(f" - final_mean_ms: {baseline_metrics['final_mean_ms']}")
    print(f" - final_cv: {baseline_metrics['final_cv']}")
    print(f" - stability_type: {baseline_metrics['stability_type']}")
    print()


# ------------------------------------------------------------
# 전체 반복 실험 시작
# ------------------------------------------------------------
total_matrices_per_repeat = len(MATRIX_CONFIGS) * len(MATRIX_TYPES)
total_expected = EXPERIMENT_REPEATS * total_matrices_per_repeat

print(f"[*] 전체 반복 실험 시작")
print(f" - repeat 수: {EXPERIMENT_REPEATS}")
print(f" - repeat 1회당 행렬 수: {total_matrices_per_repeat}")
print(f" - 전체 실행 행렬 수: {total_expected}")
print(f" - 행렬당 측정 횟수: {RUNS}")
print()

# 혹시 이전에 남은 mtx가 있으면 제거
if MTX_DIR.exists():
    shutil.rmtree(MTX_DIR)
MTX_DIR.mkdir(parents=True, exist_ok=True)

matrix_counter = 0

for repeat_id in range(1, EXPERIMENT_REPEATS + 1):
    print("\n" + "#" * 90)
    print(f"# REPEAT {repeat_id}/{EXPERIMENT_REPEATS}")
    print("#" * 90)

    repeat_dir = MTX_DIR / f"repeat_{repeat_id:02d}"
    repeat_dir.mkdir(parents=True, exist_ok=True)

    for cfg in MATRIX_CONFIGS:
        config_id = cfg["config_id"]
        target_N = cfg["N"]
        target_NNZ = cfg["NNZ"]

        for matrix_type in MATRIX_TYPES:
            matrix_counter += 1

            print("\n" + "-" * 80)
            print(f"[{matrix_counter}/{total_expected}] 생성 + 실행 예정")
            print(f"repeat={repeat_id}, config={config_id}, type={matrix_type}, N={target_N}, NNZ={target_NNZ}")
            print("-" * 80)

            mtx_path = None

            try:
                if GENERATE_NEW_MATRICES_EACH_REPEAT:
                    mtx_path, actual_nnz = write_generated_matrix(
                        repeat_id=repeat_id,
                        matrix_type=matrix_type,
                        N=target_N,
                        NNZ=target_NNZ,
                        output_dir=repeat_dir
                    )
                else:
                    raise ValueError("현재 코드는 새 행렬 생성 방식으로 사용하는 것을 전제로 합니다.")

                manifest_rows.append({
                    "repeat_id": repeat_id,
                    "config_id": config_id,
                    "matrix_type": matrix_type,
                    "target_N": target_N,
                    "target_NNZ": target_NNZ,
                    "generated_actual_nnz": actual_nnz,
                    "mtx_file": str(mtx_path),
                    "kept_mtx_file": KEEP_GENERATED_MTX_FILES
                })

                run_one_matrix(
                    mtx_path=mtx_path,
                    repeat_id=repeat_id,
                    config_id=config_id,
                    matrix_type=matrix_type,
                    target_N=target_N,
                    target_NNZ=target_NNZ,
                    generated_actual_nnz=actual_nnz
                )

            finally:
                # .mtx는 매우 커서 기본적으로 삭제
                # 결과 전달은 마지막 zip 파일 하나로 해결
                if (mtx_path is not None) and (not KEEP_GENERATED_MTX_FILES):
                    try:
                        Path(mtx_path).unlink()
                        print(f"[*] 임시 .mtx 삭제 완료: {Path(mtx_path).name}")
                    except FileNotFoundError:
                        pass

                gc.collect()

    # 비어 있는 repeat 폴더 정리
    if repeat_dir.exists() and not any(repeat_dir.iterdir()):
        repeat_dir.rmdir()

# manifest 저장
manifest_df = pd.DataFrame(manifest_rows)
manifest_path = MANIFEST_DIR / "generated_matrix_manifest.csv"
manifest_df.to_csv(manifest_path, index=False, encoding="utf-8-sig")

print()
print("[*] 전체 실행 완료")
print("생성 행렬 목록 저장:", manifest_path)

#----------------------------------------------------------------------------------------------------------
# ============================================================
# [6] 전체 데이터 통합 저장
# ============================================================

summary_df = pd.DataFrame(summary_rows)

summary_csv_path = RESULT_DIR / "summary.csv"
summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

if len(all_run_dfs) > 0:
    all_runs_df = pd.concat(all_run_dfs, ignore_index=True)
else:
    all_runs_df = pd.DataFrame()

all_runs_csv_path = RESULT_DIR / "all_runs_long_format.csv"
all_runs_df.to_csv(all_runs_csv_path, index=False, encoding="utf-8-sig")

# ------------------------------------------------------------
# 기준선 변화율 요약표 저장
# ------------------------------------------------------------
baseline_summary_cols = [
    "repeat_id",
    "config_id",
    "matrix_type",
    "matrix",
    "target_N",
    "target_NNZ",
    "generated_actual_nnz",
    "rows",
    "cols",
    "nnz",
    "mean_ms",
    "cv",
    "stable_iteration",
    "baseline_shift_count",
    "max_baseline_shift_rate",
    "max_baseline_shift_iteration",
    "last_baseline_shift_iteration",
    "mean_before_max_shift_ms",
    "mean_after_max_shift_ms",
    "max_shift_direction",
    "final_stable_start_iteration",
    "final_mean_ms",
    "final_cv",
    "whole_to_final_mean_diff_rate",
    "stability_type"
]

existing_baseline_cols = [
    col for col in baseline_summary_cols
    if col in summary_df.columns
]

baseline_summary_df = summary_df[existing_baseline_cols].copy()

baseline_summary_csv_path = RESULT_DIR / "baseline_shift_summary.csv"
baseline_summary_df.to_csv(
    baseline_summary_csv_path,
    index=False,
    encoding="utf-8-sig"
)

excel_path = RESULT_DIR / "spmv_results_summary.xlsx"

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    summary_df.to_excel(writer, sheet_name="summary", index=False)

    baseline_summary_df.to_excel(
        writer,
        sheet_name="baseline_shift_summary",
        index=False
    )

    if "manifest_df" in globals() and not manifest_df.empty:
        manifest_df.to_excel(writer, sheet_name="matrix_manifest", index=False)

    if not all_runs_df.empty:
        all_runs_df.to_excel(writer, sheet_name="all_runs", index=False)

        # 행렬별 sheet도 저장
        # Excel sheet 이름은 31자 제한이 있으므로 중복 방지 처리
        used_sheet_names = set(writer.sheets.keys())
        for matrix_name, group in all_runs_df.groupby("matrix"):
            base_sheet_name = matrix_name[:25]
            sheet_name = base_sheet_name
            suffix = 1
            while sheet_name in used_sheet_names:
                tail = f"_{suffix}"
                sheet_name = base_sheet_name[:31-len(tail)] + tail
                suffix += 1
            used_sheet_names.add(sheet_name)
            group.to_excel(writer, sheet_name=sheet_name, index=False)

print("저장 완료:")
print("요약 CSV:", summary_csv_path)
print("전체 회차 CSV:", all_runs_csv_path)
print("기준선 변화 요약 CSV:", baseline_summary_csv_path)
print("엑셀 파일:", excel_path)

#----------------------------------------------------------------------------------------------------------
# ============================================================
# [7] 행렬별 평균 실행 시간 비교 그래프
# ============================================================

success_summary = summary_df[summary_df["status"] == "success"].copy()

if len(success_summary) > 0:
    success_summary = success_summary.sort_values("mean_ms")

    plt.figure(figsize=(12, max(5, 0.4 * len(success_summary))))
    plt.barh(success_summary["matrix"], success_summary["mean_ms"])

    plt.xlabel("Mean Runtime (ms)")
    plt.ylabel("Matrix")
    plt.title("Average SpMV Runtime by Matrix")

    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    mean_graph_path = GRAPH_DIR / "average_runtime_by_matrix.png"
    plt.savefig(mean_graph_path, dpi=200)
    plt.show()
    plt.close()

    print("평균 실행 시간 비교 그래프 저장:", mean_graph_path)
else:
    print("성공한 실행 결과가 없어 평균 비교 그래프를 만들 수 없습니다.")
#----------------------------------------------------------------------------------------------------------
# ============================================================
# [8] 행렬별 CV 비교 그래프
# ============================================================

success_summary = summary_df[summary_df["status"] == "success"].copy()

if len(success_summary) > 0:
    success_summary = success_summary.sort_values("cv")

    plt.figure(figsize=(12, max(5, 0.4 * len(success_summary))))
    plt.barh(success_summary["matrix"], success_summary["cv"])

    plt.xlabel("Coefficient of Variation")
    plt.ylabel("Matrix")
    plt.title("Runtime Stability by Matrix: CV = std / mean")

    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    cv_graph_path = GRAPH_DIR / "runtime_cv_by_matrix.png"
    plt.savefig(cv_graph_path, dpi=200)
    plt.show()
    plt.close()

    print("CV 비교 그래프 저장:", cv_graph_path)
else:
    print("성공한 실행 결과가 없어 CV 비교 그래프를 만들 수 없습니다.")
#----------------------------------------------------------------------------------------------------------
# ============================================================
# [9] 결과 폴더 zip으로 압축
# ============================================================

zip_base = str(RESULT_DIR)
zip_path = shutil.make_archive(zip_base, "zip", RESULT_DIR)

print("압축 완료:", zip_path)
#----------------------------------------------------------------------------------------------------------