benchmark_dep = subproject('google-benchmark').get_variable('google_benchmark_dep')
cpu_cuckoo_dep = subproject('cpu-cuckoo').get_variable('cpu_cuckoo_dep')

cmake = import('cmake')

cuco_dep = subproject('cuco').get_variable('cuco_dep')

nvbench_opts = cmake.subproject_options()
# NVCC cannot use the GNU dialect inferred from imported C++ target options.
nvbench_opts.set_override_option('cuda_std', 'c++17')
nvbench_opts.add_cmake_defines(
    {
        'CMAKE_CXX_STANDARD': '20',
        'CCCL_DIR': meson.project_source_root() / 'subprojects/cccl/lib/cmake/cccl',
        'CMAKE_PROJECT_NVBench_INCLUDE': meson.project_source_root() / 'subprojects/packagefiles/nvbench/cccl.cmake',
    },
)
# CMake's CUDAToolkit falls back to the toolkit's stub libcuda and libnvidia-ml when the toolkit
# has no real driver, and Meson then records the stub directory as an RPATH that shadows the
# driver at run time. driver_library_dir names the real driver libraries instead.
driver_library_dir = get_option('driver_library_dir')
if driver_library_dir != ''
    nvbench_opts.add_cmake_defines(
        {
            'CUDA_cuda_driver_LIBRARY': driver_library_dir / 'libcuda.so',
            'CUDA_nvml_LIBRARY': driver_library_dir / 'libnvidia-ml.so',
        },
    )
endif
nvbench_cmake = cmake.subproject('nvbench', options: nvbench_opts)
nvbench_deps = [nvbench_cmake.dependency('nvbench'), nvbench_cmake.dependency('nvbench.main')]

bght_opts = cmake.subproject_options()
bght_opts.add_cmake_defines(
    {
        'CMAKE_BUILD_TYPE': 'Release',
        'build_tests': 'OFF',
        'build_benchmarks': 'OFF',
        'build_examples': 'OFF',
    },
)
bght_dep = cmake.subproject('BGHT', options: bght_opts).dependency('bght')

is_x86_64 = host_machine.cpu_family() == 'x86_64'

if is_x86_64
    partitioned_opts = cmake.subproject_options()
    partitioned_opts.add_cmake_defines(
        {
            'CMAKE_BUILD_TYPE': 'Release',
            'BUILD_TESTING': 'OFF',
        },
    )
    partitioned_dep = cmake.subproject('partitioned-filters', options: partitioned_opts).dependency('filters')
endif

gpu_filters = subproject('gpu-filters')
gqf_dep = gpu_filters.get_variable('gqf_dep')
gqf_deps = gpu_filters.get_variable('gqf_deps')
tcf_dep = gpu_filters.get_variable('tcf_dep')

bench_deps = [cuckoogpu_dep, benchmark_dep]
cpu_bench_deps = bench_deps + [cpu_cuckoo_dep]
light_bench_deps = [cuckoogpu_dep, benchmark_dep]

benchmarks = {
    'cuckoo-vs-bloom': {
        'src': 'cuckoo_vs_bloom.cu',
        'base_deps': cpu_bench_deps,
        'deps': [cuco_dep],
    },
    'cuckoo-cpu-vs-gpu': {
        'src': 'cuckoo_cpu_vs_gpu.cu',
        'base_deps': cpu_bench_deps,
    },
    'cuckoo-bucket-size': {
        'src': 'cuckoo_bucket_size.cu',
        'extra_args': ['-DCUCKOO_FILTER_DISABLE_256BIT_LOADS'],
    },
    'cuckoo-sorted-vs-unsorted': {
        'src': 'cuckoo_sorted_vs_unsorted.cu',
    },
    'eviction': {
        'src': 'eviction_benchmark.cu',
    },
    'cuckoo-ipc-overhead': {
        'src': 'cuckoo_ipc_overhead.cu',
    },
    'cuckoo-vs-partitioned': {
        'src': 'cuckoo_vs_partitioned.cu',
        'deps': is_x86_64 ? [partitioned_dep] : [],
        'extra_args': ['-w'],
    },
    'cuckoo-vs-gqf': {
        'src': 'cuckoo_vs_gqf.cu',
        'deps': [gqf_dep],
    },
    'cuckoo-vs-tcf': {
        'src': 'cuckoo_vs_tcf.cu',
        'deps': [tcf_dep],
        'extra_args': ['-w'],
    },
    'cuckoo-vs-dynamic-map': {
        'src': 'cuckoo_vs_dynamic_map.cu',
        'deps': [cuco_dep],
        'extra_args': ['-w'],
    },
    'cuckoo-vs-bcht': {
        'src': 'cuckoo_vs_bcht.cu',
        'deps': [bght_dep],
    },
    'load-factor': {
        'src': 'load_factor_benchmark.cu',
        'base_deps': cpu_bench_deps,
        'deps': [cuco_dep, tcf_dep, gqf_dep, bght_dep]
        + (is_x86_64 ? [partitioned_dep] : []),
        'extra_args': ['-w'],
    },
    'fpr': {
        'src': 'fpr_benchmark.cu',
        'base_deps': cpu_bench_deps,
        'deps': [cuco_dep, tcf_dep, gqf_dep] + (is_x86_64 ? [partitioned_dep] : []),
        'extra_args': ['-w'],
    },
    'cuckoo-atomics': {
        'src': 'cuckoo_atomics_comparison.cu',
    },
    'load-width-256bit': {
        'src': 'load_width_benchmark.cu',
    },
    'load-width-128bit': {
        'src': 'load_width_benchmark.cu',
        'extra_args': ['-DCUCKOO_FILTER_DISABLE_256BIT_LOADS'],
    },
    'cuckoo-single-vs-multi-gpu': {
        'src': 'cuckoo_single_vs_multi_gpu.cu',
        'deps': [gossip_dep],
    },
    'multi-gpu-scaling': {
        'src': 'multi_gpu_scaling_benchmark.cu',
        'deps': [gossip_dep],
    },
    'bucket-policy': {
        'src': 'bucket_policy_benchmark.cu',
    },
    'delete-skew': {
        'src': 'delete_skew_benchmark.cu',
        'base_deps': light_bench_deps,
    },
}

foreach name, config : benchmarks
    executable(
        name,
        config['src'],
        dependencies: config.get('base_deps', bench_deps) + config.get('deps', []),
        cuda_args: cuda_args + config.get('extra_args', []),
        install: false,
    )
endforeach

fpr_sweep_configs = {
    '8': gqf_deps['8'],
    '16': gqf_deps['16'],
    '32': gqf_deps['32'],
}

foreach bits, gqf_bits_dep : fpr_sweep_configs
    executable(
        'fpr-sweep-gqf' + bits,
        'fpr_sweep_benchmark.cu',
        dependencies: bench_deps + [cuco_dep, tcf_dep, gqf_bits_dep],
        cuda_args: cuda_args + ['-w', '-DGQF_BITS=' + bits],
        install: false,
    )
endforeach

executable(
    'profiler',
    'profiler_benchmark.cu',
    dependencies: [cuckoogpu_dep, cli11_dep, cuco_dep, tcf_dep, benchmark_dep, gqf_dep],
    cuda_args: cuda_args,
    install: false,
)

executable(
    'kmer',
    'kmer_benchmark.cu',
    dependencies: bench_deps + [cuco_dep, tcf_dep, gqf_dep],
    cuda_args: cuda_args + ['-w'],
    install: false,
)

# One source measured against the pinned baseline revision of this library, the working tree,
# and the cuCollections blocked Bloom filter.
revision_comparisons = {
    'baseline': {'deps': [subproject('cuckoogpu-baseline').get_variable('cuckoogpu_dep')]},
    'current': {'deps': [cuckoogpu_dep]},
    'gbbf': {'deps': [cuco_dep], 'extra_args': ['-DBENCH_GBBF']},
}

foreach name, config : revision_comparisons
    executable(
        'revision-comparison-' + name,
        'revision_comparison.cu',
        dependencies: config['deps'] + [cccl_dep] + nvbench_deps,
        cuda_args: cuda_args + config.get('extra_args', []),
        install: false,
    )
endforeach

kmc_api_dep = subproject('kmc').get_variable('kmc_api_dep')

executable(
    'kmc_to_binary',
    'kmc_to_binary.cpp',
    dependencies: [kmc_api_dep, cli11_dep],
    install: true,
)