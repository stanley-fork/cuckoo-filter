{
  lib,
  pkgs,
  mkShell,
  ...
}:

let
  cudaPkgs = pkgs.cudaPackages_13_5;
  llvm = pkgs.llvmPackages_22;

  cudaToolkit = pkgs.symlinkJoin {
    name = "cuda-toolkit";
    paths = with cudaPkgs; [
      cuda_nvcc
      cuda_crt
      cuda_cudart
      cccl
      cuda_profiler_api.include
      cuda_cuobjdump
      cuda_nvdisasm

      cuda_gdb.bin
      nsight_systems
      nsight_compute

      # nvbench reads GPU state through NVML and hardware counters through CUPTI.
      cuda_nvml_dev.include
      cuda_nvml_dev.stubs
      cuda_cupti.lib
      cuda_cupti.include

      # I do not know why cuRAND headers are necessary
      # for clangd to not freak out about STL headers when cuda_crt is
      # also present but at least it's a somewhat cheap dependency...
      libcurand.include
    ];
  };

  cuda = {
    arch = "1200";
    smTarget = "sm_120";
    path = cudaToolkit;
    version = {
      complete = cudaPkgs.cudaMajorMinorVersion;
      major = cudaPkgs.cudaMajorVersion;
      minor = lib.lists.last (builtins.splitVersion cuda.version.complete);
    };
  };

  buildInputs = [
    pkgs.stdenv.cc.cc.lib
    cudaToolkit
  ];

  nativeBuildInputs = with pkgs; [
    llvm.clang-tools
    llvm.clang
    llvm.lldb
    meson
    ninja
    uv
    pkg-config
    doxygen
    graphviz

    cmake
  ];
in

mkShell {
  inherit buildInputs nativeBuildInputs;

  CPATH = lib.makeIncludePath [ cuda.path ];
  CUDA_HOME = cuda.path;

  LD_LIBRARY_PATH = "${
    lib.makeLibraryPath (buildInputs ++ nativeBuildInputs)
  }:/run/opengl-driver/lib";

  shellHook = ''
        if [ ! -e .clangd ]; then
          cat > .clangd <<EOF
    CompileFlags:
      Compiler: ${llvm.clang}/bin/clang++
      Add:
        - -std=c++20
        - -D__INTELLISENSE__
        - -D__CLANGD__
        - -I$(pwd)/subprojects/cccl/libcudacxx/include
        - -I$(pwd)/subprojects/cccl/cub
        - -I$(pwd)/subprojects/cccl/thrust
        - -I${cuda.path}/include
        - -I$(pwd)/include
        - -I$(pwd)/subprojects/cuco/include
        - -I$(pwd)/subprojects/nvbench
        - -I$(pwd)/build/subprojects/nvbench/__CMake_build
        - -I$(pwd)/subprojects/googletest-1.17.0/googletest/include
        - -I$(pwd)/subprojects/openssl-3.0.8/include
        - -I$(pwd)/subprojects/gossip/include

      Remove:
        - -Xcompiler=*
        - -G
        - "-arch=*"
        - "-Xfatbin*"
        - "-Xnvlink*"
        - "-Xptxas*"
        - "-gencode*"
        - "--generate-code*"
        - "--generate-line-info"
        - "--compiler-options*"
        - "--expt-extended-lambda"
        - "--expt-relaxed-constexpr"
        - "-forward-unknown-to-host-compiler"
        - "-Werror=cross-execution-space-call"

    Diagnostics:
      UnusedIncludes: None

    ---

    If:
      PathMatch: .*\.(cu|cuh)$

    CompileFlags:
      Add:
        - -xcuda
        - --cuda-path=${cuda.path}
        - --cuda-gpu-arch=${cuda.smTarget}
        - -D__LIBCUDACXX__STD_VER=${cuda.version.major}
        - -D__CUDACC_VER_MAJOR__=${cuda.version.major}
        - -D__CUDACC_VER_MINOR__=${cuda.version.minor}
        - -D__CUDA_ARCH__=${cuda.arch}
        - -D__CUDACC_EXTENDED_LAMBDA__

    Diagnostics:
      Suppress:
        - variadic_device_fn
        - attributes_not_allowed
        - undeclared_var_use_suggest
        - typename_invalid_functionspec
        - expected_expression
        - deduction_guide_target_attr
    EOF
          echo ".clangd created by flake shellHook"
        fi
  '';
}
