#!/usr/bin/env bash
set -euo pipefail
# Run from repository root. Android SDK is installed on the runner.
PIN=d3bd7193ba66c15963fd1c59448f22019a8caf6e
NDK_VERSION=27.2.12479018
SDK_ROOT="${ANDROID_HOME:-${ANDROID_SDK_ROOT:?Android SDK required}}"
NDK="$SDK_ROOT/ndk/$NDK_VERSION"
if [[ ! -d "$NDK" ]]; then
  sdkmanager "ndk;$NDK_VERSION"
fi
mkdir -p native-upstream
if [[ ! -d native-upstream/llama/.git ]]; then
  git clone --depth 1 --branch b5092 https://github.com/ggml-org/llama.cpp native-upstream/llama
fi
test "$(git -C native-upstream/llama rev-parse HEAD)" = "$PIN"
cmake -S android/native -B native-build -G Ninja \
  -DLLAMA_SOURCE="$PWD/native-upstream/llama" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 \
  -DANDROID_STL=c++_static -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CPU_ARM_ARCH=armv8-a \
  -DGGML_CPU_AARCH64=OFF -DGGML_CPU_KLEIDIAI=OFF
cmake --build native-build --target lumina --parallel 2
mkdir -p native-apk/lib/arm64-v8a
"$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" --strip-unneeded native-build/liblumina.so
cp native-build/liblumina.so native-apk/lib/arm64-v8a/
READELF="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readelf"
"$READELF" -h native-apk/lib/arm64-v8a/liblumina.so | grep 'AArch64'
"$READELF" -d native-apk/lib/arm64-v8a/liblumina.so
"$READELF" -W --dyn-syms native-apk/lib/arm64-v8a/liblumina.so | grep 'Java_dev_egor_cerebra_Lumina_open'
