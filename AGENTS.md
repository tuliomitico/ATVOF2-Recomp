# AGENTS.md

## Visão Geral do Projeto

O **ATV Offroad Fury 2 Recomp** é uma recompilação estática nativa para PC (C++20) do jogo de PlayStation 2 **ATV Offroad Fury 2 (USA, v2.00)**, serial `SCUS-97211` (NTSC, compilado originalmente com `MW MIPS C Compiler (2.4.1.01) PlayStation2`).

Em vez de emular a CPU MIPS R5900 do PS2 em tempo de execução, o projeto utiliza o toolchain **PS2Recomp** para levantar (_lift_) o executável ELF original do jogo (`SCUS_972.11`) para código C++ compilado nativamente no host, acoplado a implementações HLE dos subsistemas do console (Kernel EE, Timers, SIF/IOP, GS/Vulkan, SPU2/Áudio) e ferramentas de verificação determinística.

## Dados do Binário Alvo (`docs/binary-manifest.json` e `docs/ram-map.json`)

- **Título**: ATV Offroad Fury 2 (USA) (v2.00) — `SCUS-97211` (`NTSC`)
- **Arquitetura**: MIPS R5900 (`ELF32`, little-endian, `EF_MIPS_MACH_5900`, `eabi64`, `mips3`), 32 MiB de RAM principal (`0x00000000..0x01FFFFFF`)
- **Entry point (`_start`)**: `0x00100008`
- **Função `main`**: `0x00156210`
- **Registrador `$gp`**: `0x00468ef0`
- **Boot config (`extracted/SYSTEM.CNF`)**: `BOOT2 = cdrom0:\SCUS_972.11;1`, `VER = 2.00`, `VMODE = NTSC`

## Estrutura do Repositório

- `pyproject.toml` / `poetry.toml`: Ambiente Python gerenciado com Poetry (venv em `.venv`). Use `poetry install` e execute scripts com `poetry run python ...`.
- `CMakeLists.txt` / `native/CMakeLists.txt`: Configuração de build C++20 e CTest com flags determinísticas de ponto flutuante e aliasing (`-fno-strict-aliasing`, `-fno-fast-math`, `-ffp-contract=off`, `-frounding-math`, `-fno-associative-math`, `-fno-reciprocal-math`, `-mfpmath=sse`, `-msse4.1`). Compila:
  - `atv2_shaders`: Compila `native/gpu/shaders/gs_prim.vert` e `gs_prim.frag` para SPIR-V com `glslc`.
  - `atv2_subsystems`: Biblioteca estática com HLE, GPU, áudio, hooks de melhoria e operações ISA R5900.
  - `atv2_generated`: Biblioteca estática (com _unity build_ e PCH) com os arquivos C++ gerados pelo PS2Recomp em `generated/ps2recomp/*.cpp` (**nunca editar manualmente**).
  - `atv2_recomp`: Executável principal (runtime + verificação em _lockstep_).
  - `atv2_subsystem_tests`: Executável de testes unitários dos subsistemas (`native/subsystem_fixture.cpp`), registrado no CTest como `native_subsystems`.
- `native/`:
  - `game_main.cpp`: Ponto de entrada com os modos `--play` (execução jogável) e `--verify` (verificação determinística em _lockstep_).
  - `subsystem_fixture.cpp`: Fixtures de testes unitários C++ dos subsistemas.
  - `hle/`: Emulação de alto nível da Emotion Engine e IOP — `ee_kernel.{hpp,cpp}`, `ee_timers.{hpp,cpp}`, `sif_iop_hle.{hpp,cpp}`.
  - `gpu/`: Decodificação GS/GIF (`gs_gif_decoder.{hpp,cpp}`), renderizador Vulkan (`vulkan_renderer.{hpp,cpp}`) e shaders em `native/gpu/shaders/`.
  - `audio/`: DSP SPU2 (`spu2_dsp.{hpp,cpp}`) e saída de áudio (`audio_sink.{hpp,cpp}`).
  - `runtime/`: Operações da ISA R5900 (`r5900_isa_ops.{hpp,cpp}`), interpretador auxiliar (`r5900_interpreter.{hpp,cpp}`), verificador em _lockstep_ (`lockstep_verify.{hpp,cpp}`) e ganchos de melhorias (`enhancement_hooks.{hpp,cpp}`).
- `recomp/`: Configuração do recompilador (`atv2_scus_972_11.toml`) e mapa de funções (`atv2_functions.csv`).
- `generated/ps2recomp/`: Código C++ gerado pelo PS2Recomp (`sub_*.cpp`, `register_functions.cpp`, `ps2_recompiled_stubs.h`).
- `third_party/PS2Recomp/`: Submódulo/dependência do recompilador e bibliotecas runtime (`libps2_runtime.a`, `libps2_iop.a`, `libraylib.a`).
- `extracted/`: Arquivos extraídos da ISO do jogo (`SCUS_972.11`, `SYSTEM.CNF`, `disc/`, `mc0/`, `mc1/`).
- `docs/`: Metadados estáticos do binário (`binary-manifest.json`, `ram-map.json`).
- `scripts/`: Scripts do pipeline de extração, pós-processamento e auditoria (`extract_disc.sh`, `setup_ps2recomp.sh`, `pin_toml.py`, `post_lift.py`, `generate_func_map.py`, `check_no_drift.py`).
- `tools/`:
  - `tools/oracle/`: Oráculo libretro (`atv2_oracle.cpp`, `verify_oracle.py`, fixtures como `fixtures/boot_300f.oracle.jsonl`).
  - `tools/isa_fuzzer/`: Fuzzer e shim de conformidade da ISA (`fuzzer.py`, `isa_conformance_shim.cpp`).
- `tests/python/`: Suíte de testes Python (`test_parity_boot.py`, `test_check_no_drift.py`).

## Modos de Execução (`atv2_recomp`)

- **Modo `--play`**:
  - Flags principais: `[--play] [--elf <path>] [--cd-root <dir>] [--iso <path>] [--mc-root <dir>] [--title <string>] [--widescreen-hor-plus <0|1>] [--subtick-interp <0|1>]`
  - Defaults: ELF em `extracted/disc/SCUS_972.11` (ou `extracted/SCUS_972.11`), CD root em `extracted/disc`, Memory Card em `extracted/mc0`.
- **Modo `--verify`**:
  - Flags principais: `--verify [--elf <path>] [--inputs <path>] [--frames <N>] [--widescreen-hor-plus <0|1>] [--subtick-interp <0|1>] [--dump-jsonl <path>]`
  - Executa verificação em _lockstep_ comparando hashes de registradores/RAM entre o código recompilado e o interpretador, imprimindo um resumo JSON.

## Regras de Determinismo e Verificação (CI em `.github/workflows/ci.yml`)

O projeto impõe determinismo estrito em toda a base de código (excluindo diretórios gerados/terceiros configurados em `scripts/check_no_drift.py`):

- Não utilizar APIs de relógio de parede ou temporizadores de alta resolução do host (`steady_clock`, `system_clock`, `gettimeofday`, `SDL_GetTicks`, etc.) no código sujeito à auditoria `check_no_drift.py`.
- Nunca editar manualmente os arquivos em `generated/ps2recomp/`; ajustes pós-lifting devem ser feitos via `scripts/post_lift.py` (que precisa permanecer idempotente).
- Checagens executadas no CI:
  1. `poetry run python scripts/check_no_drift.py`
  2. `poetry run python -m unittest discover -s tests/python -p "test_*.py" -v`
  3. Validação JSON de `docs/binary-manifest.json` e `docs/ram-map.json`
  4. `poetry run python tools/oracle/verify_oracle.py tools/oracle/fixtures/boot_300f.oracle.jsonl 300`
