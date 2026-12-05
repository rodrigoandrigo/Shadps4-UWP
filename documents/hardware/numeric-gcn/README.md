# OpenOrbis: FP64 e denorm FP32

Inclui multiplicação baixa e alta de 32 bits, assinada e sem sinal, com zero,
carry entre metades de 16 bits e operandos negativos. `MUL_EXT` compara os bits
GPU com a referência CPU de 64 bits. As variantes novas ainda precisam ser
compiladas com OpenOrbis e executadas no PS4.

Fonte GnmDriver/libkernel com adicoes FP64 que diferem da reducao FP32 e multiplicacoes FP32 que distinguem flush/preserve na entrada e saida. Resultado lido por fence e comparado em bits com a referencia CPU.

`LARGE_RAW_BUFFER` usa um descriptor raw de 48 MiB e copia um DWORD situado
além de 32 MiB para o início do buffer. Confere o valor e sentinelas antes,
depois e no fim da view. O probe reserva 64 MiB de memória direta. Esse caso
precisa de compilação OpenOrbis e execução no PS4; não foi validado em hardware.

Validacao local somente sintatica. Nao cobre arredondamentos direcionados, NaN payload, modos hibridos, cross-lane ou emulacao FP64 por software.

Referencias: [ISA Southern Islands, AMD](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/southern-islands-instruction-set-architecture.pdf) e [regras numericas Direct3D, Microsoft](https://microsoft.github.io/DirectX-Specs/d3d/archive/D3D11_3_FunctionalSpec.htm).
