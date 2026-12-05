# Flags de CMP/XOR com acesso TLS

Adicione `main.c` a um projeto console OpenOrbis x86-64 e execute o mesmo
binário no PS4 e no emulador. Resultado esperado:
`TLS_FLAGS_RESULT passed=64 failed=0`.

Os casos acessam FS:0 e FS:40 com RAX, RBX, R9 e R10. Comparam o valor e as
flags aritméticas com a operação equivalente entre registradores. As flags
de entrada são deliberadamente diferentes das esperadas. XOR não compara AF,
cujo valor é indefinido; ambos verificam CF, PF, ZF, SF e OF. CMP também
verifica AF. A captura de RFLAGS evita sobrescrever a red zone do compilador.

Uma verificação nativa local usando os trampolins reais do núcleo apresentou
64 falhas antes da correção e 64 aprovações depois, também conferindo os
registradores preservados. O homebrew ainda precisa ser compilado com o SDK
OpenOrbis e executado no PS4. Não valida outros offsets, operandos de 32 bits,
RSP como destino, MOV TLS ou o comportamento completo da emulação de CPU.
