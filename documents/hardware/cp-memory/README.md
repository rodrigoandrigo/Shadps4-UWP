# OpenOrbis: memória consumida pelo command processor

Homebrew GnmDriver/libkernel para o checkpoint 118. Submete WRITE_DATA seguido de WAIT_REG_MEM, sinaliza e consome um MEM_SEMAPHORE de 64 bits e executa um INDIRECT_BUFFER que grava outro marcador. A CPU confere os valores, o consumo do semáforo e os bytes de guarda após EVENT_WRITE_EOP. O probe não lê teclado, mouse ou controle.

Compile e vincule main.cpp como ELF OpenOrbis com GnmDriver e libkernel. Execute no PS4 e no emulador e compare CP_MEMORY_RESULT e os valores impressos. CP_MEMORY_TIMEOUT significa que a conclusão não foi observada; o processo mantém a alocação até encerrar para não liberar um buffer ainda em uso pela GPU.

Apenas a sintaxe foi verificada no PC com declarações locais. Build/link pelo OpenOrbis e execução em PS4 continuam pendentes. Este probe não demonstra coerência com produtores de shaders, aliases físicos, EQAA ou cópias BC; esses caminhos exigem medições adicionais no hardware.
